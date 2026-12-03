// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandNode,
  GPUCommandNodeProducer,
  GraphDataView
} from '@luma.gl/graph/gpu-core';
import type {
  GPUCandidateStatusPort,
  GPUCompletenessStatusPort,
  GPUIterationStatusPort,
  GPUStatusScalar
} from '../../../analysis-core/contracts/status';
import {getGraphViewBufferIdentity} from '../../../analysis-core/graph-support/buffer-identity';
import type {AnalysisValidationIdentity} from '../../../analysis-core/kernels/analysis-validation-error';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {COMPONENT_WORKGROUP_SIZE} from '../../../analysis-core/kernels/weak-component-forest';
import {preflightWGSLKernelNode} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {snapshotSplatInputStatus} from '../../operations/splat-frame-port';
import type {GPUSplatNeighborsPort} from '../../operations/splat-neighbors-port';
import {snapshotSplatNeighborsPort} from '../../operations/splat-overlap-neighbor-snapshot';
import type {GPUSplatFeatureLiftingOutput} from '../gpu-splat-feature-lifting';
import {
  getSplatSemanticComponentNodeBudget,
  getSplatSemanticComponentNodes,
  type SplatSemanticComponentPlan
} from './splat-semantic-components-kernels';
import {
  GPU_SPLAT_SEMANTIC_COMPONENTS_PARAMETER_LENGTH,
  SPLAT_SEMANTIC_COMPONENTS_ID,
  getGPUSplatSemanticComponentsParameterValues,
  type GPUSplatSemanticComponentsSettings
} from './splat-semantic-components-parameters';

/** Keeps the 64-slot filtered adjacency within a 128 MiB storage binding. */
export const GPU_SPLAT_SEMANTIC_COMPONENTS_MAXIMUM_ROWS = 524288;
/** Bounds the command cost of the four nodes per component relaxation round. */
export const GPU_SPLAT_SEMANTIC_COMPONENTS_MAXIMUM_ITERATIONS = 64;
const STATUS_FIELDS = [
  'componentCount',
  'candidateOverflow',
  'inputIncomplete',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'complete'
] as const;

type SplatSemanticInput = Partial<Omit<GPUSplatFeatureLiftingOutput, 'status'>> & {
  /** Optional source identities from codebook query, borrowed for ownership checks. */
  sourceIds?: GraphDataView<'uint32'>;
  /** Optional producer certificate, explicit loss signals, and approximation provenance. */
  status?: Required<GPUCompletenessStatusPort> & Partial<GPUSplatFeatureLiftingOutput['status']>;
};

// Keep all supplied semantic columns read-only, including those not used in the selected mode.
const SEMANTIC_COLUMNS = [
  ['labels', 'uint32'],
  ['scores', 'float32'],
  ['validity', 'uint32'],
  ['mean', 'float32'],
  ['weightSum', 'float32'],
  ['sourceIds', 'uint32']
] as const;
const SEMANTIC_STATUS_FIELDS = [
  'complete',
  'candidateOverflow',
  'precisionCullCount',
  'approximation'
] as const;

/** Caller-owned row columns and one uint32 word per diagnostic. */
export type GPUSplatSemanticComponentsOutput = {
  /** Smallest row index in each converged component. Excluded rows have 0xffffffff. */
  componentIds: GraphDataView<'uint32'>;
  /** Number of rows sharing the published ID, or zero on an excluded row. */
  componentSizes: GraphDataView<'uint32'>;
  status: Required<GPUCandidateStatusPort & GPUIterationStatusPort & GPUCompletenessStatusPort> & {
    /** Number of distinct IDs in the published partition, excluding 0xffffffff. */
    componentCount: GPUStatusScalar;
    /** One when the supplied semantic certificate differs from one or its diagnostics report loss. */
    inputIncomplete: GPUStatusScalar;
  };
};

/** A fixed-stride neighbour graph and either lifted labels or lifted query/mask scores. */
export type GPUSplatSemanticComponentsProps = {
  id?: string;
  /** Supplied neighbour lists in the same row order as the semantic columns. */
  neighbors: GPUSplatNeighborsPort;
  /** Optional scene mask. Nonzero keeps the row. */
  mask?: GraphDataView<'uint32'>;
  /** Relaxation rounds including the fixed-point check. Defaults to 32. */
  maximumIterations?: number;
  output: GPUSplatSemanticComponentsOutput;
} & (
  | {
      mode: 'labels';
      input: SplatSemanticInput & {labels: GraphDataView<'uint32'>};
      minimumSimilarity?: never;
      parameters?: never;
    }
  | (GPUSplatSemanticComponentsSettings & {
      mode: 'scores';
      input: SplatSemanticInput & {scores: GraphDataView<'float32'>};
      /** Packed [minimumSimilarity], taking precedence over the constructor cutoff. */
      parameters?: GraphDataView<'float32'>;
    })
);

/**
 * Groups Gaussian rows in the supplied neighbour graph using existing semantic observations.
 * In labels mode each usable row joins only neighbours with the same label. The missing label
 * 0xffffffff is excluded, and zero is an ordinary label. In scores mode each usable row with
 * a finite score in [-1, 1] at or above minimumSimilarity joins every other admitted neighbour.
 * The cutoff applies to lifted query cosine or mask-vote scores. Masked and invalid rows can
 * neither join a component nor connect other components. Self edges are ignored. A listed
 * edge connects both endpoints regardless of which row listed it. Isolated usable rows count.
 *
 * Stable IDs at convergence are minimum original row indices. If the round budget is exhausted,
 * the current parent forest is flattened into a provisional partition and counted. A zero budget
 * publishes each admitted row as a singleton. A zero-row input is converged with zero rounds.
 * `complete` certifies the partition for the supplied batch and neighbour support when the solver
 * converged, the runtime cutoff was valid, any supplied semantic certificate was one, and no
 * semantic or neighbour loss was reported or detected. Producer approximation describes how
 * the supplied semantic scores were obtained. Their completeness is carried by `complete`
 * and the explicit producer loss flags. Candidate overflow covers counts above
 * capacity, producer truncation/invalid-query/unsupported flags, and out-of-range endpoints in
 * counted slots, including on excluded rows. Partial semantic inputs retain usable results.
 * Score mode accepts normal float32 numbers and signed zeros in [-1, 1]. Subnormal scores are
 * treated as missing. An invalid runtime cutoff, including a subnormal, excludes all rows and
 * clears completeness. Ordinary missing semantic values are excluded without clearing
 * completeness. All status words are rewritten on replay.
 *
 * Per-frame: mask, semantic columns, validity, input certificate, neighbour contents and cutoff
 * parameter contents. Compile-time: id, mode, maximumIterations, list capacity, row count, view
 * identities/layouts and optional view presence. Without parameters, defaults are uploaded in
 * the same format. Inputs and outputs are single packed views, with separate output buffers.
 *
 * Limits: 524288 rows, 64 neighbour slots per row, and 64 relaxation rounds. Additional storage
 * includes a 4-byte word per neighbour slot plus row-linear offsets, flags, parents and counts.
 * Nonempty inputs require support for 256 invocations in the X dimension for the reductions.
 * The operation reads no positions. Supply neighbours in the same page and row order as the
 * lifted data. Component IDs are local to that row order and page.
 */
export class GPUSplatSemanticComponents implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly plan: SplatSemanticComponentPlan;
  private readonly graphViews: readonly (GraphDataView | undefined)[];
  private readonly bindingViews: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(sourceProps: GPUSplatSemanticComponentsProps) {
    const props = captureConstructionFields(sourceProps, [
      'id',
      'mode',
      'input',
      'neighbors',
      'mask',
      'minimumSimilarity',
      'parameters',
      'maximumIterations',
      'output'
    ]);
    const {mode, mask, parameters} = props;
    const id = props.id ?? SPLAT_SEMANTIC_COMPONENTS_ID;
    const identity = {id, contributor: 'GPUSplatSemanticComponents'};
    this.id = id;
    validateRequirement(
      id,
      mode === 'labels' || mode === 'scores',
      "mode must be 'labels' or 'scores'"
    );
    validateRequirement(id, isPort(props.input), 'input must be given as an object');
    const input = captureConstructionFields(props.input, [
      'labels',
      'scores',
      'validity',
      'mean',
      'weightSum',
      'sourceIds',
      'status'
    ]);
    const semanticColumn = mode === 'labels' ? 'labels' : 'scores';
    const semanticPath = `input.${semanticColumn}`;
    const semanticValues = input[semanticColumn];
    validateRequirement(id, semanticValues != null, `${semanticPath} must be one packed view`);
    validateSinglePackedView(
      semanticValues,
      [mode === 'labels' ? 'uint32' : 'float32'],
      identity,
      semanticPath
    );
    const rowCount = semanticValues.length;
    validateCapacity(
      id,
      `${semanticPath}.length`,
      rowCount,
      0,
      GPU_SPLAT_SEMANTIC_COMPONENTS_MAXIMUM_ROWS,
      'GPU_SPLAT_SEMANTIC_COMPONENTS_MAXIMUM_ROWS'
    );
    validateRequirement(id, props.neighbors != null, 'neighbors must be given');
    const sourceNeighbors: GPUSplatNeighborsPort & {queryRows?: unknown} = props.neighbors;
    const neighborFields = captureConstructionFields(sourceNeighbors, [
      'indices',
      'counts',
      'capacity',
      'squaredDistances',
      'status',
      'queryRows',
      'positions',
      'radius',
      'queryOrder'
    ]);
    const neighbors = snapshotSplatNeighborsPort(id, neighborFields, rowCount);
    if (mask !== undefined) validateUint32View(identity, 'mask', mask, rowCount);
    const semanticViews: Record<string, GraphDataView> = {[semanticPath]: semanticValues};
    for (const [name, format] of SEMANTIC_COLUMNS) {
      const view = input[name];
      if (name === semanticColumn || view === undefined) continue;
      const path = `input.${name}`;
      validateSinglePackedView(view, [format], identity, path);
      if (name === 'validity') validateViewLength(id, path, view, rowCount);
      semanticViews[path] = view;
    }
    let inputComplete: GPUStatusScalar | undefined;
    const inputLoss: GPUStatusScalar[] = [];
    const inputStatusViews: Record<string, GraphDataView> = {};
    if (input.status !== undefined) {
      validateRequirement(id, isPort(input.status), 'input.status must be given as an object');
      const inputStatus = snapshotSplatInputStatus(
        id,
        'input.status',
        input.status,
        SEMANTIC_STATUS_FIELDS
      );
      inputComplete = inputStatus.complete;
      validateRequirement(
        identity,
        inputComplete !== undefined,
        'input.status.complete must be one packed view'
      );
      for (const loss of [inputStatus.candidateOverflow, inputStatus.precisionCullCount]) {
        if (loss !== undefined) inputLoss.push(loss);
      }
      for (const [name, view] of Object.entries(inputStatus)) {
        if (view === undefined) continue;
        const path = `input.status.${name}`;
        validateRequirement(
          identity,
          name === 'inputIncomplete' || SEMANTIC_STATUS_FIELDS.some(field => field === name),
          `${path} is unsupported`
        );
        if (name === 'inputIncomplete') {
          validateUint32View(identity, path, view, 1);
          inputLoss.push(view);
        }
        inputStatusViews[path] = view;
      }
    }

    let settings: SplatSemanticComponentPlan['settings'];
    if (mode === 'labels') {
      validateRequirement(id, parameters === undefined, "parameters requires mode 'scores'");
      validateRequirement(
        id,
        props.minimumSimilarity === undefined,
        "minimumSimilarity requires mode 'scores'"
      );
    } else if (parameters !== undefined) {
      validateSinglePackedView(parameters, ['float32'], identity, 'parameters');
      validateViewLength(id, 'parameters', parameters, GPU_SPLAT_SEMANTIC_COMPONENTS_PARAMETER_LENGTH);
      settings = parameters;
    } else {
      settings = getGPUSplatSemanticComponentsParameterValues(props, id);
    }
    const maximumIterations = props.maximumIterations ?? 32;
    validateCapacity(
      id,
      'maximumIterations',
      maximumIterations,
      0,
      GPU_SPLAT_SEMANTIC_COMPONENTS_MAXIMUM_ITERATIONS,
      'GPU_SPLAT_SEMANTIC_COMPONENTS_MAXIMUM_ITERATIONS'
    );

    validateRequirement(id, isPort(props.output), 'output must be given as an object');
    const outputFields = captureConstructionFields(props.output, [
      'componentIds',
      'componentSizes',
      'status'
    ]);
    validateRequirement(id, isPort(outputFields.status), 'output.status must be given as an object');
    const status = captureWritableStatusFields(id, outputFields.status, STATUS_FIELDS);
    const output = {...outputFields, status};
    const statusViews: Record<string, GraphDataView> = {};
    for (const name of STATUS_FIELDS) {
      const path = `output.status.${name}`;
      validateUint32View(identity, path, status[name], 1);
      statusViews[path] = status[name];
    }
    validateUint32View(identity, 'output.componentIds', output.componentIds, rowCount);
    validateUint32View(identity, 'output.componentSizes', output.componentSizes, rowCount);
    const rowOutputViews = {
      'output.componentIds': output.componentIds,
      'output.componentSizes': output.componentSizes
    };
    const inputViews = {
      ...semanticViews,
      ...inputStatusViews,
      'neighbors.indices': neighbors.indices,
      'neighbors.counts': neighbors.counts,
      'neighbors.status': neighbors.status,
      'neighbors.squaredDistances': neighbors.squaredDistances,
      // The shared topology snapshot retains producer metadata only for the full producer port.
      'neighbors.positions': neighborFields.positions,
      'neighbors.radius': typeof neighborFields.radius === 'number' ? undefined : neighborFields.radius,
      mask,
      parameters
    };
    const outputViews = {...rowOutputViews, ...statusViews};
    validateGraphOutputsDisjointFromInputs(id, outputViews, inputViews);
    const writableBuffers = new Map<unknown, string>();
    for (const [name, view] of Object.entries(outputViews)) {
      const buffer = getGraphViewBufferIdentity(view);
      const previous = writableBuffers.get(buffer);
      validateRequirement(
        id,
        previous === undefined,
        `${name} must use a different buffer from ${previous}`
      );
      writableBuffers.set(buffer, name);
    }

    this.plan = {
      id,
      mode,
      rowCount,
      semanticValues,
      validity: input.validity,
      inputComplete,
      inputLoss,
      neighbors,
      mask,
      settings,
      maximumIterations,
      output
    };
    this.graphViews = [...Object.values(inputViews), ...Object.values(outputViews)];
    this.bindingViews = {
      ...(rowCount > 0
        ? {
            [semanticPath]: semanticValues,
            'input.validity': input.validity,
            'neighbors.indices': neighbors.indices,
            'neighbors.counts': neighbors.counts,
            'neighbors.status': neighbors.status,
            mask,
            ...rowOutputViews
          }
        : {}),
      parameters,
      ...inputStatusViews,
      ...statusViews
    };
    this.estimatedCommandNodeCount = getSplatSemanticComponentNodeBudget(
      rowCount,
      maximumIterations
    );
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateGraphViewsBelongToGraph(this.id, graph, this.graphViews);
    validateGraphChunkBindingRanges(graph, this.id, this.bindingViews);
    const {rowCount, neighbors} = this.plan;
    let solverWorkgroupCount = 0;
    if (rowCount > 0) {
      // Both the published solver and the reductions use this width, even at zero solver rounds.
      const {layout} = preflightWGSLKernelNode(graph, {
        id: this.id,
        operation: `${this.id} component row count`,
        invocationCount: rowCount,
        workgroupSize: COMPONENT_WORKGROUP_SIZE,
        bindings: []
      });
      solverWorkgroupCount = layout.x * layout.y * layout.z;
      const filteredByteLength = rowCount * neighbors.capacity * Uint32Array.BYTES_PER_ELEMENT;
      const offsetsByteLength = (rowCount + 1) * Uint32Array.BYTES_PER_ELEMENT;
      const largestScratchByteLength = Math.max(filteredByteLength, offsetsByteLength);
      validateGPUStorageBindingByteLength(
        graph.device,
        this.id,
        'component adjacency scratch',
        largestScratchByteLength,
        'reduce the semantic row count or neighbors.capacity'
      );
      validateCapacity(
        this.id,
        'component adjacency scratch byteLength',
        largestScratchByteLength,
        0,
        graph.device.limits.maxBufferSize,
        'device.limits.maxBufferSize'
      );
    }
    return getSplatSemanticComponentNodes(graph, this.plan, solverWorkgroupCount);
  }
}

function isPort(value: unknown): value is object {
  return value != null && typeof value === 'object' && !Array.isArray(value);
}

function validateUint32View(
  identity: Exclude<AnalysisValidationIdentity, string>,
  path: string,
  view: GraphDataView,
  length: number
): asserts view is GraphDataView<'uint32'> {
  validateSinglePackedView(view, ['uint32'], identity, path);
  validateViewLength(identity, path, view, length);
}
