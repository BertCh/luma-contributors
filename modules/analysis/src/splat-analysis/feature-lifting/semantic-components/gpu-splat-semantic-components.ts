// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {
  GPUCandidateStatusPort,
  GPUCardinalityPort,
  GPUCompletenessStatusPort,
  GPUIterationStatusPort,
  GPUOverflowStatusPort,
  GPUStatusScalar
} from '../../../analysis-core/contracts/status';
import {getGraphViewBufferIdentity} from '../../../analysis-core/graph-support/buffer-identity';
import {
  AnalysisValidationError,
  type AnalysisValidationIdentity
} from '../../../analysis-core/kernels/analysis-validation-error';
import {
  captureConstructionFields,
  captureWritableStatusFields,
  isRootObjectPrototype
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
import {createSplatInputStatusReader} from '../../operations/splat-frame-port';
import type {GPUSplatNeighborsPort} from '../../operations/splat-neighbors-port';
import {snapshotSplatNeighborsPort} from '../../operations/splat-overlap-neighbor-snapshot';
import type {GPUSplatFeatureLiftingOutput} from '../gpu-splat-feature-lifting';
import {
  getSplatSemanticComponentBindingCount,
  getSplatSemanticComponentNodeBudget,
  getSplatSemanticComponentNodes,
  type SplatSemanticComponentPagePlan,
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
/** Bounds per-page graph declaration and keeps page indices small. */
const MAXIMUM_SEMANTIC_PAGES = 256;
/** Bounds GPU endpoint lookups and the two CSR slots allocated per seam. */
const MAXIMUM_SEAM_PAIRS = 65536;
const SEAM_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'candidateOverflow',
  'complete'
] as const;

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
  'inputIncomplete',
  'approximation'
] as const;

/** Caller-owned row columns and one uint32 word per diagnostic. */
export type GPUSplatSemanticComponentsOutput = {
  /**
   * Smallest row index for a single page or smallest global row ID for paged input.
   * Excluded rows have 0xffffffff. Paged output follows page order, then page-local row order.
   */
  componentIds: GraphDataView<'uint32'>;
  /** Number of rows sharing the published ID, or zero on an excluded row. */
  componentSizes: GraphDataView<'uint32'>;
  status: Required<GPUCandidateStatusPort & GPUIterationStatusPort & GPUCompletenessStatusPort> & {
    /** Number of distinct IDs in the published partition, excluding 0xffffffff. */
    componentCount: GPUStatusScalar;
    /** One on invalid global IDs, a failed input certificate or explicit semantic loss. */
    inputIncomplete: GPUStatusScalar;
  };
};

type SemanticPage<Input extends SplatSemanticInput> = {
  input: Input;
  /** Supplied neighbour lists in the same page-local row order as the semantic columns. */
  neighbors: GPUSplatNeighborsPort;
  /** Optional scene mask. Nonzero keeps the row. */
  mask?: GraphDataView<'uint32'>;
};

type PagedSemanticPage<Input extends SplatSemanticInput> = SemanticPage<Input> & {
  /** Unique uint32 per row across all supplied pages. 0xffffffff is reserved. */
  globalRowIds: GraphDataView<'uint32'>;
};

type SemanticSeams = {
  /** Paired, packed endpoint IDs from different pages. The pair is undirected. */
  leftIds: GraphDataView<'uint32'>;
  rightIds: GraphDataView<'uint32'>;
  /** Optional live prefix and producer evidence. Without count, all pairs are live. */
  status?: Partial<GPUCardinalityPort & GPUOverflowStatusPort> &
    GPUCandidateStatusPort &
    GPUCompletenessStatusPort;
};

type SemanticComponentInput<Input extends SplatSemanticInput> =
  | (SemanticPage<Input> & {pages?: never; seams?: never})
  | (Partial<Record<keyof SemanticPage<Input>, never>> & {
      /** One to 256 resident pages, including empty pages. */
      pages: readonly PagedSemanticPage<Input>[];
      /** Up to 65536 supplied cross-page pairs. */
      seams: SemanticSeams;
    });

/** Fixed-stride page-local neighbours and either lifted labels or lifted query/mask scores. */
export type GPUSplatSemanticComponentsProps = {
  id?: string;
  /** Relaxation rounds including the fixed-point check. Defaults to 32. */
  maximumIterations?: number;
  output: GPUSplatSemanticComponentsOutput;
} & (
  | (SemanticComponentInput<SplatSemanticInput & {labels: GraphDataView<'uint32'>}> & {
      mode: 'labels';
      minimumSimilarity?: never;
      parameters?: never;
    })
  | (SemanticComponentInput<SplatSemanticInput & {scores: GraphDataView<'float32'>}> &
      GPUSplatSemanticComponentsSettings & {
        mode: 'scores';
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
 * Stable IDs at convergence are minimum original row indices, or minimum supplied global IDs
 * with `pages` and `seams`. A seam is checked for two unique, nonmissing IDs from different pages
 * before the same semantic rule is applied. Invalid pairs are skipped and set candidateOverflow.
 * All rows with duplicate or reserved global IDs are excluded, and set inputIncomplete.
 * A supplied seam certificate other than one also sets inputIncomplete. A seam count beyond
 * capacity, requiredCount unequal to the live prefix, or upstream seam overflow clears
 * completeness through candidateOverflow. The live prefix still determines the links used.
 * Without a seam certificate this covers the supplied topology.
 * If the round budget is exhausted,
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
 * parameter contents, global row IDs, seam endpoints and seam status. Compile-time: id, mode,
 * maximumIterations, page order, capacities, row counts, view identities/layouts and optional
 * view presence. Without parameters, defaults are uploaded in
 * the same format. Inputs and outputs are single packed views, with separate output buffers.
 *
 * Limits: 524288 rows, 64 neighbour slots per row, and 64 relaxation rounds. Additional storage
 * includes a 4-byte word per neighbour slot plus row-linear offsets, flags, parents and counts.
 * Nonempty inputs require support for 256 invocations in the X dimension for the reductions.
 * Paged inputs share the row limit. Each seam capacity slot adds a solver vertex and two
 * adjacency words; the combined adjacency must fit the device storage binding. Paged results
 * require a stable ID for every original row. The operation reads no positions.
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
      'pages',
      'seams',
      'minimumSimilarity',
      'parameters',
      'maximumIterations',
      'output'
    ]);
    const {mode, parameters} = props;
    const id = props.id ?? SPLAT_SEMANTIC_COMPONENTS_ID;
    const identity = {id, contributor: 'GPUSplatSemanticComponents'};
    this.id = id;
    validateRequirement(
      id,
      mode === 'labels' || mode === 'scores',
      "mode must be 'labels' or 'scores'"
    );
    const {rowCount, inputs, inputViews, bindingViews} =
      props.pages === undefined
        ? captureSinglePageInput(identity, mode, props)
        : capturePagedInput(identity, mode, props);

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
      validateViewLength(
        id,
        'parameters',
        parameters,
        GPU_SPLAT_SEMANTIC_COMPONENTS_PARAMETER_LENGTH
      );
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
    validateRequirement(
      id,
      isPort(outputFields.status),
      'output.status must be given as an object'
    );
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
    const allInputViews = {...inputViews, parameters};
    const outputViews = {...rowOutputViews, ...statusViews};
    validateGraphOutputsDisjointFromInputs(id, outputViews, allInputViews);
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

    this.plan = {...inputs, id, mode, rowCount, settings, maximumIterations, output};
    this.graphViews = [...Object.values(allInputViews), ...Object.values(outputViews)];
    this.bindingViews = {
      ...bindingViews,
      ...(rowCount > 0 ? rowOutputViews : {}),
      parameters,
      ...statusViews
    };
    this.estimatedCommandNodeCount = getSplatSemanticComponentNodeBudget(this.plan);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateGraphViewsBelongToGraph(this.id, graph, this.graphViews);
    validateGraphChunkBindingRanges(graph, this.id, this.bindingViews);
    const requiredBindings = getSplatSemanticComponentBindingCount(this.plan);
    const storageBindingLimit = graph.device.limits.maxStorageBuffersPerShaderStage;
    validateRequirement(
      this.id,
      storageBindingLimit >= requiredBindings,
      `device.limits.maxStorageBuffersPerShaderStage must be at least ${requiredBindings}; received ${storageBindingLimit}`
    );
    const {rowCount} = this.plan;
    const paged = this.plan.kind === 'paged' ? this.plan.paged : undefined;
    const seamCapacity = paged?.seams.leftIds.length ?? 0;
    const vertexCount = rowCount + seamCapacity;
    let solverWorkgroupCount = 0;
    if (rowCount > 0) {
      // Both the published solver and the reductions use this width, even at zero solver rounds.
      const {layout} = preflightWGSLKernelNode(graph, {
        id: this.id,
        operation: `${this.id} component row count`,
        invocationCount: vertexCount,
        workgroupSize: COMPONENT_WORKGROUP_SIZE,
        bindings: []
      });
      solverWorkgroupCount = layout.x * layout.y * layout.z;
      const adjacencyLength =
        this.plan.kind === 'paged'
          ? this.plan.paged.localSlotCount + 2 * seamCapacity
          : rowCount * this.plan.page.neighbors.capacity;
      const filteredByteLength = adjacencyLength * Uint32Array.BYTES_PER_ELEMENT;
      const offsetsByteLength = (vertexCount + 1) * Uint32Array.BYTES_PER_ELEMENT;
      // Paged loss scratch includes one extra word and is bounded by the offset binding.
      const largestScratchByteLength = Math.max(filteredByteLength, offsetsByteLength);
      validateGPUStorageBindingByteLength(
        graph.device,
        this.id,
        'component adjacency scratch',
        largestScratchByteLength,
        paged
          ? 'reduce page rows, neighbors.capacity or seam capacity'
          : 'reduce the semantic row count or neighbors.capacity'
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

type SemanticValidationIdentity = Exclude<AnalysisValidationIdentity, string>;
type InputViews = Record<string, GraphDataView | undefined>;

function captureSinglePageInput(
  identity: SemanticValidationIdentity,
  mode: GPUSplatSemanticComponentsProps['mode'],
  props: Partial<SemanticPage<SplatSemanticInput>> & {seams?: SemanticSeams}
) {
  validateRequirement(identity.id, props.seams === undefined, 'seams requires pages');
  const {plan: page, inputViews, bindingViews} = captureSemanticPage(identity, mode, props);
  return {
    rowCount: page.rowCount,
    inputs: {kind: 'single' as const, page},
    inputViews,
    bindingViews
  };
}

function captureSemanticPage(
  identity: SemanticValidationIdentity,
  mode: GPUSplatSemanticComponentsProps['mode'],
  props: Partial<SemanticPage<SplatSemanticInput>>,
  readInputStatus = createSplatInputStatusReader(identity.id),
  pagePath = ''
) {
  const inputPath = `${pagePath}input`;
  const inputStatusPath = `${inputPath}.status`;
  const maskPath = `${pagePath}mask`;
  const {mask} = props;
  validateRequirement(identity, isPort(props.input), `${inputPath} must be given as an object`);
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
  const semanticPath = `${inputPath}.${semanticColumn}`;
  const semanticValues = input[semanticColumn];
  validateRequirement(identity, semanticValues != null, `${semanticPath} must be one packed view`);
  validateSinglePackedView(
    semanticValues,
    [mode === 'labels' ? 'uint32' : 'float32'],
    identity,
    semanticPath
  );
  const rowCount = semanticValues.length;
  validateCapacity(
    identity,
    `${semanticPath}.length`,
    rowCount,
    0,
    GPU_SPLAT_SEMANTIC_COMPONENTS_MAXIMUM_ROWS,
    'GPU_SPLAT_SEMANTIC_COMPONENTS_MAXIMUM_ROWS'
  );
  validateRequirement(identity, props.neighbors != null, `${pagePath}neighbors must be given`);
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
  const neighbors = readPageField(identity, pagePath || undefined, () =>
    snapshotSplatNeighborsPort(identity.id, neighborFields, rowCount)
  );
  if (mask !== undefined) validateUint32View(identity, maskPath, mask, rowCount);
  const semanticViews: Record<string, GraphDataView> = {[semanticPath]: semanticValues};
  for (const [name, format] of SEMANTIC_COLUMNS) {
    const view = input[name];
    if (name === semanticColumn || view === undefined) continue;
    const path = `${inputPath}.${name}`;
    validateSinglePackedView(view, [format], identity, path);
    if (name === 'validity') validateViewLength(identity, path, view, rowCount);
    semanticViews[path] = view;
  }
  let inputComplete: GPUStatusScalar | undefined;
  const inputLoss: GPUStatusScalar[] = [];
  const inputStatusViews: Record<string, GraphDataView> = {};
  if (input.status !== undefined) {
    validateRequirement(
      identity,
      isPort(input.status),
      `${inputStatusPath} must be given as an object`
    );
    // The shared status reader already receives the fully qualified status path.
    const inputStatus = readPageField(identity, pagePath ? '' : undefined, () =>
      readInputStatus(inputStatusPath, input.status, SEMANTIC_STATUS_FIELDS)
    );
    inputComplete = inputStatus.complete;
    validateRequirement(
      identity,
      inputComplete !== undefined,
      `${inputStatusPath}.complete must be one packed view`
    );
    for (const loss of [
      inputStatus.candidateOverflow,
      inputStatus.precisionCullCount,
      inputStatus.inputIncomplete
    ]) {
      if (loss !== undefined) inputLoss.push(loss);
    }
    for (const [name, view] of Object.entries(inputStatus)) {
      if (view === undefined) continue;
      const path = `${inputStatusPath}.${name}`;
      validateRequirement(
        identity,
        SEMANTIC_STATUS_FIELDS.some(field => field === name),
        `${path} is unsupported`
      );
      inputStatusViews[path] = view;
    }
  }
  const inputViews = {
    ...semanticViews,
    ...inputStatusViews,
    [`${pagePath}neighbors.indices`]: neighbors.indices,
    [`${pagePath}neighbors.counts`]: neighbors.counts,
    [`${pagePath}neighbors.status`]: neighbors.status,
    [`${pagePath}neighbors.squaredDistances`]: neighbors.squaredDistances,
    // The shared topology snapshot retains producer metadata only for the full producer port.
    [`${pagePath}neighbors.positions`]: neighborFields.positions,
    [`${pagePath}neighbors.radius`]:
      typeof neighborFields.radius === 'number' ? undefined : neighborFields.radius,
    [maskPath]: mask
  };
  const bindingViews = {
    ...(rowCount > 0
      ? {
          [semanticPath]: semanticValues,
          [`${inputPath}.validity`]: input.validity,
          [`${pagePath}neighbors.indices`]: neighbors.indices,
          [`${pagePath}neighbors.counts`]: neighbors.counts,
          [`${pagePath}neighbors.status`]: neighbors.status,
          [maskPath]: mask
        }
      : {}),
    ...inputStatusViews
  };
  const plan: SplatSemanticComponentPagePlan = {
    rowCount,
    semanticValues,
    validity: input.validity,
    inputComplete,
    inputLoss,
    neighbors,
    mask
  };
  return {plan, inputViews, bindingViews};
}

function readPageField<Value>(
  identity: SemanticValidationIdentity,
  pathPrefix: string | undefined,
  read: () => Value
): Value {
  const basePrefix = `${identity.id} `;
  try {
    return read();
  } catch (error) {
    if (
      pathPrefix === undefined ||
      !(error instanceof AnalysisValidationError) ||
      !error.message.startsWith(basePrefix)
    ) {
      throw error;
    }
    // Older packed-view callers put the field in the identity and report the generic path.
    const fieldPath =
      error.path === 'view' && error.id.startsWith(basePrefix)
        ? error.id.slice(basePrefix.length)
        : error.path;
    throw new AnalysisValidationError(
      identity,
      pathPrefix + error.message.slice(basePrefix.length),
      {
        code: error.code,
        path: pathPrefix + fieldPath,
        received: error.received,
        expected: error.expected
      }
    );
  }
}

function capturePagedInput(
  identity: SemanticValidationIdentity,
  mode: GPUSplatSemanticComponentsProps['mode'],
  props: {
    pages?: readonly PagedSemanticPage<SplatSemanticInput>[];
    seams?: SemanticSeams;
    input?: SplatSemanticInput;
    neighbors?: GPUSplatNeighborsPort;
    mask?: GraphDataView<'uint32'>;
  }
) {
  const {id} = identity;
  const {pages, seams} = props;
  validateRequirement(id, Array.isArray(pages), 'pages must be an array');
  validateRequirement(
    id,
    props.input === undefined && props.neighbors === undefined && props.mask === undefined,
    'pages cannot be supplied with input, neighbors or mask'
  );
  const pageCount = pages.length;
  validateCapacity(
    id,
    'pages.length',
    pageCount,
    1,
    MAXIMUM_SEMANTIC_PAGES,
    'MAXIMUM_SEMANTIC_PAGES'
  );
  const pageReferences = Array.from(
    {length: pageCount},
    (_, pageIndex): PagedSemanticPage<SplatSemanticInput> => pages[pageIndex]
  );
  validateRequirement(id, seams !== undefined && isPort(seams), 'seams must be given as an object');
  const {
    leftIds,
    rightIds,
    status: sourceStatus
  } = captureConstructionFields(seams, ['leftIds', 'rightIds', 'status']);
  validateSinglePackedView(leftIds, ['uint32'], identity, 'seams.leftIds');
  validateCapacity(
    id,
    'seams.leftIds.length',
    leftIds.length,
    0,
    MAXIMUM_SEAM_PAIRS,
    'MAXIMUM_SEAM_PAIRS'
  );
  validateUint32View(identity, 'seams.rightIds', rightIds, leftIds.length);
  const status: NonNullable<SemanticSeams['status']> =
    sourceStatus === undefined ? {} : captureSeamStatus(identity, sourceStatus);
  const inputViews: InputViews = {'seams.leftIds': leftIds, 'seams.rightIds': rightIds};
  const bindingViews: InputViews = {};
  for (const name of SEAM_STATUS_FIELDS) {
    inputViews[`seams.status.${name}`] = bindingViews[`seams.status.${name}`] = status[name];
  }

  let rowCount = 0;
  let localSlotCount = 0;
  const readInputStatus = createSplatInputStatusReader(id);
  const capturedPages = pageReferences.map((source, pageIndex) => {
    const path = `pages[${pageIndex}]`;
    validateRequirement(id, isPort(source), `${path} must be given as an object`);
    const page = captureConstructionFields(source, ['input', 'neighbors', 'mask', 'globalRowIds']);
    const {globalRowIds} = page;
    const capture = captureSemanticPage(identity, mode, page, readInputStatus, `${path}.`);
    validateUint32View(identity, `${path}.globalRowIds`, globalRowIds, capture.plan.rowCount);
    inputViews[`${path}.globalRowIds`] = globalRowIds;
    if (globalRowIds.length > 0) bindingViews[`${path}.globalRowIds`] = globalRowIds;
    Object.assign(inputViews, capture.inputViews);
    Object.assign(bindingViews, capture.bindingViews);
    const rowBase = rowCount;
    const slotBase = localSlotCount;
    rowCount += capture.plan.rowCount;
    localSlotCount += capture.plan.rowCount * capture.plan.neighbors.capacity;
    return {...capture.plan, pageIndex, globalRowIds, rowBase, slotBase};
  });
  validateCapacity(
    id,
    'pages total row count',
    rowCount,
    0,
    GPU_SPLAT_SEMANTIC_COMPONENTS_MAXIMUM_ROWS,
    'GPU_SPLAT_SEMANTIC_COMPONENTS_MAXIMUM_ROWS'
  );
  if (rowCount > 0 && leftIds.length > 0) {
    bindingViews['seams.leftIds'] = leftIds;
    bindingViews['seams.rightIds'] = rightIds;
  }
  return {
    rowCount,
    inputs: {
      kind: 'paged' as const,
      paged: {pages: capturedPages, seams: {leftIds, rightIds, status}, localSlotCount}
    },
    inputViews,
    bindingViews
  };
}

function captureSeamStatus(
  identity: SemanticValidationIdentity,
  source: NonNullable<SemanticSeams['status']>
) {
  validateRequirement(identity, isPort(source), 'seams.status must be given as an object');
  const original = getSeamStatusDeclarations(identity, source);
  const status = captureConstructionFields(source, SEAM_STATUS_FIELDS);
  const current = getSeamStatusDeclarations(identity, source);
  for (const name of SEAM_STATUS_FIELDS) {
    const path = `seams.status.${name}`;
    const before = original.get(name);
    const after = current.get(name);
    const captured = Object.hasOwn(status, name);
    const view = status[name];
    validateRequirement(
      identity,
      !before ||
        (after !== undefined && captured && Object.hasOwn(before.owner, name) && name in source),
      `${path} disappeared during capture`
    );
    // Compare accessor declarations without calling getters again. Data descriptors must name
    // the same view before and after capture, and their value must match the captured lookup.
    const stable =
      before && after
        ? before.owner === after.owner &&
          before.descriptor.configurable === after.descriptor.configurable &&
          before.descriptor.enumerable === after.descriptor.enumerable &&
          ('value' in before.descriptor
            ? 'value' in after.descriptor &&
              before.descriptor.writable === after.descriptor.writable &&
              Object.is(before.descriptor.value, view) &&
              Object.is(after.descriptor.value, view)
            : !('value' in after.descriptor) &&
              before.descriptor.get === after.descriptor.get &&
              before.descriptor.set === after.descriptor.set)
        : !before && !after && !captured;
    validateRequirement(identity, stable, `${path} changed during capture`);
    if (view !== undefined) validateUint32View(identity, path, view, 1);
  }
  return status;
}

function getSeamStatusDeclarations(identity: SemanticValidationIdentity, source: object) {
  const declarations = new Map<string, {owner: object; descriptor: PropertyDescriptor}>();
  for (
    let owner: object | null = source;
    owner && !isRootObjectPrototype(owner);
    owner = Object.getPrototypeOf(owner)
  ) {
    for (const name of Object.getOwnPropertyNames(owner)) {
      if (declarations.has(name)) continue;
      const descriptor = Object.getOwnPropertyDescriptor(owner, name);
      if (!descriptor) continue;
      if (
        name === 'constructor' &&
        owner !== source &&
        'value' in descriptor &&
        typeof descriptor.value === 'function'
      )
        continue;
      validateRequirement(
        identity,
        SEAM_STATUS_FIELDS.some(field => field === name),
        `seams.status.${name} is unsupported`
      );
      declarations.set(name, {owner, descriptor});
    }
  }
  return declarations;
}
