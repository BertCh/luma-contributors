// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUIterationStatusPort} from '../../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {validateDisjointWritableViews} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateGPUSpatialWeights,
  type GPUSpatialWeights
} from '../../spatial-weights/spatial-weights';
import {
  validateWeightsLossSources,
  validateWeightsOverflowEvidence
} from '../../spatial-weights/spatial-weights-loss';
import {snapshotWeightsDescription} from '../../spatial-weights/weights-construction-snapshot';
import {getBYM2ConditionalModeNodes} from './bym2-conditional-mode-nodes';
import {
  BYM2_PARAMETER_COUNT,
  GPU_BYM2_MAXIMUM_ITERATIONS,
  GPU_BYM2_MAXIMUM_ROW_COUNT,
  GPU_BYM2_MAXIMUM_SLOT_COUNT
} from './bym2-parameters';

const STATUS_FIELDS = [
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'inputIncomplete'
] as const;
const OUTPUT_FIELDS = [
  'structuredEffects',
  'unstructuredEffects',
  'logRelativeRisks',
  'fittedCounts'
] as const;

/** One caller-owned uint32 scalar per field. */
export type GPUBYM2ConditionalModeStatus = Required<GPUIterationStatusPort> & {
  /** One when the weights declare overflow, candidate overflow, or incomplete input. */
  inputIncomplete: GraphDataView<'uint32'>;
};

/** Caller-owned outputs in input area order. All four float views receive NaN on invalid fits. */
export type GPUBYM2ConditionalModeOutput = {
  /** Additive spatial effect on the log-risk scale. Its sum is zero to float32 precision. */
  structuredEffects: GraphDataView<'float32'>;
  /** Additive independent effect on the log-risk scale. */
  unstructuredEffects: GraphDataView<'float32'>;
  /** Sum of the two effects. Exponentiate for relative risk. */
  logRelativeRisks: GraphDataView<'float32'>;
  /** Conditional Poisson means at the reported iterate, including the expected-count offset. */
  fittedCounts: GraphDataView<'float32'>;
  /** One for a finite iterate, including a budget exit. */
  validity: GraphDataView<'uint32'>;
  status: GPUBYM2ConditionalModeStatus;
};

export type GPUBYM2ConditionalModeProps = {
  /** Defaults to 'bym2-conditional-mode'. Must be unique within the graph. */
  id?: string;
  /** Original observed integer counts, each at most GPU_BYM2_MAXIMUM_COUNT. */
  counts: GraphDataView<'uint32'>;
  /** Nonnegative finite Poisson offsets as expected counts. Zero requires zero observed count. */
  expectedCounts: GraphDataView<'float32'>;
  /** One connected symmetric CSR graph on the same rows. Positive weights are conductances. */
  weights: GPUSpatialWeights & {
    status?: GPUSpatialWeights['status'] & {inputIncomplete?: GraphDataView<'uint32'>};
  };
  /** Three float32 scalars from getGPUBYM2ConditionalModeParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Newton update budget, including zero. Defaults to 24. */
  maximumIterations?: number;
  output: GPUBYM2ConditionalModeOutput;
};

/**
 * Conditional Poisson BYM2 posterior mode for fixed mixing and precision, with expected
 * counts defining the baseline (zero additional intercept). The structured prior uses the
 * weighted graph Laplacian scaled by the geometric mean of its constrained marginal variances.
 * Zero-weight slots do not connect areas. The independent effect has a standard Gaussian prior
 * before mixing and precision are applied. At zero mixing, the connected graph is validated
 * without factoring its spatial precision.
 *
 * Reference tier. A single invocation scales a graph of 2–16 areas and each gated Newton round
 * factors a dense system with at most 31 coordinates. Invalid input or numerical failure
 * invalidates the entire fit. An unconverged budget exit publishes the last finite iterate.
 *
 * Compile-time: view shapes and maximumIterations. Per-frame: all input view contents, including
 * weights and parameters. No positions are read. Reference: Riebler et al. (2016),
 * doi:10.1177/0962280216660421.
 */
export class GPUBYM2ConditionalMode implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: Readonly<GPUBYM2ConditionalModeProps>;
  readonly maximumIterations: number;
  readonly estimatedCommandNodeCount: number;
  private readonly views: readonly GraphDataView[];

  constructor(props: GPUBYM2ConditionalModeProps) {
    const input = captureConstructionFields(props, [
      'id',
      'counts',
      'expectedCounts',
      'weights',
      'parameters',
      'maximumIterations',
      'output'
    ]);
    const id = input.id ?? 'bym2-conditional-mode';
    const identity = {id, contributor: 'GPUBYM2ConditionalMode'};
    validateRequirement(
      id,
      input.weights !== null && typeof input.weights === 'object',
      'weights must be one packed square CSR graph'
    );
    validateRequirement(
      id,
      input.output !== null && typeof input.output === 'object',
      'output must contain four one-row-per-area views and status'
    );
    const suppliedWeights: GPUBYM2ConditionalModeProps['weights'] & {chunks?: unknown} =
      input.weights;
    const {chunks, ...packedWeights} = captureConstructionFields(suppliedWeights, [
      'offsets',
      'neighbors',
      'weights',
      'distances',
      'status',
      'information',
      'spatialContext',
      'chunks'
    ]);
    validateRequirement(id, chunks === undefined, 'weights must be one packed square CSR graph');
    const weights = snapshotWeightsDescription(packedWeights);
    const output = captureConstructionFields(input.output, [
      ...OUTPUT_FIELDS,
      'validity',
      'status'
    ]);
    validateRequirement(
      id,
      output.status !== null && typeof output.status === 'object',
      'output.status must contain four one-row uint32 views'
    );
    const status = captureWritableStatusFields(id, output.status, STATUS_FIELDS);
    this.id = id;
    this.props = Object.freeze({...input, weights, output: Object.freeze({...output, status})});
    this.maximumIterations = input.maximumIterations ?? 24;
    validateCapacity(
      id,
      'maximumIterations',
      this.maximumIterations,
      0,
      GPU_BYM2_MAXIMUM_ITERATIONS
    );
    validateSinglePackedView(input.counts, ['uint32'], identity, 'counts');
    validateSinglePackedView(input.expectedCounts, ['float32'], identity, 'expectedCounts');
    validateSinglePackedView(input.parameters, ['float32'], identity, 'parameters');
    const rowCount = input.counts.length;
    validateCapacity(id, 'counts.length', rowCount, 2, GPU_BYM2_MAXIMUM_ROW_COUNT);
    validateViewLength(id, 'expectedCounts', input.expectedCounts, rowCount);
    validateViewLength(id, 'parameters', input.parameters, BYM2_PARAMETER_COUNT);

    validateGPUSpatialWeights(id, weights);
    validateViewLength(id, 'weights.offsets', weights.offsets, rowCount + 1);
    validateCapacity(
      id,
      'weights.neighbors.length',
      weights.neighbors.length,
      1,
      GPU_BYM2_MAXIMUM_SLOT_COUNT
    );
    validateWeightsOverflowEvidence(id, weights);
    validateWeightsLossSources(id, [weights], true);
    const inheritedIncomplete = weights.status?.inputIncomplete;
    if (inheritedIncomplete !== undefined) {
      validateSinglePackedView(
        inheritedIncomplete,
        ['uint32'],
        identity,
        'weights.status.inputIncomplete'
      );
    }

    const effects = {
      structuredEffects: output.structuredEffects,
      unstructuredEffects: output.unstructuredEffects,
      logRelativeRisks: output.logRelativeRisks,
      fittedCounts: output.fittedCounts
    };
    for (const field of OUTPUT_FIELDS) {
      validateSinglePackedView(effects[field], ['float32'], identity, `output.${field}`);
      validateViewLength(id, `output.${field}`, effects[field], rowCount);
    }
    validateSinglePackedView(output.validity, ['uint32'], identity, 'output.validity');
    validateViewLength(id, 'output.validity', output.validity, 1);
    for (const field of STATUS_FIELDS) {
      validateSinglePackedView(status[field], ['uint32'], identity, `output.status.${field}`);
      validateViewLength(id, `output.status.${field}`, status[field], 1);
    }
    const inputs = {
      counts: input.counts,
      expectedCounts: input.expectedCounts,
      parameters: input.parameters,
      'weights.offsets': weights.offsets,
      'weights.neighbors': weights.neighbors,
      'weights.weights': weights.weights,
      'weights.distances': weights.distances,
      ...Object.fromEntries(
        Object.entries(weights.status ?? {}).map(
          ([field, view]) => [`weights.status.${field}`, view] as const
        )
      )
    };
    const statusOutputs = {
      'output.validity': output.validity,
      ...Object.fromEntries(
        STATUS_FIELDS.map(field => [`output.status.${field}`, status[field]] as const)
      )
    };
    const outputs = {...effects, ...statusOutputs};
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    validateDisjointWritableViews(id, effects, {strictAlignedBindings: true});
    validateDisjointWritableViews(id, statusOutputs, {strictAlignedBindings: true});
    this.views = [
      ...Object.values(inputs).filter(view => view !== undefined),
      ...Object.values(outputs)
    ];
    this.estimatedCommandNodeCount = 4 + 2 * this.maximumIterations;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(graph: GPUCommandGraph<Parameters>): GPUCommandNode<Parameters>[] {
    validateGraphViewsBelongToGraph(this.id, graph, this.views);
    return getBYM2ConditionalModeNodes(graph, this);
  }
}
