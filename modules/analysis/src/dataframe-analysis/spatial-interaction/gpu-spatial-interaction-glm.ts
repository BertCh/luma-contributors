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
  GPUIterationStatusPort,
  GPUInvalidStatusPort,
  GPUStatusScalar
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateOption,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getSpatialInteractionGLMNodes,
  getSpatialInteractionGLMReductionSizes
} from './spatial-interaction-glm-nodes';
import {
  GPU_SPATIAL_INTERACTION_GLM_PARAMETER_COUNT,
  SPATIAL_INTERACTION_GLM_DEFAULT_MAXIMUM_ITERATIONS,
  SPATIAL_INTERACTION_GLM_FAMILIES,
  SPATIAL_INTERACTION_GLM_ID,
  type SpatialInteractionGLMFamily
} from './spatial-interaction-glm-parameters';

/** Bound the serial Cholesky solve to an intercept and eight slopes. */
export const GPU_SPATIAL_INTERACTION_GLM_MAXIMUM_COVARIATE_COUNT = 8;
/** Bound the packed design to 32 MiB and keep reduced row counts exact in float32. */
export const GPU_SPATIAL_INTERACTION_GLM_MAXIMUM_PAIR_COUNT = 2 ** 20;
/** Bound graph expansion by the number of unrolled Fisher-scoring rounds. */
export const GPU_SPATIAL_INTERACTION_GLM_MAXIMUM_ITERATIONS = 128;

const STATUS_FIELDS = [
  'validCount',
  'invalidCount',
  'iterationCount',
  'converged',
  'iterationLimitReached'
] as const;

export type GPUSpatialInteractionGLMStatus = Required<
  GPUIterationStatusPort & GPUInvalidStatusPort
> & {
  /** Number of well-formed observed cells admitted to the design. */
  validCount: GPUStatusScalar;
};

export type GPUSpatialInteractionGLMOutput = {
  /** One expected count per OD cell. Structural zeros predict zero and missing cells predict NaN. */
  predictions: GraphDataView<'float32'>;
  /** Intercept followed by the slopes in input column order. */
  coefficients: GraphDataView<'float32'>;
  /** sqrt(diag(inverse expected information)), conditional on dispersion. NaN until converged. */
  coefficientStandardErrors: GraphDataView<'float32'>;
  /** One uint32: 1 for a numerically usable fit, including a usable budget exit. */
  validity: GPUStatusScalar;
  status: GPUSpatialInteractionGLMStatus;
};

export type GPUSpatialInteractionGLMProps = {
  id?: string;
  family?: SpatialInteractionGLMFamily;
  /** Nonnegative integral counts, at most 2^24, one per explicitly supplied OD cell. */
  flows: GraphDataView<'float32'>;
  /** The intercept is implicit and excluded from this count. */
  covariateCount: number;
  /** Packed pair-major design of flows.length * covariateCount elements. Observed values must be in [-1024, 1024]. */
  covariates: GraphDataView<'float32'>;
  /** Fixed log exposure or another known log-mean contribution, one per cell. */
  offset?: GraphDataView<'float32'>;
  /** 0 structural zero (requires zero flow), 1 observed, 2 missing. Omitted means all observed. */
  pairState?: GraphDataView<'uint32'>;
  /** Per-frame [tolerance, dispersion] from getGPUSpatialInteractionGLMParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Fisher-scoring budget, including zero. Default 64. */
  maximumIterations?: number;
  output: GPUSpatialInteractionGLMOutput;
};

/**
 * Reference-tier log-link count regression over supplied independent OD cells. Fits an intercept
 * and up to eight covariates using damped Fisher scoring. It accepts a fixed NB2 dispersion and
 * computes model-based standard errors from the information at the final coefficients.
 *
 * Compile-time: family, covariateCount, maximumIterations, view shapes and optional view presence.
 * Per-frame: all view contents. Observed offsets and fitted log means must lie in [-60, 60].
 * The design must have full rank on the observed cells and the observed total must be positive.
 */
export class GPUSpatialInteractionGLM implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: Readonly<GPUSpatialInteractionGLMProps>;
  readonly estimatedCommandNodeCount: number;

  constructor(props: GPUSpatialInteractionGLMProps) {
    const snapshot = captureConstructionFields(props, [
      'id',
      'family',
      'flows',
      'covariateCount',
      'covariates',
      'offset',
      'pairState',
      'parameters',
      'maximumIterations',
      'output'
    ]);
    this.id = snapshot.id ?? SPATIAL_INTERACTION_GLM_ID;
    const {id} = this;
    const identity = {id, contributor: 'GPUSpatialInteractionGLM'};
    validateRequirement(id, snapshot.output != null, 'output must supply all result views');
    const output = captureConstructionFields(snapshot.output, [
      'predictions',
      'coefficients',
      'coefficientStandardErrors',
      'validity',
      'status'
    ]);
    validateRequirement(id, output.status != null, 'output.status must supply all status scalars');
    const status = captureWritableStatusFields(id, output.status, STATUS_FIELDS);
    this.props = Object.freeze({...snapshot, output: Object.freeze({...output, status})});
    const {
      covariateCount,
      maximumIterations = SPATIAL_INTERACTION_GLM_DEFAULT_MAXIMUM_ITERATIONS,
      family = 'poisson'
    } = this.props;
    validateOption(id, 'family', family, SPATIAL_INTERACTION_GLM_FAMILIES);
    validateCapacity(
      id,
      'covariateCount',
      covariateCount,
      1,
      GPU_SPATIAL_INTERACTION_GLM_MAXIMUM_COVARIATE_COUNT
    );
    validateCapacity(
      id,
      'maximumIterations',
      maximumIterations,
      0,
      GPU_SPATIAL_INTERACTION_GLM_MAXIMUM_ITERATIONS
    );

    const inputs = getInputViews(this.props);
    const outputs = getOutputViews(this.props.output);
    for (const [name, view] of Object.entries(inputs)) {
      if ((name === 'offset' || name === 'pairState') && view === undefined) continue;
      validateRequirement(id, view != null, `${name} must be one packed view`);
      validateSinglePackedView(
        view,
        name === 'pairState' ? ['uint32'] : ['float32'],
        identity,
        name
      );
    }
    for (const [name, view] of Object.entries(outputs)) {
      const isScalar = name === 'output.validity' || name.startsWith('output.status.');
      validateSinglePackedView(view, isScalar ? ['uint32'] : ['float32'], identity, name);
      if (isScalar) validateViewLength(id, name, view, 1);
    }
    const pairCount = this.props.flows.length;
    validateCapacity(
      id,
      'flows.length',
      pairCount,
      1,
      GPU_SPATIAL_INTERACTION_GLM_MAXIMUM_PAIR_COUNT
    );
    validateViewLength(id, 'covariates', this.props.covariates, pairCount * covariateCount);
    validateViewLength(
      id,
      'parameters',
      this.props.parameters,
      GPU_SPATIAL_INTERACTION_GLM_PARAMETER_COUNT
    );
    if (this.props.offset !== undefined) {
      validateViewLength(id, 'offset', this.props.offset, pairCount);
    }
    if (this.props.pairState !== undefined) {
      validateViewLength(id, 'pairState', this.props.pairState, pairCount);
    }
    for (const [name, view, minimum] of [
      ['output.predictions', output.predictions, pairCount],
      ['output.coefficients', output.coefficients, covariateCount + 1],
      ['output.coefficientStandardErrors', output.coefficientStandardErrors, covariateCount + 1]
    ] as const) {
      validateRequirement(id, view.length >= minimum, `${name} must have at least ${minimum} rows`);
    }
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    validateDisjointWritableViews(id, getCoefficientOutputViews(output), {
      strictAlignedBindings: true
    });
    validateDisjointWritableViews(id, getStatusOutputViews(output), {strictAlignedBindings: true});

    const levelCount = getSpatialInteractionGLMReductionSizes(pairCount).length;
    const initialAndFinalLevels = this.props.offset ? 3 * levelCount : 2 * levelCount;
    this.estimatedCommandNodeCount =
      5 + initialAndFinalLevels + maximumIterations * (3 + 2 * levelCount);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const views = {...getInputViews(this.props), ...getOutputViews(this.props.output)};
    validateGraphViewsBelongToGraph(this.id, graph, Object.values(views));
    validateGraphChunkBindingRanges(graph, this.id, views);
    return getSpatialInteractionGLMNodes(graph, this.id, this.props);
  }
}

function getInputViews(props: Readonly<GPUSpatialInteractionGLMProps>) {
  const {flows, covariates, offset, pairState, parameters} = props;
  return {flows, covariates, offset, pairState, parameters};
}

function getOutputViews(output: GPUSpatialInteractionGLMOutput) {
  return {
    'output.predictions': output.predictions,
    ...getCoefficientOutputViews(output),
    ...getStatusOutputViews(output)
  };
}

function getCoefficientOutputViews(output: GPUSpatialInteractionGLMOutput) {
  return {
    'output.coefficients': output.coefficients,
    'output.coefficientStandardErrors': output.coefficientStandardErrors
  };
}

function getStatusOutputViews(output: GPUSpatialInteractionGLMOutput) {
  return {
    'output.validity': output.validity,
    'output.status.validCount': output.status.validCount,
    'output.status.invalidCount': output.status.invalidCount,
    'output.status.iterationCount': output.status.iterationCount,
    'output.status.converged': output.status.converged,
    'output.status.iterationLimitReached': output.status.iterationLimitReached
  };
}
