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
} from '../../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {getGLMFieldReductionLevelSizes} from '../../../analysis-core/kernels/glm-field-reduction';
import {getGlobalPoissonGLMNodes} from './global-poisson-glm-nodes';
import {
  GLOBAL_POISSON_GLM_DEFAULT_MAXIMUM_ITERATIONS,
  GLOBAL_POISSON_GLM_ID,
  GLOBAL_POISSON_GLM_OPERATION,
  GPU_GLOBAL_POISSON_GLM_PARAMETER_COUNT,
  validateGlobalPoissonGLMOptions,
  type GlobalPoissonGLMOptions
} from './global-poisson-glm-parameters';

/** @internal */
export const GLOBAL_POISSON_GLM_STATUS_FIELDS = [
  'validCount',
  'invalidCount',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'code'
] as const;

export type GPUGlobalPoissonGLMStatus = Required<GPUIterationStatusPort & GPUInvalidStatusPort> & {
  /** Number of unmasked rows admitted to the likelihood. */
  validCount: GPUStatusScalar;
  /** GLOBAL_POISSON_GLM_STATUS code. Zero includes usable iteration-budget exits. */
  code: GPUStatusScalar;
};

export type GPUGlobalPoissonGLMOutput = {
  /** Expected counts in input row order. Excluded rows and failed fits publish NaN. */
  fittedMeans: GraphDataView<'float32'>;
  /** Intercept followed by the supplied columns in order. Failed fits publish NaN. */
  coefficients: GraphDataView<'float32'>;
  /** One uint32: one for a usable iterate, including a usable iteration-budget exit. */
  validity: GPUStatusScalar;
  status: GPUGlobalPoissonGLMStatus;
};

export type GPUGlobalPoissonGLMProps = GlobalPoissonGLMOptions & {
  id?: string;
  /** One nonnegative integral count per observation, at most 2^24. */
  response: GraphDataView<'float32'>;
  /**
   * Row-major design without the intercept, values in [-1024, 1024]. Omit for zero columns.
   * A nonzero GPU column needs a normal float32 weighted sum of squares (at least 2^-126).
   */
  predictors?: GraphDataView<'float32'>;
  /** Fixed log exposure in [-20, 20] per observation. Omitted means zero log offset. */
  offset?: GraphDataView<'float32'>;
  /** One uint32 per observation. Zero excludes the row before its values are examined. */
  mask?: GraphDataView<'uint32'>;
  /** One float32 value from getGPUGlobalPoissonGLMParameterValues. */
  parameters: GraphDataView<'float32'>;
  output: GPUGlobalPoissonGLMOutput;
};

/**
 * Reference-tier global Poisson regression with a log link, implicit intercept and fixed offset.
 * Fixed-order parallel row reductions feed a bounded serial dense solve. Prefer the binary64
 * CPU operation for host-resident inputs or when float32 conditioning limits the fit.
 *
 * Compile-time: predictorCount, maximumIterations, view shapes and optional view presence.
 * Per-frame: contents of the input views. Out-of-range unmasked rows are counted and omitted.
 */
export class GPUGlobalPoissonGLM implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: Readonly<GPUGlobalPoissonGLMProps>;
  readonly estimatedCommandNodeCount: number;

  constructor(props: GPUGlobalPoissonGLMProps) {
    const snapshot = captureConstructionFields(props, [
      'id',
      'response',
      'predictorCount',
      'predictors',
      'offset',
      'mask',
      'parameters',
      'maximumIterations',
      'output'
    ]);
    const id = snapshot.id ?? GLOBAL_POISSON_GLM_ID;
    this.id = id;
    const identity = {id, contributor: GLOBAL_POISSON_GLM_OPERATION};
    validateRequirement(id, snapshot.output != null, 'output must supply all result views');
    const output = captureConstructionFields(snapshot.output, [
      'fittedMeans',
      'coefficients',
      'validity',
      'status'
    ]);
    validateRequirement(id, output.status != null, 'output.status must supply all status scalars');
    const status = captureWritableStatusFields(id, output.status, GLOBAL_POISSON_GLM_STATUS_FIELDS);
    this.props = Object.freeze({...snapshot, output: Object.freeze({...output, status})});

    const inputs = getInputViews(this.props);
    const outputs = getOutputViews(this.props.output);
    validateSinglePackedView(snapshot.response, ['float32'], identity, 'response');
    const rowCount = snapshot.response.length;
    const {predictorCount, maximumIterations = GLOBAL_POISSON_GLM_DEFAULT_MAXIMUM_ITERATIONS} =
      snapshot;
    validateGlobalPoissonGLMOptions(id, snapshot, rowCount, true);
    validateRequirement(
      id,
      (predictorCount === 0) === (snapshot.predictors === undefined),
      'predictors must be supplied exactly when predictorCount is positive'
    );
    for (const [name, view] of Object.entries(inputs)) {
      if (name === 'response') continue;
      if (view === undefined && (name === 'predictors' || name === 'offset' || name === 'mask')) {
        continue;
      }
      validateSinglePackedView(view!, name === 'mask' ? ['uint32'] : ['float32'], identity, name);
      const length =
        name === 'predictors'
          ? rowCount * predictorCount
          : name === 'parameters'
            ? GPU_GLOBAL_POISSON_GLM_PARAMETER_COUNT
            : rowCount;
      validateViewLength(id, name, view!, length);
    }
    for (const [name, view] of Object.entries(outputs)) {
      const scalar = name === 'output.validity' || name.startsWith('output.status.');
      validateSinglePackedView(view, scalar ? ['uint32'] : ['float32'], identity, name);
      if (scalar) {
        validateViewLength(id, name, view, 1);
      } else {
        const minimum = name === 'output.coefficients' ? predictorCount + 1 : rowCount;
        validateRequirement(
          id,
          view.length >= minimum,
          `${name} must have at least ${minimum} rows`
        );
      }
    }
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    validateDisjointWritableViews(id, getStatusViews(this.props.output), {
      strictAlignedBindings: true
    });

    const levels = getGLMFieldReductionLevelSizes(rowCount).length;
    this.estimatedCommandNodeCount = 7 + 2 * levels + maximumIterations * (3 + 2 * levels);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const views = {...getInputViews(this.props), ...getOutputViews(this.props.output)};
    validateGraphViewsBelongToGraph(this.id, graph, Object.values(views));
    validateGraphChunkBindingRanges(graph, this.id, views);
    return getGlobalPoissonGLMNodes(graph, this.id, this.props);
  }
}

function getInputViews({response, predictors, offset, mask, parameters}: GPUGlobalPoissonGLMProps) {
  return {response, predictors, offset, mask, parameters};
}

function getStatusViews({validity, status}: GPUGlobalPoissonGLMOutput) {
  return {
    'output.validity': validity,
    'output.status.validCount': status.validCount,
    'output.status.invalidCount': status.invalidCount,
    'output.status.iterationCount': status.iterationCount,
    'output.status.converged': status.converged,
    'output.status.iterationLimitReached': status.iterationLimitReached,
    'output.status.code': status.code
  };
}

function getOutputViews(output: GPUGlobalPoissonGLMOutput) {
  return {
    'output.fittedMeans': output.fittedMeans,
    'output.coefficients': output.coefficients,
    ...getStatusViews(output)
  };
}
