// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../../analysis-core/contracts/spatial-context';
import type {GPUInvalidStatusPort, GPUStatusScalar} from '../../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateSinglePackedView,
  validateGPUStorageBindingByteLength,
  validateGraphViewsBelongToGraph,
  validateGraphOutputsDisjointFromInputs
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {validateSpatialOutputViews} from '../../spatial-clustering/spatial-output-validation';
import {validatePointProcessView} from '../point-process-utils';
import {
  createSurveyVarianceNodes,
  MAXIMUM_LOCAL_VARIANCE_SITE_COUNT
} from './survey-variance-nodes';

export type GPUSpatialSampleLocalVarianceOutput = {
  /** Local-neighborhood estimate for the Horvitz–Thompson total, in squared total units. */
  variance: GraphDataView<'float32'>;
  /** One if the estimator produced a finite result for this draw, zero if variance is NaN. */
  validity: GPUStatusScalar;
  status: Required<Pick<GPUInvalidStatusPort, 'invalidCount'>>;
};

export type GPUSpatialSampleLocalVarianceProps = {
  id?: string;
  /** Planar coordinates with the native distance metric. */
  spatialContext?: GPUSpatialContext;
  /** One row per observed site of a single stratum. */
  positions: GraphDataView<'float32x2'>;
  /** Finite response values, in the same order as positions. */
  values: GraphDataView<'float32'>;
  /** The realized sample's analysis probabilities, positive normal float32 values at most 1. */
  inclusionProbabilities: GraphDataView<'float32'>;
  /** Optional one-word uint32 parameter view containing the finite target population count. */
  parameters?: GraphDataView<'uint32'>;
  output: GPUSpatialSampleLocalVarianceOutput;
};

/** @internal Shared spatial contract for the command contributor and named operations. */
export function resolveSurveyVarianceSpatialContext(id: string, context?: GPUSpatialContext) {
  return resolveGPUSpatialContext(id, context, {
    ...GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
    metrics: ['native'],
    measure: 'distance'
  });
}

/** Pack the population count for per-frame local-variance parameters. */
export function getGPUSpatialSampleLocalVarianceParameterValues(
  populationCount: number,
  id = 'spatial-sample-local-variance'
): Uint32Array {
  validateCapacity(id, 'populationCount', populationCount);
  return Uint32Array.of(populationCount);
}

/**
 * Stevens–Olsen (2003) local-neighborhood estimator for one realized, finite planar stratum.
 * Start each neighborhood with the site and its three nearest neighbors. Symmetrize membership,
 * then project inverse-probability rank-taper weights onto unit row and column sums by least
 * squares. Sum the resulting local contrasts of the response divided by its inclusion probability.
 *
 * Reference tier: exhaustive planar neighbor search and a small dense solve, capped at 32 sites.
 * A noncensus draw needs at least four sites. A census returns zero. With parameters, a
 * population smaller than the draw, or an all-certainty draw smaller than the population,
 * publishes NaN. Omit parameters to use the convention that all probabilities of one identify
 * a census. Invalid sites are counted and invalidate the estimate. A nonfinite calculation or
 * failed weight solve also returns NaN with validity zero. A materially negative estimate from
 * the signed least-squares weights also publishes NaN. Negative roundoff within the contrast-sum
 * tolerance is clamped to zero.
 *
 * Validity confirms a computable local estimate. For response-dependent sampling it gives no
 * guarantee of unbiasedness or agreement with design variance over repeated draws.
 *
 * Compile-time: packed view topology and spatial context. Per-frame: view contents, including
 * the target population count when the parameters view is supplied.
 */
export class GPUSpatialSampleLocalVariance implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: Readonly<GPUSpatialSampleLocalVarianceProps>;
  readonly spatialContext: GPUSpatialContext;

  constructor(inputProps: GPUSpatialSampleLocalVarianceProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'spatialContext',
      'positions',
      'values',
      'inclusionProbabilities',
      'parameters',
      'output'
    ]);
    const id = captured.id ?? 'spatial-sample-local-variance';
    const output = captureConstructionFields(captured.output, ['variance', 'validity', 'status']);
    const status = captureWritableStatusFields(id, output.status, ['invalidCount']);
    const props = Object.freeze({...captured, output: Object.freeze({...output, status})});
    this.id = id;
    this.spatialContext = resolveSurveyVarianceSpatialContext(id, props.spatialContext);
    validateSinglePackedView(
      props.positions,
      ['float32x2'],
      {id, contributor: 'point-process'},
      'positions'
    );
    const siteCount = props.positions.length;
    validateCapacity(id, 'positions rows', siteCount, 1, MAXIMUM_LOCAL_VARIANCE_SITE_COUNT);
    if (props.parameters !== undefined) {
      validatePointProcessView(id, 'parameters', props.parameters, ['uint32'], 1);
    }
    validatePointProcessView(id, 'values', props.values, ['float32'], siteCount);
    validatePointProcessView(
      id,
      'inclusionProbabilities',
      props.inclusionProbabilities,
      ['float32'],
      siteCount
    );
    validatePointProcessView(id, 'output.variance', output.variance, ['float32'], 1);
    validatePointProcessView(id, 'output.validity', output.validity, ['uint32'], 1);
    validatePointProcessView(id, 'output.status.invalidCount', status.invalidCount, ['uint32'], 1);
    const outputs = {
      'output.variance': output.variance,
      'output.validity': output.validity,
      'output.status.invalidCount': status.invalidCount
    };
    validateGraphOutputsDisjointFromInputs(id, outputs, {
      positions: props.positions,
      values: props.values,
      inclusionProbabilities: props.inclusionProbabilities,
      parameters: props.parameters
    });
    validateSpatialOutputViews(id, outputs, [Object.values(outputs)]);
    this.props = props;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const views = {
      positions: props.positions,
      values: props.values,
      inclusionProbabilities: props.inclusionProbabilities,
      parameters: props.parameters,
      'output.variance': props.output.variance,
      'output.validity': props.output.validity,
      'output.status.invalidCount': props.output.status.invalidCount
    };
    validateGraphViewsBelongToGraph(id, graph, Object.values(views));
    validateGraphChunkBindingRanges(graph, id, views);
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'squared distance scratch',
      props.positions.length ** 2 * 16,
      'reduce positions rows'
    );
    return createSurveyVarianceNodes(graph, id, props);
  }
}
