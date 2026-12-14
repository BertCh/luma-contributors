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
  GPUApproximationStatusPort,
  GPUIterationStatusPort
} from '../../analysis-core/contracts/status';
import type {GPUSolverStatusPort} from '../../analysis-core/contracts/inference';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateGPUSpatialWeights,
  validateGPUSpatialWeightsStoppingStatus,
  type GPUSpatialWeights
} from '../spatial-weights/spatial-weights';
import {validateRegressionOutputDispatches} from '../spatial-regression/regression-output-dispatches';
import {
  getRegressionCompletenessViews,
  getRegressionLossFoldCount
} from '../spatial-regression/regression-weights-completeness';
import {snapshotRegressionWeights} from '../spatial-regression/regression-weights-snapshot';
import {getPanelErrorRandomEffectsNodes} from './spatial-panel-error-random-effects-nodes';
import {
  GPU_PANEL_ERROR_RANDOM_EFFECTS_PARAMETER_LENGTH,
  GPU_PANEL_ERROR_RANDOM_EFFECTS_SUMMARY_LENGTH,
  PANEL_ERROR_RANDOM_EFFECTS_ID,
  PANEL_ERROR_RANDOM_EFFECTS_STATUS_FIELDS as STATUS_FIELDS,
  validatePanelErrorRandomEffectsDimensions
} from './spatial-panel-error-random-effects-parameters';

export type GPUSpatialPanelErrorRandomEffectsMaximumLikelihoodOutput = {
  /** Intercept followed by the predictor coefficients. */
  coefficients: GraphDataView<'float32'>;
  /**
   * Six float32 slots indexed by GPU_PANEL_ERROR_RANDOM_EFFECTS_SUMMARY.
   * Boundary bits: 1 = spatial endpoint; 2 = zero variance ratio; 4 = upper variance-ratio bound.
   */
  summary: GraphDataView<'float32'>;
  /** Optional marginal residual y - X beta, in input order. */
  residuals?: GraphDataView<'float32'>;
  /** Optional CR0 covariance of the intercept and slopes, conditional on fitted lambda and ratio. */
  clusteredCovariance?: {
    axis: 'entity' | 'time';
    /** Row-major (predictorCount + 1) square matrix. */
    matrix: GraphDataView<'float32'>;
    /** One when the covariance is finite and the fit is usable, including a usable budget exit. */
    validity: GraphDataView<'uint32'>;
  };
  /**
   * See GPU_PANEL_ERROR_RANDOM_EFFECTS_STATUS for code. Converged means the grid spacing met the
   * requested tolerance. Approximation is one for each usable fit, since the search is discrete.
   */
  status: Required<GPUIterationStatusPort & GPUApproximationStatusPort> &
    Pick<GPUSolverStatusPort, 'code'>;
};

export type GPUSpatialPanelErrorRandomEffectsMaximumLikelihoodProps = {
  id?: string;
  /** Packed period-major observations, with predictors contiguous within each row. */
  predictors: GraphDataView<'float32'>;
  response: GraphDataView<'float32'>;
  /** Time-invariant entity CSR, with finite nonnegative weights. */
  weights: GPUSpatialWeights;
  periodCount: number;
  predictorCount: number;
  /** Packed per-frame values from getGPUSpatialPanelErrorRandomEffectsParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Number of grid evaluations, including the initial grid. Defaults to 5. */
  maximumIterations?: number;
  output: GPUSpatialPanelErrorRandomEffectsMaximumLikelihoodOutput;
};

/**
 * Reference-tier Gaussian spatial-error ML for independent unit random intercepts. The
 * idiosyncratic error satisfies (I - lambda W) u_t = epsilon_t. This is the
 * Anselin–Baltagi model. It profiles the fixed intercept, slopes and innovation variance
 * using the full marginal covariance, including the independent-unit determinant term.
 *
 * Compile-time: periodCount, predictorCount, maximumIterations, entity CSR shape and output
 * selection/cluster axis. Per-frame: contents of all input views, including parameter bounds
 * and tolerance. The search is a bounded, deterministic grid refinement over a conservative
 * nonsingular interval. It reports resolution and boundary evidence. Clustered covariance is
 * conditional GLS CR0 using the product of each whitened design and residual row.
 * The whitening applies A to time deviations and chol(I + T * ratio * A A')^-1 A to
 * entity means, using the input entity order for the lower Cholesky factor. Cluster
 * inference assumes independent cluster scores and covers the intercept and slopes.
 * Response and predictors are centered before profiling. Centered observation magnitudes
 * above 1e17 return numerical failure to bound float32 sums of products.
 */
export class GPUSpatialPanelErrorRandomEffectsMaximumLikelihood implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: Readonly<GPUSpatialPanelErrorRandomEffectsMaximumLikelihoodProps>;
  readonly entityCount: number;
  readonly maximumIterations: number;
  readonly estimatedCommandNodeCount: number;

  constructor(input: GPUSpatialPanelErrorRandomEffectsMaximumLikelihoodProps) {
    const fields = captureConstructionFields(input, [
      'id',
      'predictors',
      'response',
      'weights',
      'periodCount',
      'predictorCount',
      'parameters',
      'maximumIterations',
      'output'
    ]);
    this.id = fields.id ?? PANEL_ERROR_RANDOM_EFFECTS_ID;
    const {id} = this;
    const validationIdentity = {
      id,
      contributor: 'GPUSpatialPanelErrorRandomEffectsMaximumLikelihood'
    };
    validateRequirement(id, Boolean(fields.output), 'output must supply caller-owned result views');
    validateRequirement(id, Boolean(fields.weights), 'weights must supply the packed entity CSR');
    const output = captureConstructionFields(fields.output, [
      'coefficients',
      'summary',
      'residuals',
      'clusteredCovariance',
      'status'
    ]);
    validateRequirement(
      id,
      Boolean(output.status),
      'output.status must supply the five scalar result views'
    );
    validateStatusFields(
      id,
      output.status,
      STATUS_FIELDS,
      name => `output.status.${String(name)} is not a supported status field`
    );
    this.props = Object.freeze({
      ...fields,
      weights: snapshotRegressionWeights(fields.weights),
      output: Object.freeze({
        ...output,
        clusteredCovariance: output.clusteredCovariance
          ? captureConstructionFields(output.clusteredCovariance, ['axis', 'matrix', 'validity'])
          : undefined,
        status: captureConstructionFields(output.status, STATUS_FIELDS)
      })
    });
    const {props} = this;
    const entities = validateGPUSpatialWeights(id, props.weights);
    validateGPUSpatialWeightsStoppingStatus(id, props.weights.status);
    for (const field of ['unresolvedCount', 'invalidCount'] as const) {
      validateRequirement(
        id,
        props.weights.status?.[field] === undefined,
        `weights.status.${field} is unsupported; verify the input result before omitting this evidence`
      );
    }
    this.entityCount = entities;
    this.maximumIterations = props.maximumIterations ?? 5;
    validatePanelErrorRandomEffectsDimensions(
      id,
      entities,
      props.periodCount,
      props.predictorCount,
      this.maximumIterations
    );
    const rowCount = entities * props.periodCount;
    const coefficientCount = props.predictorCount + 1;
    const cluster = props.output.clusteredCovariance;
    validateRequirement(
      id,
      cluster === undefined || cluster.axis === 'entity' || cluster.axis === 'time',
      "output.clusteredCovariance.axis must be 'entity' or 'time'"
    );
    const floatViews = [
      ['predictors', props.predictors, rowCount * props.predictorCount],
      ['response', props.response, rowCount],
      ['parameters', props.parameters, GPU_PANEL_ERROR_RANDOM_EFFECTS_PARAMETER_LENGTH],
      ['output.coefficients', props.output.coefficients, coefficientCount],
      ['output.summary', props.output.summary, GPU_PANEL_ERROR_RANDOM_EFFECTS_SUMMARY_LENGTH],
      ...(props.output.residuals
        ? [['output.residuals', props.output.residuals, rowCount] as const]
        : []),
      ...(cluster
        ? [['output.clusteredCovariance.matrix', cluster.matrix, coefficientCount ** 2] as const]
        : [])
    ] as const;
    for (const [name, view, length] of floatViews) {
      validateSinglePackedView(view, ['float32'], validationIdentity, name);
      validateViewLength(id, name, view, length);
    }
    for (const [name, view] of [
      ...STATUS_FIELDS.map(name => [`output.status.${name}`, props.output.status[name]] as const),
      ...(cluster ? [['output.clusteredCovariance.validity', cluster.validity] as const] : [])
    ]) {
      validateSinglePackedView(view, ['uint32'], validationIdentity, name);
      validateViewLength(id, name, view, 1);
    }
    for (const view of getRegressionCompletenessViews(props.weights)) {
      validateSinglePackedView(view, ['uint32'], validationIdentity, 'weights.status');
      validateViewLength(id, 'weights.status', view, 1);
    }
    const outputViews = this.getOutputViews();
    validateRegressionOutputDispatches(id, outputViews, [
      [
        'output.coefficients',
        'output.summary',
        'output.clusteredCovariance.matrix',
        'output.clusteredCovariance.validity',
        'output.status.code'
      ],
      STATUS_FIELDS.filter(field => field !== 'code').map(field => `output.status.${field}`)
    ]);
    validateGraphOutputsDisjointFromInputs(id, outputViews, this.getInputViews());
    const completenessFoldCount = getRegressionLossFoldCount(props.weights);
    this.estimatedCommandNodeCount =
      5 +
      this.maximumIterations * 2 +
      Number(Boolean(props.output.residuals)) +
      completenessFoldCount +
      Number(completenessFoldCount > 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  private getInputViews(): Record<string, GraphDataView | undefined> {
    const {props} = this;
    return {
      predictors: props.predictors,
      response: props.response,
      parameters: props.parameters,
      offsets: props.weights.offsets,
      neighbors: props.weights.neighbors,
      weights: props.weights.weights,
      ...Object.fromEntries(
        getRegressionCompletenessViews(props.weights).map((view, index) => [
          `weights status ${index}`,
          view
        ])
      )
    };
  }

  private getOutputViews(): Record<string, GraphDataView | undefined> {
    const {output} = this.props;
    return {
      'output.coefficients': output.coefficients,
      'output.summary': output.summary,
      'output.residuals': output.residuals,
      'output.clusteredCovariance.matrix': output.clusteredCovariance?.matrix,
      'output.clusteredCovariance.validity': output.clusteredCovariance?.validity,
      ...Object.fromEntries(
        STATUS_FIELDS.map(field => [`output.status.${field}`, output.status[field]])
      )
    };
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const views = {...this.getInputViews(), ...this.getOutputViews()};
    validateGraphViewsBelongToGraph(this.id, graph, Object.values(views));
    validateGraphChunkBindingRanges(graph, this.id, views);
    return getPanelErrorRandomEffectsNodes(graph, this);
  }
}
