// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUApproximationStatusPort,
  GPUIterationStatusPort,
  GPUInvalidStatusPort,
  GPUUncertaintyStatusPort
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  ACCESSIBILITY_INVERSE_ID,
  DEFAULT_ACCESSIBILITY_INVERSE_ITERATIONS,
  GPU_ACCESSIBILITY_INVERSE_PARAMETER_LENGTH,
  MAXIMUM_ACCESSIBILITY_INVERSE_FACILITIES,
  MAXIMUM_ACCESSIBILITY_INVERSE_ITERATIONS,
  MAXIMUM_ACCESSIBILITY_INVERSE_OBSERVATIONS
} from './accessibility-inverse-parameters';
import {getAccessibilityInverseNodes} from './accessibility-inverse-nodes';

const STATUS_FIELDS = [
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'invalidCount',
  'unresolvedCount',
  'approximation'
] as const;

export type GPUAccessibilityInverseStatus = Required<
  GPUIterationStatusPort &
    GPUInvalidStatusPort &
    Pick<GPUUncertaintyStatusPort, 'unresolvedCount'> &
    GPUApproximationStatusPort
>;

export type GPUAccessibilityInverseOutput = {
  /** One fitted position per initial facility, in the same order. */
  facilities: GraphDataView<'float32x2'>;
  /** Gradient of half mean squared error at the final internal iterate, in facility order. */
  gradients: GraphDataView<'float32x2'>;
  /** Root mean squared error at the final internal iterate, one float32 row. */
  residual: GraphDataView<'float32'>;
  /** Half mean squared errors at iterates 0 through maximumIterations; unwritten slots are NaN. */
  lossHistory: GraphDataView<'float32'>;
  /** One uint32 row, nonzero when the final evaluated iterate has finite loss and gradient. */
  validity: GraphDataView<'uint32'>;
  /**
   * invalidCount counts unmasked observation rows outside the numeric envelope.
   * unresolvedCount is the coordinate count minus the numerical rank of the final prediction
   * Jacobian. Rank counts Gram eigenvalues greater than 1e-5 times the largest eigenvalue.
   * If its eigensolver does not converge, all coordinate dimensions are unresolved.
   * approximation is one for a usable result from the smooth distance model.
   */
  status: GPUAccessibilityInverseStatus;
};

export type GPUAccessibilityInverseProps = {
  id?: string;
  /** Planar observation locations, one pair per observed distance. */
  positions: GraphDataView<'float32x2'>;
  /** Observed distance-like accessibility values, in the coordinate unit. */
  observedAccessibility: GraphDataView<'float32'>;
  /** Nonzero keeps an observation row. */
  mask?: GraphDataView<'uint32'>;
  /** Initial planar coordinates, in the order retained by the result. */
  initialFacilities: GraphDataView<'float32x2'>;
  /** Omitted means native planar Euclidean coordinates. */
  spatialContext?: GPUSpatialContext;
  /** Written with getGPUAccessibilityInverseParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Number of allowed Adam updates. Defaults to 128. Zero evaluates the initial model. */
  maximumIterations?: number;
  output: GPUAccessibilityInverseOutput;
};

function getOutputViews(output: GPUAccessibilityInverseOutput): Record<string, GraphDataView> {
  return {
    'output.facilities': output.facilities,
    'output.gradients': output.gradients,
    'output.residual': output.residual,
    'output.lossHistory': output.lossHistory,
    'output.validity': output.validity,
    ...Object.fromEntries(STATUS_FIELDS.map(name => [`output.status.${name}`, output.status[name]]))
  };
}

/**
 * Fits a fixed number of continuous facility locations to a planar accessibility surface sampled
 * at points. The normalized log-sum-exp soft minimum acts on Euclidean distances smoothed at
 * coincidence. A manual adjoint and bias-corrected Adam minimize half mean squared error.
 *
 * Compile-time: observation and facility counts, presence of mask, view layouts, spatialContext
 * and maximumIterations. Per-frame: contents of all input views, including parameters and initial
 * coordinates. Each submission starts a fresh fit and stops at the RMSE threshold or update budget.
 * The per-observation exhaustive scan is capped at 16 facilities.
 *
 * Each facility is optimized as a local offset from its fixed initial coordinates. Absolute
 * float32 rounding applies when publishing coordinates. Loss and gradient use the local iterate.
 * Coordinates and observations have magnitude at most 1e12 (observations must also be nonnegative).
 * Masked and unusable observations are skipped. No usable rows, invalid parameter words,
 * unusable model coordinates or a nonzero residual with half mean squared error below the normal
 * float32 range make validity zero and the final float outputs NaN. Earlier finite loss history
 * remains readable. On a valid budget exit the last iterate is published.
 * The objective is nonconvex and invariant to permutation of facilities. A small residual or zero
 * unresolvedCount does not certify a unique location set.
 */
export class GPUAccessibilityInverse implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: Readonly<GPUAccessibilityInverseProps>;
  readonly spatialContext: GPUSpatialContext;
  readonly maximumIterations: number;
  readonly estimatedCommandNodeCount: number;

  constructor(inputProps: GPUAccessibilityInverseProps) {
    const snapshot = captureConstructionFields(inputProps, [
      'id',
      'positions',
      'observedAccessibility',
      'mask',
      'initialFacilities',
      'spatialContext',
      'parameters',
      'maximumIterations',
      'output'
    ]);
    const id = snapshot.id ?? ACCESSIBILITY_INVERSE_ID;
    const identity = {id, contributor: 'GPUAccessibilityInverse'};
    const output = captureConstructionFields(snapshot.output, [
      'facilities',
      'gradients',
      'residual',
      'lossHistory',
      'validity',
      'status'
    ]);
    const status = captureWritableStatusFields(id, output.status, STATUS_FIELDS);
    const spatialContext = resolveGPUSpatialContext(id, snapshot.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native'],
      measure: 'distance'
    });
    const props = Object.freeze({
      ...snapshot,
      spatialContext,
      output: Object.freeze({...output, status})
    });
    this.id = id;
    this.props = props;
    this.spatialContext = spatialContext;
    this.maximumIterations = props.maximumIterations ?? DEFAULT_ACCESSIBILITY_INVERSE_ITERATIONS;
    validateCapacity(
      id,
      'maximumIterations',
      this.maximumIterations,
      0,
      MAXIMUM_ACCESSIBILITY_INVERSE_ITERATIONS
    );

    const {positions, observedAccessibility, mask, initialFacilities, parameters} = props;
    for (const [name, view] of Object.entries({
      positions,
      initialFacilities,
      'output.facilities': output.facilities,
      'output.gradients': output.gradients
    })) {
      validateSinglePackedView(view, ['float32x2'], identity, name);
    }
    for (const [name, view] of Object.entries({
      observedAccessibility,
      parameters,
      'output.residual': output.residual,
      'output.lossHistory': output.lossHistory
    })) {
      validateSinglePackedView(view, ['float32'], identity, name);
    }
    validateCapacity(
      id,
      'positions.length',
      positions.length,
      1,
      MAXIMUM_ACCESSIBILITY_INVERSE_OBSERVATIONS
    );
    validateCapacity(
      id,
      'initialFacilities.length',
      initialFacilities.length,
      1,
      MAXIMUM_ACCESSIBILITY_INVERSE_FACILITIES
    );
    if (mask !== undefined) {
      validateSinglePackedView(mask, ['uint32'], identity, 'mask');
      validateViewLength(id, 'mask', mask, positions.length);
    }
    validateViewLength(id, 'observedAccessibility', observedAccessibility, positions.length);
    validateViewLength(id, 'parameters', parameters, GPU_ACCESSIBILITY_INVERSE_PARAMETER_LENGTH);
    validateViewLength(id, 'output.facilities', output.facilities, initialFacilities.length);
    validateViewLength(id, 'output.gradients', output.gradients, initialFacilities.length);
    validateViewLength(id, 'output.residual', output.residual, 1);
    validateViewLength(id, 'output.lossHistory', output.lossHistory, this.maximumIterations + 1);
    validateSinglePackedView(output.validity, ['uint32'], identity, 'output.validity');
    validateViewLength(id, 'output.validity', output.validity, 1);
    for (const name of STATUS_FIELDS) {
      const path = `output.status.${name}`;
      validateSinglePackedView(status[name], ['uint32'], identity, path);
      validateViewLength(id, path, status[name], 1);
    }
    const outputViews = getOutputViews(props.output);
    validateDisjointWritableViews(id, outputViews);
    validateGraphOutputsDisjointFromInputs(id, outputViews, {
      positions,
      observedAccessibility,
      mask,
      initialFacilities,
      parameters
    });
    // Six initialization, four evaluation per iterate, two Adam per update, and five publication.
    this.estimatedCommandNodeCount =
      6 + 4 * (this.maximumIterations + 1) + 2 * this.maximumIterations + 5;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {positions, observedAccessibility, mask, initialFacilities, parameters, output} =
      this.props;
    validateGraphChunkBindingRanges(graph, this.id, {
      positions,
      observedAccessibility,
      mask,
      initialFacilities,
      parameters,
      ...getOutputViews(output)
    });
    return getAccessibilityInverseNodes(graph, this);
  }
}
