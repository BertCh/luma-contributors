// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import type {GPURasterContextOptions} from '../../../analysis-core/contracts/raster-grid';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../../analysis-core/contracts/spatial-context';
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort,
  GPUIterationStatusPort,
  GPUUncertaintyStatusPort
} from '../../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {validateRasterStorageBindings} from '../../raster-grid/raster-storage-preflight';
import {createSplineTrajectoryNodes} from './spline-trajectory-nodes';
import {
  getSplineTrajectoryGrid,
  GPU_SPLINE_TRAJECTORY_MAXIMUM_CONTROL_COUNT,
  GPU_SPLINE_TRAJECTORY_MAXIMUM_ITERATIONS,
  GPU_SPLINE_TRAJECTORY_MAXIMUM_SAMPLES_PER_SPAN,
  GPU_SPLINE_TRAJECTORY_PARAMETER_LENGTH
} from './spline-trajectory-parameters';

const DEFAULT_ID = 'spline-trajectory-fit';
const STATUS_FIELDS = [
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'unresolvedCount',
  'complete',
  'approximation'
] as const;

// One packed reduction of up to 464 flags needs at most two 256-way levels and one finalize node.
const REDUCTION_COMMAND_ALLOWANCE = 3;

export type GPUSplineTrajectoryFitStatus = Required<
  GPUIterationStatusPort &
    Pick<GPUUncertaintyStatusPort, 'unresolvedCount'> &
    GPUCompletenessStatusPort &
    GPUApproximationStatusPort
>;

export type GPUSplineTrajectoryFitOutput = {
  /** Fitted control polygon, with the same number of rows as initialControlPoints. */
  controlPoints: GraphDataView<'float32x2'>;
  /** Local planar positions at uniformly spaced normalized parameters, including both ends. */
  positions: GraphDataView<'float32x2'>;
  /** First derivatives with respect to the normalized parameter in [0, 1]. */
  derivatives: GraphDataView<'float32x2'>;
  /** Second derivatives with respect to the normalized parameter in [0, 1]. */
  secondDerivatives: GraphDataView<'float32x2'>;
  /** Per-sample max(0, minimumClearance - interpolated clearance); NaN on no-data. */
  constraintResiduals: GraphDataView<'float32'>;
  /** 1 when clearance was evaluated at that sample; 0 for no-data or unusable fit inputs. */
  validity: GraphDataView<'uint32'>;
  /**
   * One uint32 row per word. Iteration status concerns projected control movement. unresolvedCount
   * counts adjacent sample intervals with a failed clearance bound or missing support. complete
   * means all intervals passed the configured raster-interpolant check. approximation is always 1.
   */
  status: GPUSplineTrajectoryFitStatus;
};

export type GPUSplineTrajectoryFitProps = GPURasterContextOptions & {
  id?: string;
  spatialContext?: GPUSpatialContext;
  /** Row-major, identity-calibrated planar clearance. Mark no-data in validity or with NaN. */
  clearance: GPURasterBufferBand<'float32'>;
  /** Optional producer certificate. Any value other than 1 makes the current fit unusable. */
  clearanceStatus?: Required<Pick<GPUCompletenessStatusPort, 'complete'>>;
  /** First and last rows are fixed endpoints. All points use the parameter packer's localOrigin. */
  initialControlPoints: GraphDataView<'float32x2'>;
  parameters: GraphDataView<'float32'>;
  /**
   * Equal subintervals per knot span, from 1 to 16. Defaults to 8.
   * A four-control fit with a positive update budget needs at least 2.
   */
  samplesPerSpan?: number;
  /** Number of projected-gradient updates, from 0 to 128. Defaults to 64. */
  maximumIterations?: number;
  output: GPUSplineTrajectoryFitOutput;
};

/** @internal */
export type SplineTrajectoryPlan = {
  id: string;
  width: number;
  height: number;
  samplesPerSpan: number;
  sampleCount: number;
  maximumIterations: number;
  initialControlPoints: GraphDataView<'float32x2'>;
  clearanceValues: GraphDataView<'float32'>;
  clearanceValidity?: GraphDataView<'uint32'>;
  clearanceComplete?: GraphDataView<'uint32'>;
  parameters: GraphDataView<'float32'>;
  output: GPUSplineTrajectoryFitOutput;
};

/**
 * Refines one open-uniform cubic B-spline against a static-per-submission clearance raster.
 * It uses projected gradient descent on the mean squared clearance deficit and squared
 * acceleration. Interior controls are confined to the cell-center box; the endpoints are fixed.
 * Clearance is assessed with bilinear interpolation. Consecutive samples delimit a cubic
 * subsegment. A Bézier hull bounds that subsegment before testing intersected raster cells.
 * An interval stays unresolved if it exceeds the local check's 4-by-4 cell stencil or the
 * interpolant cannot be shown to meet minimumClearance. The check is relative to the supplied
 * raster and subject to float32 rounding.
 *
 * Compile-time: ID, spatial context, cell size mode, grid dimensions and pixel interpretation,
 * control count, samplesPerSpan, maximumIterations and view layouts.
 * Per-frame: all view contents, including affine placement and objective settings in parameters.
 * Use (control count - 3) * samplesPerSpan + 1 rows for every sampled output. All output buffers
 * are caller-owned, mutually disjoint and separate from input buffers.
 */
export class GPUSplineTrajectoryFit implements GPUCommandNodeProducer {
  readonly id: string;
  readonly sampleCount: number;
  readonly estimatedCommandNodeCount: number;
  private readonly plan: SplineTrajectoryPlan;
  private readonly views: readonly (GraphDataView | undefined)[];

  constructor(props: GPUSplineTrajectoryFitProps) {
    validateRequirement(
      DEFAULT_ID,
      props !== null && typeof props === 'object' && !Array.isArray(props),
      'props must be a record of spline trajectory fit inputs and outputs'
    );
    const captured = captureConstructionFields(props, [
      'id',
      'spatialContext',
      'grid',
      'cellSizeMode',
      'localOrigin',
      'clearance',
      'clearanceStatus',
      'initialControlPoints',
      'parameters',
      'samplesPerSpan',
      'maximumIterations',
      'output'
    ]);
    const id = captured.id ?? DEFAULT_ID;
    this.id = id;
    resolveGPUSpatialContext(`${id} spatialContext`, captured.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native'],
      units: ['native', 'meters'],
      measure: 'distance'
    });
    validateRequirement(
      id,
      captured.grid !== null && typeof captured.grid === 'object' && !Array.isArray(captured.grid),
      'grid must be a raster metadata record with width, height, affine and pixelInterpretation'
    );
    const grid = captureConstructionFields(captured.grid, [
      'width',
      'height',
      'affine',
      'pixelInterpretation'
    ]);
    getSplineTrajectoryGrid(id, grid, {
      cellSizeMode: captured.cellSizeMode,
      localOrigin: captured.localOrigin
    });
    const {width, height} = grid;
    const {initialControlPoints, parameters} = captured;
    validateSinglePackedView(initialControlPoints, ['float32x2'], `${id} initialControlPoints`, id);
    validateCapacity(
      id,
      'initialControlPoints.length',
      initialControlPoints.length,
      4,
      GPU_SPLINE_TRAJECTORY_MAXIMUM_CONTROL_COUNT
    );
    validateSinglePackedView(parameters, ['float32'], `${id} parameters`, id);
    validateCapacity(
      id,
      'parameters.length',
      parameters.length,
      GPU_SPLINE_TRAJECTORY_PARAMETER_LENGTH
    );
    const samplesPerSpan = captured.samplesPerSpan ?? 8;
    const maximumIterations = captured.maximumIterations ?? 64;
    validateCapacity(
      id,
      'samplesPerSpan',
      samplesPerSpan,
      1,
      GPU_SPLINE_TRAJECTORY_MAXIMUM_SAMPLES_PER_SPAN
    );
    validateCapacity(
      id,
      'maximumIterations',
      maximumIterations,
      0,
      GPU_SPLINE_TRAJECTORY_MAXIMUM_ITERATIONS
    );
    validateRequirement(
      id,
      initialControlPoints.length > 4 || samplesPerSpan >= 2 || maximumIterations === 0,
      'samplesPerSpan must be at least 2 for four initialControlPoints and positive maximumIterations'
    );
    const sampleCount = (initialControlPoints.length - 3) * samplesPerSpan + 1;
    this.sampleCount = sampleCount;
    this.estimatedCommandNodeCount = 5 + 3 * maximumIterations + REDUCTION_COMMAND_ALLOWANCE;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);

    validateRequirement(
      id,
      captured.clearance !== null &&
        typeof captured.clearance === 'object' &&
        !Array.isArray(captured.clearance),
      'clearance must be a float32 buffer band'
    );
    const clearance = captureConstructionFields(captured.clearance, [
      'format',
      'storage',
      'validity',
      'scale',
      'offset',
      'noDataValue'
    ]);
    validateRequirement(
      id,
      clearance.format === 'float32' && clearance.storage?.kind === 'buffer',
      'clearance must be a float32 buffer band'
    );
    validateRequirement(
      id,
      (clearance.scale ?? 1) === 1 && (clearance.offset ?? 0) === 0,
      'clearance scale and offset must be 1 and 0'
    );
    validateRequirement(
      id,
      clearance.noDataValue === undefined,
      'clearance.noDataValue must be omitted; use clearance.validity or nonfinite values for no-data'
    );
    const clearanceValues = clearance.storage.values;
    const clearanceValidity = clearance.validity;
    validateSinglePackedView(clearanceValues, ['float32'], `${id} clearance.storage.values`, id);
    validateViewLength(id, 'clearance.storage.values', clearanceValues, width * height);
    if (clearanceValidity !== undefined) {
      validateSinglePackedView(clearanceValidity, ['uint32'], `${id} clearance.validity`, id);
      validateViewLength(id, 'clearance.validity', clearanceValidity, width * height);
    }
    let clearanceComplete: GraphDataView<'uint32'> | undefined;
    if (captured.clearanceStatus !== undefined) {
      validateRequirement(
        id,
        captured.clearanceStatus !== null && typeof captured.clearanceStatus === 'object',
        'clearanceStatus must contain only complete'
      );
      validateStatusFields(
        id,
        captured.clearanceStatus,
        ['complete'],
        () => 'clearanceStatus must contain only complete'
      );
      clearanceComplete = captured.clearanceStatus.complete;
      validateSinglePackedView(clearanceComplete, ['uint32'], `${id} clearanceStatus.complete`, id);
      validateViewLength(id, 'clearanceStatus.complete', clearanceComplete, 1);
    }

    validateRequirement(
      id,
      captured.output !== null &&
        typeof captured.output === 'object' &&
        !Array.isArray(captured.output),
      'output must be a record of caller-owned control, sample and status views'
    );
    const requestedOutput = captureConstructionFields(captured.output, [
      'controlPoints',
      'positions',
      'derivatives',
      'secondDerivatives',
      'constraintResiduals',
      'validity',
      'status'
    ]);
    validateRequirement(
      id,
      requestedOutput.status !== null && typeof requestedOutput.status === 'object',
      'output.status must contain iterationCount, converged, iterationLimitReached, unresolvedCount, complete and approximation'
    );
    validateStatusFields(
      id,
      requestedOutput.status,
      STATUS_FIELDS,
      () =>
        'output.status supports only iterationCount, converged, iterationLimitReached, unresolvedCount, complete and approximation'
    );
    const status = captureConstructionFields(requestedOutput.status, STATUS_FIELDS);
    const output = Object.freeze({...requestedOutput, status});
    const outputViews = {
      controlPoints: output.controlPoints,
      positions: output.positions,
      derivatives: output.derivatives,
      secondDerivatives: output.secondDerivatives,
      constraintResiduals: output.constraintResiduals,
      validity: output.validity,
      ...status
    };
    for (const [name, view, format, length] of [
      ['output.controlPoints', output.controlPoints, 'float32x2', initialControlPoints.length],
      ['output.positions', output.positions, 'float32x2', sampleCount],
      ['output.derivatives', output.derivatives, 'float32x2', sampleCount],
      ['output.secondDerivatives', output.secondDerivatives, 'float32x2', sampleCount],
      ['output.constraintResiduals', output.constraintResiduals, 'float32', sampleCount],
      ['output.validity', output.validity, 'uint32', sampleCount],
      ...STATUS_FIELDS.map(name => [`output.status.${name}`, status[name], 'uint32', 1] as const)
    ] as const) {
      validateSinglePackedView(view, [format], `${id} ${name}`, id);
      validateViewLength(id, name, view, length);
    }
    const inputs = {
      initialControlPoints,
      parameters,
      clearanceValues,
      clearanceValidity,
      clearanceComplete
    };
    validateGraphOutputsDisjointFromInputs(id, outputViews, inputs);
    validateDisjointWritableViews(id, outputViews);
    this.views = [...Object.values(inputs), ...Object.values(outputViews)];
    this.plan = {
      id,
      width,
      height,
      samplesPerSpan,
      sampleCount,
      maximumIterations,
      ...inputs,
      output
    };
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, views, plan} = this;
    validateGraphViewsBelongToGraph(id, graph, views);
    validateRasterStorageBindings(graph, id, views, {
      'control points': plan.initialControlPoints.length * 8,
      'sample terms': plan.maximumIterations > 0 ? plan.sampleCount * 48 : 0,
      'sample results': plan.sampleCount * 32,
      'interval flags': (plan.sampleCount - 1) * 4,
      'interval reduction': REDUCTION_COMMAND_ALLOWANCE * 4,
      'iteration state': 16,
      'iteration dispatch': plan.maximumIterations > 0 ? 24 : 0
    });
    return createSplineTrajectoryNodes(graph, plan);
  }
}
