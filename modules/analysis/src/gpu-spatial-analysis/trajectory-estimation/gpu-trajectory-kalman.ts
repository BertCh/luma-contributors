// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateTrajectoryBindings,
  validateTrajectoryWritableDispatches,
  validateTrajectoryOutputRanges
} from '../trajectory-analysis/trajectory-binding-validation';
import {
  createFullCovarianceKalmanNodes,
  getKalmanTimeSource
} from './trajectory-kalman-full-covariance';
import {
  createKalmanAbsolutePublicationNode,
  createKalmanLocalMetadata,
  KALMAN_LOCAL_ORIGIN_WGSL
} from './kalman-local-publication';
import {
  GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  getEffectiveMaximumGapWGSL,
  resolveGPUTrajectoryTemporalContext,
  snapshotTrajectoryTemporalContext,
  validateTrajectoryTimeColumns,
  type GPUTrajectoryTimeFields
} from '../trajectory-analysis/trajectory-common';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  validateSinglePackedView,
  validateGraphViewsBelongToGraph,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';

/**
 * Bits of the per-observation `output.status` word of {@link GPUTrajectoryKalman}, 0 for an
 * observation updated with a measurement inside a running segment.
 */
export const GPU_TRAJECTORY_KALMAN_STATUS = {
  /**
   * The row started a new independently estimated segment: the first measured row of a track, or
   * the first measured row after a gap longer than `maximumGap` or an invalid row.
   */
  reset: 1,
  /**
   * The row has no measurement (NaN or infinite coordinate): the state is the prediction alone and
   * its covariance grew. Together with `invalid` (6) it marks an unmeasured row that cannot start a
   * segment: the state and covariance are NaN.
   */
  predictionOnly: 2,
  /**
   * The row was skipped: invalid parameters, a nonfinite or decreasing time, a singular innovation
   * or a nonfinite estimate. Its filtered state and covariance are NaN and the next measured row
   * resets the segment.
   */
  invalid: 4,
  /**
   * The backward smoother met a singular predicted covariance or nonfinite correction at this
   * row. Both smoothed outputs fall back to the filtered row; the next backward step consumes
   * that fallback. Only set when smoothed outputs are requested.
   */
  smoothingSingular: 8
} as const;

/** Spatial contexts of the filter: planar positions, whose frame must preserve distance. */
const SPATIAL_CONTEXT_SUPPORT = Object.freeze({
  ...GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  measure: 'distance'
} as const);

type GPUTrajectoryKalmanOptions = {
  id?: string;
  /**
   * Coordinate space of `positions`. Only planar coordinates with the native metric are
   * supported (the motion model is Euclidean, so spectral densities, variances and the output
   * covariance are in squared position units); longitude-latitude, grid and topology contexts, and
   * `local-lambert-equal-area` frames, are rejected at construction. Project longitude/latitude
   * first, for example with `prepareGPUTrajectoryObservations`. Defaults to native planar.
   */
  spatialContext?: GPUSpatialContext;
  /** Projected planar observations. NaN/infinite coordinates mean missing measurement. */
  positions: GraphDataView<'float32x2'>;
  /**
   * Timestamp units per second, which the motion model divides every step by so spectral densities
   * and velocity variances stay per second (1000 for epoch milliseconds, the `unitsPerSecond` of
   * `prepareGPUTrajectoryObservations`). With a `temporalContext` it is taken from `context.unit`
   * and, if also given, must agree. Otherwise only valid with word times. Compile-time, default 1.
   */
  timeUnitsPerSecond?: number;
  /** Full covariance uses [qxx,qxy,qyy,rxx,rxy,ryy,vxx,vxy,vyy,maximumGap]. */
  covarianceMode?: 'isotropic' | 'full';
  /**
   * Isotropic: acceleration spectral density, measurement variance, initial velocity variance,
   * maximum gap. `maximumGap` is in the timestamps' unit and 0 means no limit.
   */
  parameters: GraphDataView<'float32'>;
  output: {
    /** [x,y,vx,vy], always the forward filtered estimate. */
    filteredState: GraphDataView<'float32x4'>;
    /** Isotropic: one [positionVariance,covariance,covariance,velocityVariance] row per observation. Full: four column-major rows per observation. */
    filteredCovariance: GraphDataView<'float32x4'>;
    /** Per-observation {@link GPU_TRAJECTORY_KALMAN_STATUS} bits: 1 reset, 2 prediction only, 4 invalid, 8 RTS fallback after a singular prediction or nonfinite backward correction. */
    status: GraphDataView<'uint32'>;
    smoothedState?: GraphDataView<'float32x4'>;
    smoothedCovariance?: GraphDataView<'float32x4'>;
  };
};

/**
 * Uses the trajectory port's `timestamps` and `trackOffsets`. `float32`: relative seconds, finite and
 * nondecreasing inside each track. `uint32x2`: Int64 `(low, high)` timestamp words; every step is
 * differenced exactly before the f32 conversion, so there is no epoch to choose and no resolution
 * loss far from it.
 */
export type GPUTrajectoryKalmanProps = GPUTrajectoryKalmanOptions & GPUTrajectoryTimeFields;

/** Ticks per second of each temporal context unit. */
const TIME_UNITS_PER_SECOND = {second: 1, millisecond: 1e3, microsecond: 1e6, nanosecond: 1e9};

/**
 * Constant-velocity Kalman filter and optional Rauch–Tung–Striebel smoother, parallel across tracks.
 * Position high parts and small residuals are retained through prediction, measurement updates and
 * backward smoothing; absolute float32 positions are published afterward. Velocity, covariance,
 * segment resets and finite-state/fallback rules retain their existing meanings.
 */
export class GPUTrajectoryKalman implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: GPUTrajectoryKalmanProps;
  /** Resolved coordinate context: always planar. */
  readonly spatialContext: GPUSpatialContext;
  constructor(source: GPUTrajectoryKalmanProps) {
    const input = captureConstructionFields(source, [
      'id',
      'spatialContext',
      'temporalContext',
      'positions',
      'timestamps',
      'trackOffsets',
      'timeUnitsPerSecond',
      'covarianceMode',
      'parameters',
      'output'
    ]);
    this.id = input.id ?? 'trajectory-kalman';
    validateRequirement(
      this.id,
      input.covarianceMode === undefined ||
        input.covarianceMode === 'isotropic' ||
        input.covarianceMode === 'full',
      `covarianceMode must be isotropic or full; received ${input.covarianceMode}`
    );
    this.spatialContext = resolveGPUSpatialContext(
      this.id,
      input.spatialContext,
      SPATIAL_CONTEXT_SUPPORT
    );
    validateTrajectoryTimeColumns(this.id, input);
    const context = resolveGPUTrajectoryTemporalContext(
      this.id,
      input.timestamps,
      snapshotTrajectoryTemporalContext(input.temporalContext)
    );
    const contextUnits = context && TIME_UNITS_PER_SECOND[context.unit];
    validateRequirement(
      this.id,
      input.timeUnitsPerSecond === undefined ||
        (contextUnits ?? input.timeUnitsPerSecond) === input.timeUnitsPerSecond,
      'timeUnitsPerSecond must equal the ticks per second of the temporalContext unit'
    );
    validateRequirement(
      this.id,
      context !== undefined ||
        input.timeUnitsPerSecond === undefined ||
        input.timestamps.format === 'uint32x2',
      'timeUnitsPerSecond needs a temporalContext or uint32x2 timestamps'
    );
    this.props = {
      ...input,
      output: captureConstructionFields(input.output, [
        'filteredState',
        'filteredCovariance',
        'status',
        'smoothedState',
        'smoothedCovariance'
      ]),
      temporalContext: context,
      timeUnitsPerSecond: contextUnits ?? input.timeUnitsPerSecond
    };
    const {props} = this;
    validateSinglePackedView(props.positions, ['float32x2'], this.id);
    validateSinglePackedView(props.timestamps, ['float32', 'uint32x2'], this.id);
    validateRequirement(
      this.id,
      props.timeUnitsPerSecond === undefined ||
        (Number.isFinite(Math.fround(props.timeUnitsPerSecond)) &&
          Math.fround(props.timeUnitsPerSecond) > 0),
      'timeUnitsPerSecond must be a positive finite number'
    );
    validateSinglePackedView(props.trackOffsets, ['uint32'], this.id);
    validateSinglePackedView(props.parameters, ['float32'], this.id);
    validateViewLength(this.id, 'timestamps', props.timestamps, props.positions.length);
    validateRequirement(
      this.id,
      props.trackOffsets.length >= 1,
      'trackOffsets must have at least 1 row'
    );
    validateViewLength(
      this.id,
      'parameters',
      props.parameters,
      props.covarianceMode === 'full' ? 10 : 4
    );
    for (const view of [
      props.output.filteredState,
      props.output.filteredCovariance,
      props.output.smoothedState,
      props.output.smoothedCovariance
    ]) {
      if (view) {
        validateSinglePackedView(view, ['float32x4'], this.id);
        validateViewLength(
          this.id,
          'output state or covariance',
          view,
          props.positions.length *
            (props.covarianceMode === 'full' &&
            (view === props.output.filteredCovariance || view === props.output.smoothedCovariance)
              ? 4
              : 1)
        );
      }
    }
    validateSinglePackedView(props.output.status, ['uint32'], this.id);
    validateViewLength(this.id, 'output.status', props.output.status, props.positions.length);
    validateRequirement(
      this.id,
      Boolean(props.output.smoothedState) === Boolean(props.output.smoothedCovariance),
      'output.smoothedState and output.smoothedCovariance must be given together'
    );
    validateTrajectoryOutputRanges(this.id, this.props.output);
    validateTrajectoryWritableDispatches(this.id, [
      {
        filteredState: props.output.filteredState,
        filteredCovariance: props.output.filteredCovariance,
        status: props.output.status
      },
      {
        smoothedState: props.output.smoothedState,
        smoothedCovariance: props.output.smoothedCovariance,
        status: props.output.status
      }
    ]);
    if (props.output.smoothedState) {
      validateGraphOutputsDisjointFromInputs(
        this.id,
        [props.output.status, props.output.smoothedState, props.output.smoothedCovariance],
        [props.output.filteredState, props.output.filteredCovariance]
      );
    }
    validateGraphOutputsDisjointFromInputs(this.id, Object.values(props.output), [
      props.positions,
      props.timestamps,
      props.trackOffsets,
      props.parameters
    ]);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateTrajectoryBindings(graph, this.id, this.props);
    const {props, id} = this;
    if (props.positions.length === 0) return [];
    validateGraphViewsBelongToGraph(id, graph, [
      props.positions,
      props.timestamps,
      props.trackOffsets,
      props.parameters,
      ...Object.values(props.output)
    ]);
    const metadata = createKalmanLocalMetadata(graph, id, props);
    const {origins} = metadata;
    if (props.covarianceMode === 'full')
      return [
        metadata.initialize,
        ...createFullCovarianceKalmanNodes(graph, id, props, metadata),
        createKalmanAbsolutePublicationNode(graph, id, props, origins)
      ];
    const time = getKalmanTimeSource(props);
    const wordSuffix = time.bindingType === 'u32' ? '-words' : '';
    const declarations = `${GET_NAN_WGSL}
const OBSERVATION_COUNT: u32 = ${props.positions.length}u;
fn finite(value: f32) -> bool { return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u; }
fn transition(delta: f32) -> mat2x2<f32> { return mat2x2<f32>(1.0, 0.0, delta, 1.0); }
fn processCovariance(delta: f32, noise: f32) -> mat2x2<f32> {
  return mat2x2<f32>(delta * delta * delta / 3.0, delta * delta / 2.0, delta * delta / 2.0, delta) * noise;
}
fn unpackCovariance(packed: vec4<f32>) -> mat2x2<f32> { return mat2x2<f32>(packed.xy, packed.zw); }
fn packCovariance(matrix: mat2x2<f32>) -> vec4<f32> { return vec4<f32>(matrix[0][0], (matrix[0][1] + matrix[1][0]) * 0.5, (matrix[0][1] + matrix[1][0]) * 0.5, matrix[1][1]); }
${time.source}
${KALMAN_LOCAL_ORIGIN_WGSL}`;
    const nodes: GPUCommandNode<Parameters>[] = [
      metadata.initialize,
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-filter`,
        operation: 'GPUTrajectoryKalman',
        variant: `filter${wordSuffix}`,
        invocationCount: props.trackOffsets.length - 1,
        workgroupSize: 32,
        bindings: [
          {name: 'positions', view: props.positions, type: 'f32', access: 'read'},
          {name: 'origins', view: origins, type: 'f32', access: 'read_write'},
          {name: 'times', view: props.timestamps, type: time.bindingType, access: 'read'},
          {name: 'offsets', view: props.trackOffsets, type: 'u32', access: 'read'},
          {name: 'parameters', view: props.parameters, type: 'f32', access: 'read'},
          {name: 'state', view: props.output.filteredState, type: 'f32', access: 'read_write'},
          {
            name: 'covariance',
            view: props.output.filteredCovariance,
            type: 'f32',
            access: 'read_write'
          },
          {name: 'status', view: props.output.status, type: 'u32', access: 'read_write'}
        ],
        declarations: declarations + getStateAccessors(false),
        body: `let start = min(offsets[offsetsOffset + index], OBSERVATION_COUNT);
let end = min(offsets[offsetsOffset + index + 1u], OBSERVATION_COUNT);
let noise = parameters[parametersOffset];
let measurementVariance = parameters[parametersOffset + 1u];
let velocityVariance = parameters[parametersOffset + 2u];
let maximumGap = ${getEffectiveMaximumGapWGSL('parameters[parametersOffset + 3u]')};
let parametersValid = finite(noise) && noise >= 0.0 && finite(measurementVariance) && measurementVariance > 0.0 && finite(velocityVariance) && velocityVariance >= 0.0 && maximumGap > 0.0;
let invalidValue = getNaN();
var initialized = false;
var estimate = vec4<f32>(0.0);
var origin = vec2<f32>(0.0);
var uncertainty = mat2x2<f32>();
var previousObservation = start;
for (var observation = start; observation < end; observation++) {
  origins[originsOffset + 4u * observation] = 0.0;
  origins[originsOffset + 4u * observation + 1u] = 0.0;
  let position = vec2<f32>(positions[positionsOffset + 2u * observation], positions[positionsOffset + 2u * observation + 1u]);
  let measured = finite(position.x) && finite(position.y);
  let elapsed = rowElapsed(observation, previousObservation);
  let delta = ${time.deltaExpression};
  var flags = 0u;
  storeState(observation, vec4<f32>(invalidValue));
  storeCovariance(observation, vec4<f32>(invalidValue));
  if (!parametersValid || !isRowTimeFinite(observation) || (initialized && elapsed < 0.0)) {
    status[statusOffset + observation] = 4u;
    initialized = false;
    continue;
  }
  if (initialized && elapsed > maximumGap) { initialized = false; }
  if (!initialized) {
    if (!measured) { status[statusOffset + observation] = 6u; continue; }
    origin = position;
    estimate = vec4<f32>(0.0);
    uncertainty = mat2x2<f32>(measurementVariance, 0.0, 0.0, velocityVariance);
    initialized = true;
    flags = 1u;
  } else {
    let prediction = transition(delta);
    let predictedPosition = kalmanPositionAdvance(KalmanPosition(origin, estimate.xy), estimate.zw, delta);
    origin = predictedPosition.high;
    estimate = vec4<f32>(predictedPosition.low, estimate.zw);
    uncertainty = prediction * uncertainty * transpose(prediction) + processCovariance(delta, noise);
    if (measured) {
      let innovationVariance = uncertainty[0][0] + measurementVariance;
      if (!finite(innovationVariance) || !(innovationVariance > 0.0)) { status[statusOffset + observation] = 4u; initialized = false; continue; }
      let gain = vec2<f32>(uncertainty[0][0], uncertainty[0][1]) / innovationVariance;
      let residual = kalmanPositionSubtract(KalmanPosition(position, vec2<f32>(0.0)), KalmanPosition(origin, estimate.xy));
      let updatedPosition = kalmanPositionAdd(KalmanPosition(origin, estimate.xy), kalmanPositionScale(residual, vec2<f32>(gain.x)));
      estimate = vec4<f32>(updatedPosition.low, estimate.zw + kalmanPositionValue(kalmanPositionScale(residual, vec2<f32>(gain.y))));
      origin = updatedPosition.high;
      // Joseph form preserves positive semidefiniteness under f32 rounding.
      let correction = mat2x2<f32>(1.0 - gain.x, -gain.y, 0.0, 1.0);
      uncertainty = correction * uncertainty * transpose(correction) + mat2x2<f32>(gain * gain.x, gain * gain.y) * measurementVariance;
    } else { flags = 2u; }
  }
  previousObservation = observation;
  let packed = packCovariance(uncertainty);
  let absolutePosition = estimate.xy + origin;
  if (!finite(absolutePosition.x) || !finite(absolutePosition.y) || !finite(estimate.x) || !finite(estimate.y) || !finite(estimate.z) || !finite(estimate.w) || !finite(packed.x) || !finite(packed.y) || !finite(packed.w)) {
    status[statusOffset + observation] = 4u; initialized = false; continue;
  }
  storeState(observation, estimate);
  origins[originsOffset + 4u * observation] = origin.x;
  origins[originsOffset + 4u * observation + 1u] = origin.y;
  storeCovariance(observation, packed);
  status[statusOffset + observation] = flags;
}`
      })
    ];
    if (props.output.smoothedState && props.output.smoothedCovariance) {
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-smooth`,
          operation: 'GPUTrajectoryKalman',
          variant: `smooth${wordSuffix}`,
          invocationCount: props.trackOffsets.length - 1,
          workgroupSize: 32,
          bindings: [
            {name: 'times', view: props.timestamps, type: time.bindingType, access: 'read'},
            {name: 'offsets', view: props.trackOffsets, type: 'u32', access: 'read'},
            {name: 'parameters', view: metadata.parameters, type: 'f32', access: 'read_write'},
            {name: 'state', view: props.output.filteredState, type: 'f32', access: 'read'},
            {
              name: 'covariance',
              view: props.output.filteredCovariance,
              type: 'f32',
              access: 'read'
            },
            {name: 'status', view: props.output.status, type: 'u32', access: 'read_write'},
            {
              name: 'smoothedState',
              view: props.output.smoothedState,
              type: 'f32',
              access: 'read_write'
            },
            {
              name: 'smoothedCovariance',
              view: props.output.smoothedCovariance,
              type: 'f32',
              access: 'read_write'
            }
          ],
          declarations: declarations + metadata.originSource + getStateAccessors(true),
          body: `let start = min(offsets[offsetsOffset + index], OBSERVATION_COUNT);
let end = min(offsets[offsetsOffset + index + 1u], OBSERVATION_COUNT);
let noise = parameters[parametersOffset];
var observation = end;
loop {
  if (observation <= start) { break; }
  observation--;
  let estimate = loadState(observation);
  let uncertainty = unpackCovariance(loadCovariance(observation));
  storeSmoothedState(observation, estimate);
  storeSmoothedOrigin(observation, rowOrigin(observation));
  storeSmoothedCovariance(observation, packCovariance(uncertainty));
  if (observation + 1u >= end || (status[statusOffset + observation] & 4u) != 0u || (status[statusOffset + observation + 1u] & 5u) != 0u) { continue; }
  let elapsed = rowElapsed(observation + 1u, observation);
  let delta = ${time.deltaExpression};
  let prediction = transition(delta);
  let predictedCovariance = prediction * uncertainty * transpose(prediction) + processCovariance(delta, noise);
  let determinant = predictedCovariance[0][0] * predictedCovariance[1][1] - predictedCovariance[0][1] * predictedCovariance[1][0];
  // Singular deterministic velocity covariance has no inverse; its forward estimate remains valid.
  if (!(determinant > 0.0) || !finite(determinant)) { status[statusOffset + observation] |= 8u; continue; }
  let inverse = mat2x2<f32>(predictedCovariance[1][1], -predictedCovariance[0][1], -predictedCovariance[1][0], predictedCovariance[0][0]) * (1.0 / determinant);
  let gain = uncertainty * transpose(prediction) * inverse;
  let nextEstimate = loadSmoothedState(observation + 1u);
  let residualPosition = kalmanPositionSubtract(KalmanPosition(rowSmoothedOrigin(observation + 1u), nextEstimate.xy), kalmanPositionAdvance(KalmanPosition(rowOrigin(observation), estimate.xy), estimate.zw, delta));
  let residualVelocity = nextEstimate.zw - estimate.zw;
  let positionCorrection = kalmanPositionAdd(kalmanPositionScale(residualPosition, vec2<f32>(gain[0][0])), kalmanPositionProduct(residualVelocity, vec2<f32>(gain[1][0])));
  let correctedPosition = kalmanPositionAdd(KalmanPosition(rowOrigin(observation), estimate.xy), positionCorrection);
  let velocityCorrection = kalmanPositionAdd(kalmanPositionScale(residualPosition, vec2<f32>(gain[0][1])), kalmanPositionProduct(residualVelocity, vec2<f32>(gain[1][1])));
  let correctedState = vec4<f32>(correctedPosition.low, estimate.zw + kalmanPositionValue(velocityCorrection));
  let nextCovariance = unpackCovariance(loadSmoothedCovariance(observation + 1u));
  let correctedCovariance = packCovariance(uncertainty + gain * (nextCovariance - predictedCovariance) * transpose(gain));
  let absolutePosition = kalmanPositionValue(correctedPosition);
  if (!finite(absolutePosition.x) || !finite(absolutePosition.y) || !finite(correctedState.x) || !finite(correctedState.y) || !finite(correctedState.z) || !finite(correctedState.w) ||
      !finite(correctedCovariance.x) || !finite(correctedCovariance.y) || !finite(correctedCovariance.z) || !finite(correctedCovariance.w)) {
    status[statusOffset + observation] |= 8u;
    continue;
  }
  storeSmoothedState(observation, correctedState);
  storeSmoothedOrigin(observation, correctedPosition.high);
  storeSmoothedCovariance(observation, correctedCovariance);
}`
        })
      );
    }
    nodes.push(createKalmanAbsolutePublicationNode(graph, id, props, origins));
    return nodes;
  }
}

function getStateAccessors(smoothing: boolean): string {
  return ['state', 'covariance', ...(smoothing ? ['smoothedState', 'smoothedCovariance'] : [])]
    .map(name => {
      const capitalized = name[0].toUpperCase() + name.slice(1);
      const load = `fn load${capitalized}(row: u32) -> vec4<f32> { let offset = ${name}Offset + 4u * row; return vec4<f32>(${name}[offset], ${name}[offset + 1u], ${name}[offset + 2u], ${name}[offset + 3u]); }`;
      if (smoothing && (name === 'state' || name === 'covariance')) return load;
      return `${load}\nfn store${capitalized}(row: u32, value: vec4<f32>) { let offset = ${name}Offset + 4u * row; ${name}[offset] = value.x; ${name}[offset + 1u] = value.y; ${name}[offset + 2u] = value.z; ${name}[offset + 3u] = value.w; }`;
    })
    .join('\n');
}
