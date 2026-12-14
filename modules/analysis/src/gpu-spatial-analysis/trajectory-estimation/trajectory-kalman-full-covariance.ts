// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUCommandGraphNode as GPUCommandNode} from '@luma.gl/graph/api';
import {KALMAN_LOCAL_ORIGIN_WGSL, type KalmanLocalMetadata} from './kalman-local-publication';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getWGSLFloatLiteral} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {TIME_WORDS_WGSL} from '../../dataframe-analysis/time-window-filter/time-words';
import {getEffectiveMaximumGapWGSL} from '../trajectory-analysis/trajectory-common';
import type {GPUTrajectoryKalmanProps} from './gpu-trajectory-kalman';

/** Filter/smoother time helpers: the `times` binding type, WGSL and the `delta` scaling. @internal */
export function getKalmanTimeSource(props: GPUTrajectoryKalmanProps): {
  bindingType: 'f32' | 'u32';
  source: string;
  deltaExpression: string;
} {
  const timeUnitsPerSecond = props.timeUnitsPerSecond ?? 1;
  const deltaExpression =
    timeUnitsPerSecond === 1 ? 'elapsed' : `elapsed / ${getWGSLFloatLiteral(timeUnitsPerSecond)}`;
  if (props.timestamps.format !== 'uint32x2') {
    return {
      bindingType: 'f32',
      source: `fn isRowTimeFinite(row: u32) -> bool { return finite(times[timesOffset + row]); }
fn rowElapsed(row: u32, previous: u32) -> f32 { return times[timesOffset + row] - times[timesOffset + previous]; }`,
      deltaExpression
    };
  }
  return {
    bindingType: 'u32',
    source: `${TIME_WORDS_WGSL}
fn getTimeWords(row: u32) -> vec2<u32> { return vec2<u32>(times[timesOffset + 2u * row], times[timesOffset + 2u * row + 1u]); }
fn isRowTimeFinite(row: u32) -> bool { _ = row; return true; }
fn rowElapsed(row: u32, previous: u32) -> f32 { return timeWordsDifferenceToF32(getTimeWords(row), getTimeWords(previous)); }`,
    deltaExpression
  };
}

/** Full correlated-axis covariance, with Joseph updates and pivoted backward covariance solves. */
export function createFullCovarianceKalmanNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUTrajectoryKalmanProps,
  metadata: KalmanLocalMetadata<Parameters>
): GPUCommandNode<Parameters>[] {
  const {origins} = metadata;
  const declarations = `${GET_NAN_WGSL}
${KALMAN_LOCAL_ORIGIN_WGSL}
const IDENTITY = mat4x4<f32>(vec4<f32>(1.0,0.0,0.0,0.0),vec4<f32>(0.0,1.0,0.0,0.0),vec4<f32>(0.0,0.0,1.0,0.0),vec4<f32>(0.0,0.0,0.0,1.0));
const OBSERVATION = mat4x2<f32>(vec2<f32>(1.0,0.0),vec2<f32>(0.0,1.0),vec2<f32>(0.0),vec2<f32>(0.0));
fn finite(value: f32) -> bool { return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u; }
fn transition(delta: f32) -> mat4x4<f32> { var result = IDENTITY; result[2][0] = delta; result[3][1] = delta; return result; }
fn covariance2(offset: u32) -> mat2x2<f32> { return mat2x2<f32>(parameters[parametersOffset + offset],parameters[parametersOffset + offset + 1u],parameters[parametersOffset + offset + 1u],parameters[parametersOffset + offset + 2u]); }
fn processCovariance(delta: f32) -> mat4x4<f32> {
  let noise = covariance2(0u); let first = delta * delta * delta / 3.0; let second = delta * delta / 2.0;
  return mat4x4<f32>(vec4<f32>(noise[0] * first, noise[0] * second),vec4<f32>(noise[1] * first, noise[1] * second),vec4<f32>(noise[0] * second, noise[0] * delta),vec4<f32>(noise[1] * second, noise[1] * delta));
}
fn symmetric(value: mat4x4<f32>) -> mat4x4<f32> { return (value + transpose(value)) * 0.5; }
fn covarianceScale(value: mat2x2<f32>) -> f32 { return max(max(abs(value[0][0]), abs(value[0][1])), max(abs(value[1][0]), abs(value[1][1]))); }
fn normalizedCovariance(value: mat2x2<f32>, scale: f32) -> mat2x2<f32> { return mat2x2<f32>(value[0] / scale, value[1] / scale); }
fn validCovariance(value: mat2x2<f32>, positive: bool) -> bool {
  if (!finite(value[0][0]) || !finite(value[0][1]) || !finite(value[1][1]) || value[0][0] < 0.0 || value[1][1] < 0.0) { return false; }
  let scale = covarianceScale(value); if (scale == 0.0) { return !positive; }
  let normalized = normalizedCovariance(value, scale);
  let determinant = normalized[0][0] * normalized[1][1] - normalized[0][1] * normalized[1][0];
  return select(determinant >= 0.0, determinant > 0.0, positive);
}
fn inverse2(value: mat2x2<f32>) -> mat2x2<f32> {
  let scale = covarianceScale(value); let normalized = normalizedCovariance(value, scale);
  let determinant = normalized[0][0] * normalized[1][1] - normalized[0][1] * normalized[1][0];
  return mat2x2<f32>(normalized[1][1],-normalized[0][1],-normalized[1][0],normalized[0][0]) * (1.0 / determinant) * (1.0 / scale);
}
struct InverseResult { value: mat4x4<f32>, valid: bool }
fn inverse4(value: mat4x4<f32>) -> InverseResult {
  var left = transpose(value); var right = IDENTITY;
  for (var column = 0u; column < 4u; column++) {
    var pivot = column;
    for (var row = column + 1u; row < 4u; row++) { if (abs(left[row][column]) > abs(left[pivot][column])) { pivot = row; } }
    let divisor = left[pivot][column]; if (!finite(divisor) || divisor == 0.0) { return InverseResult(IDENTITY, false); }
    let temporaryLeft = left[column]; left[column] = left[pivot]; left[pivot] = temporaryLeft;
    let temporaryRight = right[column]; right[column] = right[pivot]; right[pivot] = temporaryRight;
    left[column] *= 1.0 / divisor; right[column] *= 1.0 / divisor;
    for (var row = 0u; row < 4u; row++) { if (row != column) { let factor = left[row][column]; left[row] -= left[column] * factor; right[row] -= right[column] * factor; } }
  }
  return InverseResult(transpose(right), true);
}`;
  const accessors = (name: string, matrix: boolean, writable: boolean) => {
    const type = matrix ? 'mat4x4<f32>' : 'vec4<f32>';
    const width = matrix ? 16 : 4;
    const capitalized = name[0].toUpperCase() + name.slice(1);
    return `fn load${capitalized}(row: u32) -> ${type} { let base = ${name}Offset + row * ${width}u; return ${type}(${Array.from({length: width}, (_, component) => `${name}[base + ${component}u]`).join(',')}); }
${writable ? `fn store${capitalized}(row: u32, value: ${type}) { let base = ${name}Offset + row * ${width}u; ${Array.from({length: width}, (_, component) => `${name}[base + ${component}u] = value[${matrix ? `${Math.floor(component / 4)}][${component % 4}` : component}];`).join(' ')} }` : ''}`;
  };
  const time = getKalmanTimeSource(props);
  const wordSuffix = time.bindingType === 'u32' ? '-words' : '';
  const nodes: GPUCommandNode<Parameters>[] = [
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-filter`,
      operation: 'GPUTrajectoryKalman',
      variant: `full-covariance-filter${wordSuffix}`,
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
      declarations:
        declarations +
        time.source +
        accessors('state', false, true) +
        accessors('covariance', true, true),
      body: `let start = min(offsets[offsetsOffset + index], ${props.positions.length}u); let end = min(offsets[offsetsOffset + index + 1u], ${props.positions.length}u);
let noise = covariance2(0u); let measurement = covariance2(3u); let initialVelocity = covariance2(6u); let maximumGap = ${getEffectiveMaximumGapWGSL('parameters[parametersOffset + 9u]')};
let validParameters = validCovariance(noise, false) && validCovariance(measurement, true) && validCovariance(initialVelocity, false) && maximumGap > 0.0;
var initialized = false; var estimate = vec4<f32>(0.0); var origin = vec2<f32>(0.0); var uncertainty = IDENTITY; var previousRow = start;
for (var row = start; row < end; row++) {
  origins[originsOffset + 4u * row] = 0.0; origins[originsOffset + 4u * row + 1u] = 0.0;
  let missing = getNaN(); storeState(row, vec4<f32>(missing)); storeCovariance(row, mat4x4<f32>(vec4<f32>(missing),vec4<f32>(missing),vec4<f32>(missing),vec4<f32>(missing)));
  let elapsed = rowElapsed(row, previousRow); let delta = ${time.deltaExpression}; let position = vec2<f32>(positions[positionsOffset + 2u * row], positions[positionsOffset + 2u * row + 1u]); let measured = finite(position.x) && finite(position.y);
  if (!validParameters || !isRowTimeFinite(row) || (initialized && elapsed < 0.0)) { status[statusOffset + row] = 4u; initialized = false; continue; }
  if (initialized && elapsed > maximumGap) { initialized = false; }
  var flags = 0u;
  if (!initialized) {
    if (!measured) { status[statusOffset + row] = 6u; continue; }
    origin = position; estimate = vec4<f32>(0.0);
    uncertainty = mat4x4<f32>(vec4<f32>(measurement[0],0.0,0.0),vec4<f32>(measurement[1],0.0,0.0),vec4<f32>(0.0,0.0,initialVelocity[0]),vec4<f32>(0.0,0.0,initialVelocity[1]));
    initialized = true; flags = 1u;
  } else {
    let prediction = transition(delta);
    let predictedPosition = kalmanPositionAdvance(KalmanPosition(origin, estimate.xy), estimate.zw, delta);
    origin = predictedPosition.high; estimate = vec4<f32>(predictedPosition.low, estimate.zw);
    uncertainty = prediction * uncertainty * transpose(prediction) + processCovariance(delta);
    if (measured) {
      let innovation = OBSERVATION * uncertainty * transpose(OBSERVATION) + measurement;
      if (!validCovariance(innovation, true)) { status[statusOffset + row] = 4u; initialized = false; continue; }
      let gain = uncertainty * transpose(OBSERVATION) * inverse2(innovation);
      let residual = kalmanPositionSubtract(KalmanPosition(position, vec2<f32>(0.0)), KalmanPosition(origin, estimate.xy));
      let updatedPosition = kalmanPositionAdd(KalmanPosition(origin, estimate.xy), kalmanPositionMultiply(mat2x2<f32>(gain[0].xy, gain[1].xy), residual));
      estimate = vec4<f32>(updatedPosition.low, estimate.zw + kalmanPositionValue(kalmanPositionMultiply(mat2x2<f32>(gain[0].zw, gain[1].zw), residual)));
      origin = updatedPosition.high;
      let correction = IDENTITY - gain * OBSERVATION;
      uncertainty = symmetric(correction * uncertainty * transpose(correction) + gain * measurement * transpose(gain));
    } else { flags = 2u; }
  }
  var valid = finite(estimate.x + origin.x) && finite(estimate.y + origin.y);
  for (var component = 0u; component < 4u; component++) { valid = valid && finite(estimate[component]); for (var column = 0u; column < 4u; column++) { valid = valid && finite(uncertainty[column][component]); } }
  if (!valid) { status[statusOffset + row] = 4u; initialized = false; continue; }
  previousRow = row; storeState(row, estimate); storeCovariance(row, uncertainty); status[statusOffset + row] = flags;
  origins[originsOffset + 4u * row] = origin.x; origins[originsOffset + 4u * row + 1u] = origin.y;
}`
    })
  ];
  if (props.output.smoothedState && props.output.smoothedCovariance)
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-smooth`,
        operation: 'GPUTrajectoryKalman',
        variant: `full-covariance-smooth${wordSuffix}`,
        invocationCount: props.trackOffsets.length - 1,
        workgroupSize: 32,
        bindings: [
          {name: 'times', view: props.timestamps, type: time.bindingType, access: 'read'},
          {name: 'offsets', view: props.trackOffsets, type: 'u32', access: 'read'},
          {name: 'parameters', view: metadata.parameters, type: 'f32', access: 'read_write'},
          {name: 'state', view: props.output.filteredState, type: 'f32', access: 'read'},
          {name: 'covariance', view: props.output.filteredCovariance, type: 'f32', access: 'read'},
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
        declarations:
          declarations +
          time.source +
          accessors('state', false, false) +
          metadata.originSource +
          accessors('covariance', true, false) +
          accessors('smoothedState', false, true) +
          accessors('smoothedCovariance', true, true),
        body: `let start = min(offsets[offsetsOffset + index], ${props.positions.length}u); let end = min(offsets[offsetsOffset + index + 1u], ${props.positions.length}u);
var row = end;
loop {
  if (row <= start) { break; } row--;
  let estimate = loadState(row); let uncertainty = loadCovariance(row); storeSmoothedState(row, estimate); storeSmoothedCovariance(row, uncertainty);
  storeSmoothedOrigin(row, rowOrigin(row));
  if (row + 1u >= end || (status[statusOffset + row] & 4u) != 0u || (status[statusOffset + row + 1u] & 5u) != 0u) { continue; }
  let elapsed = rowElapsed(row + 1u, row); let delta = ${time.deltaExpression}; let prediction = transition(delta); let predicted = prediction * uncertainty * transpose(prediction) + processCovariance(delta); let inverse = inverse4(predicted);
  if (!inverse.valid) { status[statusOffset + row] |= 8u; continue; }
  let gain = uncertainty * transpose(prediction) * inverse.value;
  let nextEstimate = loadSmoothedState(row + 1u);
  let residualPosition = kalmanPositionSubtract(KalmanPosition(rowSmoothedOrigin(row + 1u), nextEstimate.xy), kalmanPositionAdvance(KalmanPosition(rowOrigin(row), estimate.xy), estimate.zw, delta));
  let residualVelocity = nextEstimate.zw - estimate.zw;
  let positionCorrection = kalmanPositionAdd(kalmanPositionMultiply(mat2x2<f32>(gain[0].xy, gain[1].xy), residualPosition), kalmanPositionMultiply(mat2x2<f32>(gain[2].xy, gain[3].xy), KalmanPosition(residualVelocity, vec2<f32>(0.0))));
  let correctedPosition = kalmanPositionAdd(KalmanPosition(rowOrigin(row), estimate.xy), positionCorrection);
  let velocityCorrection = kalmanPositionAdd(kalmanPositionMultiply(mat2x2<f32>(gain[0].zw, gain[1].zw), residualPosition), kalmanPositionMultiply(mat2x2<f32>(gain[2].zw, gain[3].zw), KalmanPosition(residualVelocity, vec2<f32>(0.0))));
  let correctedState = vec4<f32>(correctedPosition.low, estimate.zw + kalmanPositionValue(velocityCorrection));
  let correctedCovariance = symmetric(uncertainty + gain * (loadSmoothedCovariance(row + 1u) - predicted) * transpose(gain));
  let absolutePosition = kalmanPositionValue(correctedPosition);
  var valid = finite(absolutePosition.x) && finite(absolutePosition.y);
  for (var component = 0u; component < 4u; component++) { valid = valid && finite(correctedState[component]); for (var column = 0u; column < 4u; column++) { valid = valid && finite(correctedCovariance[column][component]); } }
  if (!valid) { status[statusOffset + row] |= 8u; continue; }
  storeSmoothedState(row, correctedState); storeSmoothedCovariance(row, correctedCovariance);
  storeSmoothedOrigin(row, correctedPosition.high);
}`
      })
    );
  return nodes;
}
