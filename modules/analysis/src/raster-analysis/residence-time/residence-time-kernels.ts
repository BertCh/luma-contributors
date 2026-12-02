// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getFieldSamplingWGSL} from '../vector-field-common/vector-field-sampling';
import {RESIDENCE_TIME_EVENT_WGSL} from './residence-time-event-kernels';
import {
  GPU_RESIDENCE_TIME_MAXIMUM_ITERATIONS,
  GPU_RESIDENCE_TIME_NO_REGION,
  GPU_RESIDENCE_TIME_PARAMETER_LENGTH
} from './residence-time-parameters';

const VALIDITY_BIT = 1 << 16;
const CENSORED_BIT = 1 << 17;
const ITERATION_LIMIT_REACHED_BIT = 1 << 18;
const TRAVERSAL_LIMIT_REACHED_BIT = 1 << 19;

/**
 * Use the shared bilinear kernel's corner reads, no-data policy and interpolation with a
 * cell-local stencil origin. Building a grid-wide f32 position would round away small steps.
 */
function getCellLocalFieldSamplingWGSL(bindingName: string, width: number, height: number): string {
  return getFieldSamplingWGSL(bindingName, width, height)
    .replace(
      /fn sampleField\([\s\S]*?(?=  let v00 =)/,
      /* wgsl */ `fn sampleField(anchor: vec2<i32>, position: vec2<f32>) -> vec3<f32> {
  let lastCell = vec2<i32>(i32(FIELD_WIDTH) - 1, i32(FIELD_HEIGHT) - 1);
  let localGrid = clamp(position - 0.5, vec2<f32>(-anchor), vec2<f32>(lastCell - anchor));
  let localCorner = floor(localGrid);
  let corner = vec2<u32>(anchor + vec2<i32>(localCorner));
  let column0 = corner.x;
  let row0 = corner.y;
  let column1 = min(column0 + 1u, FIELD_WIDTH - 1u);
  let row1 = min(row0 + 1u, FIELD_HEIGHT - 1u);
  let fraction = localGrid - localCorner;
`
    )
    .replace(
      '  let bottom =',
      /* wgsl */ `  // Preserve a constant stencil exactly after checking all four corners.
  if (all(v00 == v10) && all(v00 == v01) && all(v00 == v11)) { return vec3<f32>(v00, 1.0); }
  let bottom =`
    );
}

export function getResidenceTimeWGSL(options: {
  width: number;
  height: number;
  maximumIterations: number;
  hasEndSlice: boolean;
  maskNoDataValue?: number;
  hasMaskValidity: boolean;
  hasSourceRegions: boolean;
  sourceNoDataValue?: number;
  hasSourceValidity: boolean;
}): string {
  const {
    width,
    height,
    maximumIterations,
    hasEndSlice,
    maskNoDataValue,
    hasMaskValidity,
    hasSourceRegions,
    sourceNoDataValue,
    hasSourceValidity
  } = options;
  const endSampler = hasEndSlice
    ? getCellLocalFieldSamplingWGSL('velocitiesEnd', width, height).replace(
        /\b(FIELD_WIDTH|FIELD_HEIGHT|isNanFloat|readFieldVelocity|isNanVelocity|sampleField)\b/g,
        '$1End'
      )
    : '';
  return /* wgsl */ `
${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}
${ADDITION_ROUNDING_ERROR_WGSL}
${getCellLocalFieldSamplingWGSL('velocitiesStart', width, height)}
${endSampler}
const MAXIMUM_ITERATIONS = ${maximumIterations}u;
const NO_REGION = ${GPU_RESIDENCE_TIME_NO_REGION}u;
const OUTSIDE_ROI = 0u;
const INSIDE_ROI = 1u;
const UNKNOWN_ROI = 2u;
const FIELD_SHAPE = vec2<i32>(i32(FIELD_WIDTH), i32(FIELD_HEIGHT));
const MAXIMUM_BOUNDARY_RETRIES = 24u;

struct Timing {
  timeStep: f32,
  horizon: f32,
  firstSliceOffset: f32,
  lastSliceOffset: f32,
}

struct TrajectoryResult {
  residenceTimeBits: u32,
  exposureTimeBits: u32,
  originRegionId: u32,
  statusBits: u32,
}

fn invalidTrajectory(iterationCount: u32) -> TrajectoryResult {
  let nanBits = bitcast<u32>(getNaN());
  return TrajectoryResult(nanBits, nanBits, NO_REGION, iterationCount);
}

fn readParameter(slot: u32) -> f32 {
  return parameters[parametersOffset + slot];
}

fn isFiniteVector(value: vec2<f32>) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y);
}

fn sampleVelocity(
  anchor: vec2<i32>, position: vec2<f32>, relativeTime: f32, timing: Timing, inverseAffine: mat2x2<f32>
) -> vec3<f32> {
  if (!isFiniteVector(position)) {
    return vec3<f32>(0.0);
  }
  ${
    hasEndSlice
      ? `
  var worldVelocity = vec2<f32>(0.0);
  if (relativeTime <= timing.firstSliceOffset) {
    let first = sampleField(anchor, position);
    if (first.z == 0.0) { return vec3<f32>(0.0); }
    worldVelocity = first.xy;
  } else if (relativeTime >= timing.lastSliceOffset) {
    let last = sampleFieldEnd(anchor, position);
    if (last.z == 0.0) { return vec3<f32>(0.0); }
    worldVelocity = last.xy;
  } else {
    let weight = (relativeTime - timing.firstSliceOffset) /
      (timing.lastSliceOffset - timing.firstSliceOffset);
    let first = sampleField(anchor, position);
    let last = sampleFieldEnd(anchor, position);
    if (first.z == 0.0 || last.z == 0.0) { return vec3<f32>(0.0); }
    worldVelocity = first.xy * (1.0 - weight) + last.xy * weight;
  }`
      : `
  let first = sampleField(anchor, position);
  if (first.z == 0.0) { return vec3<f32>(0.0); }
  let worldVelocity = first.xy;`
  }
  let velocity = inverseAffine * worldVelocity;
  return vec3<f32>(velocity, select(0.0, 1.0, isFiniteVector(velocity)));
}

fn invalidCurve(anchor: vec2<i32>, stagePosition: vec2<f32>) -> StepCurve {
  let outside = isFiniteVector(stagePosition) &&
    (any(stagePosition < vec2<f32>(-anchor)) || any(stagePosition >= vec2<f32>(FIELD_SHAPE - anchor)));
  let zero = vec2<f32>(0.0);
  return StepCurve(zero, zero, zero, zero, false, outside, 0.0);
}

// Cubic dense RK4 extension. Work in displacements before differencing, and keep
// common power-of-two headroom for sums of displacements near the float32 limit.
fn getDenseAxis(slopes: vec4<f32>, timeStep: f32) -> vec3<f32> {
  let needsHeadroom = abs(timeStep) > 0.0625 &&
    any(abs(slopes) >= vec4<f32>(${2 ** 124} / abs(timeStep)));
  let displacements = (timeStep * select(1.0, 0.125, needsHeadroom)) * slopes;
  let scale = select(1.0, 8.0, needsHeadroom);
  let middleChange = (displacements.y - displacements.x) + (displacements.z - displacements.x);
  let fourthChange = displacements.w - displacements.x;
  return scale * vec3<f32>(
    displacements.x,
    middleChange - 0.5 * fourthChange,
    (2.0 / 3.0) * (fourthChange - middleChange)
  );
}

fn getRungeKuttaCurve(
  anchor: vec2<i32>, position: vec2<f32>, startTime: f32, endTime: f32, timeStep: f32,
  timing: Timing, inverseAffine: mat2x2<f32>
) -> StepCurve {
  let halfStep = timeStep * 0.5;
  let middleTime = startTime + halfStep;
  let first = sampleVelocity(anchor, position, startTime, timing, inverseAffine);
  if (first.z == 0.0) { return invalidCurve(anchor, position); }
  let secondPosition = position + halfStep * first.xy;
  let second = sampleVelocity(anchor, secondPosition, middleTime, timing, inverseAffine);
  if (second.z == 0.0) { return invalidCurve(anchor, secondPosition); }
  let thirdPosition = position + halfStep * second.xy;
  let third = sampleVelocity(anchor, thirdPosition, middleTime, timing, inverseAffine);
  if (third.z == 0.0) { return invalidCurve(anchor, thirdPosition); }
  let fourthPosition = position + timeStep * third.xy;
  let fourth = sampleVelocity(anchor, fourthPosition, endTime, timing, inverseAffine);
  if (fourth.z == 0.0) { return invalidCurve(anchor, fourthPosition); }
  let column = getDenseAxis(vec4<f32>(first.x, second.x, third.x, fourth.x), timeStep);
  let row = getDenseAxis(vec4<f32>(first.y, second.y, third.y, fourth.y), timeStep);
  let linear = vec2<f32>(column.x, row.x);
  let quadratic = vec2<f32>(column.y, row.y);
  let cubic = vec2<f32>(column.z, row.z);
  return StepCurve(position, linear, quadratic, cubic,
    isFiniteVector(linear) && isFiniteVector(quadratic) && isFiniteVector(cubic), false, abs(endTime));
}

fn isFieldCell(cell: vec2<i32>) -> bool {
  return all(cell >= vec2<i32>(0)) && all(cell < FIELD_SHAPE);
}

fn getCellIndex(cell: vec2<i32>) -> u32 {
  return u32(cell.y) * FIELD_WIDTH + u32(cell.x);
}

fn readMask(cellIndex: u32) -> u32 {
  ${hasMaskValidity ? 'if (maskValidity[maskValidityOffset + cellIndex] == 0u) { return UNKNOWN_ROI; }' : ''}
  let value = mask[maskOffset + cellIndex];
  ${maskNoDataValue === undefined ? '' : `if (value == ${maskNoDataValue}u) { return UNKNOWN_ROI; }`}
  return select(OUTSIDE_ROI, INSIDE_ROI, value != 0u);
}

fn getOriginRegion(cellIndex: u32, previousRegion: u32, traceSources: bool) -> u32 {
  ${
    hasSourceRegions
      ? `
  if (!traceSources || previousRegion != NO_REGION) { return previousRegion; }
  ${hasSourceValidity ? 'if (sourceValidity[sourceValidityOffset + cellIndex] == 0u) { return NO_REGION; }' : ''}
  let value = sourceRegions[sourceRegionsOffset + cellIndex];
  ${sourceNoDataValue === undefined ? '' : `if (value == ${sourceNoDataValue}u) { return NO_REGION; }`}
  return value;`
      : 'return NO_REGION;'
  }
}

${RESIDENCE_TIME_EVENT_WGSL}

fn retryBoundaryAdvance(
  anchor: vec2<i32>, position: vec2<f32>, elapsed: f32, endTime: f32, timeDirection: f32,
  timing: Timing, inverseAffine: mat2x2<f32>, initial: StepCurve
) -> StepCurve {
  var lower = elapsed;
  var upper = endTime;
  var accepted = initial;
  for (var retry = 0u; retry < MAXIMUM_BOUNDARY_RETRIES; retry += 1u) {
    let candidateEnd = lower + (upper - lower) * 0.5;
    if (candidateEnd <= lower || candidateEnd >= upper) { break; }
    let candidate = getRungeKuttaCurve(
      anchor, position, timeDirection * elapsed, timeDirection * candidateEnd,
      timeDirection * (candidateEnd - elapsed), timing, inverseAffine
    );
    if (!candidate.valid) {
      upper = candidateEnd;
      continue;
    }
    accepted = candidate;
    let path = measurePath(anchor, candidate, NO_REGION, false);
    if (!path.valid || path.outsideField || path.limitReached) { break; }
    lower = candidateEnd;
  }
  return accepted;
}

fn encodeMeasuredTime(value: f32, scaled: bool) -> u32 {
  if (!scaled) { return bitcast<u32>(value); }
  if (value >= ${2 ** -94}) { return bitcast<u32>(value * ${2 ** -32}); }
  // Encode subnormal times directly, since a floating-point multiply may flush them to zero.
  // One subnormal unit (2^-149) is 2^-117 in the scaled time domain.
  let units = value * ${2 ** 117};
  let lower = u32(floor(units));
  let fraction = units - f32(lower);
  return lower + select(0u, 1u, fraction > 0.5 || (fraction == 0.5 && (lower & 1u) != 0u));
}

fn integrateResidenceTime(index: u32) -> TrajectoryResult {
  if (readMask(index) != INSIDE_ROI) { return invalidTrajectory(0u); }
  let timing = Timing(readParameter(0u), readParameter(1u), readParameter(2u), readParameter(3u));
  let nominalStepCount = readParameter(4u);
  let stepMagnitude = abs(timing.timeStep);
  let timeDirection = sign(timing.timeStep);
  let inverseAffine = mat2x2<f32>(
    vec2<f32>(readParameter(5u), readParameter(7u)),
    vec2<f32>(readParameter(6u), readParameter(8u))
  );
  if (!isFiniteValue(stepMagnitude) || stepMagnitude < 0x1p-126 ||
      !isFiniteValue(timing.horizon) || (timing.horizon != 0.0 && timing.horizon < 0x1p-126) ||
      !isFiniteValue(nominalStepCount) || nominalStepCount != floor(nominalStepCount) ||
      nominalStepCount < select(0.0, 1.0, timing.horizon > 0.0) ||
      nominalStepCount > ${GPU_RESIDENCE_TIME_MAXIMUM_ITERATIONS + 1}.0 ||
      !isFiniteVector(inverseAffine[0]) || !isFiniteVector(inverseAffine[1])) {
    return invalidTrajectory(0u);
  }
  ${
    hasEndSlice
      ? `
  let sliceSpan = timing.lastSliceOffset - timing.firstSliceOffset;
  if (!isFiniteValue(sliceSpan) || sliceSpan < 0x1p-126) { return invalidTrajectory(0u); }
  `
      : ''
  }
  // Keep integer cell coordinates separate, so small steps are independent of distance
  // from the grid origin, including in the bilinear velocity sampling stencils.
  var anchor = vec2<i32>(i32(index % FIELD_WIDTH), i32(index / FIELD_WIDTH));
  var position = vec2<f32>(0.5);
  let traceSources = timing.timeStep < 0.0;
  var originRegionId = getOriginRegion(index, NO_REGION, traceSources);
  let scaleMeasurements = timing.horizon < ${2 ** -96};
  let measurementScale = select(1.0, 4294967296.0, scaleMeasurements);
  var firstExitTime = -1.0;
  var exposureTime = 0.0;
  var exposureRoundingError = 0.0;
  var elapsed = 0.0;
  var measuredElapsed = 0.0;
  var outsideField = false;
  var traversalLimitReached = false;
  var iterationCount = 0u;
  var nominalStep = 0u;
  for (var iteration = 0u; iteration < MAXIMUM_ITERATIONS; iteration += 1u) {
    if (elapsed >= timing.horizon) { break; }
    var nominalEnd = timing.horizon;
    let stepNumber = f32(nominalStep + 1u);
    if (stepNumber < nominalStepCount) {
      let beforeHorizon = bitcast<f32>(bitcast<u32>(timing.horizon) - 1u);
      nominalEnd = min(stepNumber * stepMagnitude, beforeHorizon);
    }
    var nextElapsed = nominalEnd;
    ${
      hasEndSlice
        ? `
    let firstBoundary = timeDirection * timing.firstSliceOffset;
    let lastBoundary = timeDirection * timing.lastSliceOffset;
    if (firstBoundary > elapsed) { nextElapsed = min(nextElapsed, firstBoundary); }
    if (lastBoundary > elapsed) { nextElapsed = min(nextElapsed, lastBoundary); }`
        : ''
    }
    if (nextElapsed <= elapsed) { break; }
    var curve = getRungeKuttaCurve(
      anchor, position, timeDirection * elapsed, timeDirection * nextElapsed,
      timeDirection * (nextElapsed - elapsed), timing, inverseAffine
    );
    if (curve.retryAtBoundary) {
      // Bracket a usable trial that crosses the absorbing edge. If none can be
      // resolved, continue from the largest usable prefix found within the bracket.
      curve = retryBoundaryAdvance(
        anchor, position, elapsed, nextElapsed, timeDirection, timing, inverseAffine, curve
      );
      nextElapsed = curve.endTime;
    }
    if (!curve.valid) { return invalidTrajectory(iterationCount); }
    let duration = (nextElapsed - elapsed) * measurementScale;
    let scaledElapsed = elapsed * measurementScale;
    let scaledNextElapsed = nextElapsed * measurementScale;
    let measured = measurePath(anchor, curve, originRegionId, traceSources);
    if (!measured.valid) { return invalidTrajectory(iterationCount); }
    if (firstExitTime < 0.0 && measured.firstExitFraction >= 0.0) {
      firstExitTime = min(scaledElapsed + duration * measured.firstExitFraction, scaledNextElapsed);
    }
    let insideTime = duration * min(measured.insideFraction, measured.coveredFraction);
    let nextExposure = exposureTime + insideTime;
    exposureRoundingError += getAdditionRoundingError(exposureTime, insideTime, nextExposure);
    exposureTime = nextExposure;
    originRegionId = measured.originRegionId;
    outsideField = measured.outsideField;
    traversalLimitReached = measured.limitReached;
    iterationCount += 1u;
    if (outsideField || traversalLimitReached) {
      measuredElapsed = min(scaledElapsed + duration * measured.coveredFraction, scaledNextElapsed);
      break;
    }
    let landing = getCurvePosition(curve, 1.0);
    let cellShift = floor(landing);
    anchor += vec2<i32>(cellShift);
    position = landing - cellShift;
    elapsed = nextElapsed;
    measuredElapsed = scaledNextElapsed;
    if (elapsed == nominalEnd) { nominalStep += 1u; }
  }
  let exitUnknown = firstExitTime < 0.0;
  let censored = exitUnknown && !traversalLimitReached;
  let iterationLimitReached = !outsideField && !traversalLimitReached && elapsed < timing.horizon;
  return TrajectoryResult(
    encodeMeasuredTime(select(firstExitTime, measuredElapsed, exitUnknown), scaleMeasurements),
    encodeMeasuredTime(
      select(min(exposureTime + exposureRoundingError, measuredElapsed), measuredElapsed, exitUnknown),
      scaleMeasurements
    ),
    originRegionId,
    iterationCount | ${VALIDITY_BIT}u | select(0u, ${CENSORED_BIT}u, censored) |
      select(0u, ${ITERATION_LIMIT_REACHED_BIT}u, iterationLimitReached) |
      select(0u, ${TRAVERSAL_LIMIT_REACHED_BIT}u, traversalLimitReached)
  );
}
`;
}

export const RESIDENCE_TIME_INTEGRATE_BODY = /* wgsl */ `
  let result = integrateResidenceTime(index);
  let base = trajectoryOffset + 4u * index;
  trajectory[base] = result.residenceTimeBits;
  trajectory[base + 1u] = result.exposureTimeBits;
  trajectory[base + 2u] = result.originRegionId;
  trajectory[base + 3u] = result.statusBits;
`;

// Assemble separate timing and affine records into one binding for the integration kernel.
export const RESIDENCE_TIME_PACK_FRAME_BODY = /* wgsl */ `
  parameters[parametersOffset + index] = timing[timingOffset + index];
  if (index < 4u) {
    parameters[parametersOffset + ${GPU_RESIDENCE_TIME_PARAMETER_LENGTH}u + index] =
      inverseAffine[inverseAffineOffset + index];
  }
`;

export const RESIDENCE_TIME_PUBLISH_BODY = /* wgsl */ `
  let base = trajectoryOffset + 4u * index;
  let statusBits = trajectory[base + 3u];
  residenceTime[residenceTimeOffset + index] = bitcast<f32>(trajectory[base]);
  exposureTime[exposureTimeOffset + index] = bitcast<f32>(trajectory[base + 1u]);
  validity[validityOffset + index] = u32((statusBits & ${VALIDITY_BIT}u) != 0u);
  censored[censoredOffset + index] = u32((statusBits & ${CENSORED_BIT}u) != 0u);
  iterationCount[iterationCountOffset + index] = statusBits & 65535u;
  iterationLimitReached[iterationLimitReachedOffset + index] =
    u32((statusBits & ${ITERATION_LIMIT_REACHED_BIT}u) != 0u);
  traversalLimitReached[traversalLimitReachedOffset + index] =
    u32((statusBits & ${TRAVERSAL_LIMIT_REACHED_BIT}u) != 0u);
`;

export const RESIDENCE_TIME_PUBLISH_ORIGIN_BODY = /* wgsl */ `
  originRegionId[originRegionIdOffset + index] = trajectory[trajectoryOffset + 4u * index + 2u];
`;

export const RESIDENCE_TIME_PREPARE_VELOCITY_BODY = /* wgsl */ `
  let sourceBase = sourceVelocityOffset + 2u * index;
  let preparedBase = preparedVelocityOffset + 2u * index;
  let valid = sourceValidity[sourceValidityOffset + index] != 0u;
  preparedVelocity[preparedBase] = select(getNaN(), sourceVelocity[sourceBase], valid);
  preparedVelocity[preparedBase + 1u] = select(getNaN(), sourceVelocity[sourceBase + 1u], valid);
`;
