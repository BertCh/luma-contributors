// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  FINITE_SIZE_LYAPUNOV_MAXIMUM_EVENT_DEPTH,
  FINITE_SIZE_LYAPUNOV_MAXIMUM_EVENT_INTERVALS,
  FINITE_SIZE_LYAPUNOV_MAXIMUM_FOOTPRINT_AXIS,
  FINITE_SIZE_LYAPUNOV_MAXIMUM_INTERVAL_TRIALS,
  FINITE_SIZE_LYAPUNOV_MINIMUM_NORMAL,
  FINITE_SIZE_LYAPUNOV_RELATIVE_TIME_TOLERANCE,
  GPU_FINITE_SIZE_LYAPUNOV_STATUS
} from './finite-size-lyapunov-parameters';

function getSnapshotSampler(suffix: 'Start' | 'End', hasValidity: boolean): string {
  const velocities = `velocities${suffix}`;
  const validity = `validity${suffix}`;
  const nameSuffix = suffix === 'Start' ? '' : 'End';
  const readCorner = `readFieldVelocity${nameSuffix}`;
  return /* wgsl */ `
fn ${readCorner}(column: u32, row: u32) -> vec2f {
  let index = row * FIELD_SIZE.x + column;
  ${
    hasValidity
      ? /* wgsl */ `
  if (${validity}[${validity}Offset + index] == 0u) {
    return vec2f(getNaN());
  }`
      : ''
  }
  let base = ${velocities}Offset + 2u * index;
  return vec2f(${velocities}[base], ${velocities}[base + 1u]);
}

fn sampleField${nameSuffix}(local: vec2f, anchor: vec2f) -> vec3f {
  let grid = getSamplingGrid(local);
  let first = vec2u(grid);
  let last = min(first + vec2u(1u), FIELD_SIZE - vec2u(1u));
  let fraction = grid - vec2f(first);
  let lowerLeft = ${readCorner}(first.x, first.y);
  let lowerRight = ${readCorner}(last.x, first.y);
  let upperLeft = ${readCorner}(first.x, last.y);
  let upperRight = ${readCorner}(last.x, last.y);
  if (!isFinitePoint(lowerLeft) || !isFinitePoint(lowerRight) ||
      !isFinitePoint(upperLeft) || !isFinitePoint(upperRight)) {
    return vec3f(0.0);
  }
  // Remove the same background velocity for every particle before interpolation.
  let bottom = mix(lowerLeft - anchor, lowerRight - anchor, vec2f(fraction.x));
  let top = mix(upperLeft - anchor, upperRight - anchor, vec2f(fraction.x));
  return vec3f(mix(bottom, top, vec2f(fraction.y)), 1.0);
}
`;
}

export function getFiniteSizeLyapunovExponentWGSL(
  width: number,
  height: number,
  maximumSteps: number,
  options: {hasEndSnapshot: boolean; hasStartValidity: boolean; hasEndValidity: boolean}
): {declarations: string; body: string} {
  const {hasEndSnapshot, hasStartValidity, hasEndValidity} = options;
  const codes = GPU_FINITE_SIZE_LYAPUNOV_STATUS;
  return {
    declarations: /* wgsl */ `
${GET_NAN_WGSL}
${IS_FINITE_VALUE_WGSL}
${ADDITION_ROUNDING_ERROR_WGSL}
${getSnapshotSampler('Start', hasStartValidity)}
${hasEndSnapshot ? getSnapshotSampler('End', hasEndValidity) : ''}
const MAXIMUM_STEPS = ${maximumSteps}u;
const MAXIMUM_EVENT_INTERVALS = ${FINITE_SIZE_LYAPUNOV_MAXIMUM_EVENT_INTERVALS}u;
const MAXIMUM_EVENT_DEPTH = ${FINITE_SIZE_LYAPUNOV_MAXIMUM_EVENT_DEPTH}u;
const MAXIMUM_FOOTPRINT_AXIS = ${FINITE_SIZE_LYAPUNOV_MAXIMUM_FOOTPRINT_AXIS}u;
const MAXIMUM_INTERVAL_TRIALS = ${FINITE_SIZE_LYAPUNOV_MAXIMUM_INTERVAL_TRIALS}u;
const RELATIVE_TIME_TOLERANCE = ${FINITE_SIZE_LYAPUNOV_RELATIVE_TIME_TOLERANCE}f;
const MINIMUM_NORMAL = ${FINITE_SIZE_LYAPUNOV_MINIMUM_NORMAL}f;
const ADVANCING = 0u;
const REACHED = ${codes.reached}u;
const TIME_LIMIT_REACHED = ${codes.timeLimitReached}u;
const LEFT_DOMAIN = ${codes.leftDomain}u;
const INVALID_PARAMETERS = ${codes.invalidParameters}u;
const NUMERICAL_FAILURE = ${codes.numericalFailure}u;
const CLUSTER_SIZE = 5u;
const FIELD_SIZE = vec2u(${width}u, ${height}u);

struct SplitPosition {
  high: vec2f,
  low: vec2f,
}
struct FieldPlacement {
  cellSize: vec2f,
  farEdge: SplitPosition,
}
alias ParticleVectors = array<vec2f, CLUSTER_SIZE>;
struct Cluster {
  // The centre is measured from the packed affine origin. Neighbour offsets are from the centre.
  center: SplitPosition,
  offsets: ParticleVectors,
}
struct ClusterVelocities {
  // Row zero is the centre velocity. The other four rows hold velocities relative to it.
  values: ParticleVectors,
  usable: bool,
}
struct Trajectory {
  start: Cluster,
  initialDelta: ParticleVectors,
  finalDelta: ParticleVectors,
  usable: bool,
}
struct IntervalEvents {
  passage: bool,
  domainExit: bool,
}
struct Event {
  time: f32,
  code: u32,
}
struct IntervalResult {
  cluster: Cluster,
  event: Event,
}
struct TraceResult {
  exponent: f32,
  code: u32,
}

fn readParameter(slot: u32) -> f32 {
  return parameters[parametersOffset + slot];
}

fn isFinitePoint(point: vec2f) -> bool {
  return isFiniteValue(point.x) && isFiniteValue(point.y);
}

fn additionError(first: vec2f, second: vec2f, sum: vec2f) -> vec2f {
  return vec2f(getAdditionRoundingError(first.x, second.x, sum.x),
    getAdditionRoundingError(first.y, second.y, sum.y));
}

fn addDisplacement(position: SplitPosition, displacement: vec2f) -> SplitPosition {
  if (all(displacement == vec2f(0.0))) {
    return position;
  }
  let sum = position.high + displacement;
  // Retain sub-ULP motion across RK2 stages, dense event checks and accepted steps.
  let residual = position.low + additionError(position.high, displacement, sum);
  let high = sum + residual;
  return SplitPosition(high, additionError(sum, residual, high));
}

// A 24-bit cell significand times a 16-bit dimension fits in two exact float32 limbs.
fn getAxisLength(cellSize: f32, count: u32) -> vec2f {
  let bits = bitcast<u32>(cellSize);
  let exponent = i32(bits >> 23u) - 150i;
  let significand = (bits & 0x7fffffu) | 0x800000u;
  let lowerProduct = (significand & 0xffffu) * count;
  let upperProduct = (significand >> 16u) * count + (lowerProduct >> 16u);
  let first = f32(upperProduct) * 65536.0;
  let second = f32(lowerProduct & 0xffffu);
  let units = first + second;
  return vec2f(ldexp(units, exponent), ldexp(getAdditionRoundingError(first, second, units), exponent));
}

fn isInsideAxis(high: f32, low: f32, edgeHigh: f32, edgeLow: f32) -> bool {
  return (high > 0.0 || (high == 0.0 && low >= 0.0)) &&
    (high < edgeHigh || (high == edgeHigh && low < edgeLow));
}

// Test the packed affine in world units, then convert interior points for texel sampling.
// An interior point may round to FIELD_SIZE in grid units and still sample the last texel.
fn getFieldPoint(position: SplitPosition, placement: FieldPlacement) -> vec3f {
  let direction = sign(placement.cellSize);
  let high = position.high * direction;
  let low = position.low * direction;
  if (!isFinitePoint(high) || !isFinitePoint(low) ||
      !isInsideAxis(high.x, low.x, placement.farEdge.high.x, placement.farEdge.low.x) ||
      !isInsideAxis(high.y, low.y, placement.farEdge.high.y, placement.farEdge.low.y)) {
    return vec3f(0.0);
  }
  return vec3f(high / abs(placement.cellSize), 1.0);
}

fn readCornerUsable(column: u32, row: u32) -> bool {
  return isFinitePoint(readFieldVelocity(column, row))
    ${hasEndSnapshot ? '&& isFinitePoint(readFieldVelocityEnd(column, row))' : ''};
}

fn getSamplingGrid(local: vec2f) -> vec2f {
  return clamp(local - vec2f(0.5), vec2f(0.0), vec2f(FIELD_SIZE - vec2u(1u)));
}

fn isFootprintUsable(lower: vec2f, upper: vec2f) -> bool {
  let first = vec2u(getSamplingGrid(lower));
  let last = min(vec2u(getSamplingGrid(upper)) + vec2u(1u), FIELD_SIZE - vec2u(1u));
  if (any(last - first >= vec2u(MAXIMUM_FOOTPRINT_AXIS))) {
    return false;
  }
  for (var row = 0u; row < MAXIMUM_FOOTPRINT_AXIS && first.y + row <= last.y; row++) {
    for (var column = 0u; column < MAXIMUM_FOOTPRINT_AXIS && first.x + column <= last.x; column++) {
      if (!readCornerUsable(first.x + column, first.y + row)) {
        return false;
      }
    }
  }
  return true;
}

fn sampleClusterVelocities(cluster: Cluster, placement: FieldPlacement, time: f32, duration: f32) -> ClusterVelocities {
  var unavailable: ClusterVelocities;
  let center = getFieldPoint(cluster.center, placement);
  if (center.z == 0.0) {
    return unavailable;
  }
  let corner = vec2u(getSamplingGrid(center.xy));
  let anchorStart = readFieldVelocity(corner.x, corner.y);
  ${
    hasEndSnapshot
      ? /* wgsl */ `
  let anchorEnd = readFieldVelocityEnd(corner.x, corner.y);
  let weight = vec2f(min(time, duration) / duration);
  let anchor = mix(anchorStart, anchorEnd, weight);`
      : 'let anchor = anchorStart;'
  }
  var velocities: ParticleVectors;
  var centerRelative: vec2f;
  for (var particle = 0u; particle < CLUSTER_SIZE; particle++) {
    var point = center;
    if (particle != 0u) {
      point = getFieldPoint(addDisplacement(cluster.center, cluster.offsets[particle]), placement);
    }
    if (point.z == 0.0) {
      return unavailable;
    }
    let first = sampleField(point.xy, anchorStart);
    ${
      hasEndSnapshot
        ? /* wgsl */ `
    let second = sampleFieldEnd(point.xy, anchorEnd);
    let relative = mix(first.xy, second.xy, weight);
    let available = first.z != 0.0 && second.z != 0.0;`
        : /* wgsl */ `
    let relative = first.xy;
    let available = first.z != 0.0;`
    }
    if (!available || !isFinitePoint(relative)) {
      return unavailable;
    }
    if (particle == 0u) {
      centerRelative = relative;
      velocities[0] = anchor + relative;
    } else {
      velocities[particle] = relative - centerRelative;
    }
  }
  return ClusterVelocities(velocities, true);
}

fn prepareTrajectory(cluster: Cluster, placement: FieldPlacement, time: f32, step: f32, duration: f32) -> Trajectory {
  var unavailable: Trajectory;
  let halfStep = 0.5 * step;
  let initial = sampleClusterVelocities(cluster, placement, time, duration);
  if (!initial.usable) {
    return unavailable;
  }
  let midpointCenter = addDisplacement(cluster.center, halfStep * initial.values[0]);
  var midpointOffsets: ParticleVectors;
  for (var particle = 1u; particle < CLUSTER_SIZE; particle++) {
    midpointOffsets[particle] = cluster.offsets[particle] + halfStep * initial.values[particle];
  }
  let middle = sampleClusterVelocities(Cluster(midpointCenter, midpointOffsets), placement, time + halfStep, duration);
  if (!middle.usable) {
    return unavailable;
  }

  var initialDelta: ParticleVectors;
  var finalDelta: ParticleVectors;
  for (var particle = 0u; particle < CLUSTER_SIZE; particle++) {
    initialDelta[particle] = step * initial.values[particle];
    finalDelta[particle] = step * middle.values[particle];
    if (!isFinitePoint(initialDelta[particle]) || !isFinitePoint(finalDelta[particle])) {
      return unavailable;
    }
  }
  return Trajectory(cluster, initialDelta, finalDelta, true);
}

// Equal fractions evaluate the dense trajectory. Distinct fractions give its Bezier control point.
fn getCurveWeights(first: f32, second: f32) -> vec2f {
  return vec2f(0.5 * (first * (1.0 - second) + second * (1.0 - first)), first * second);
}

fn curveCenter(trajectory: Trajectory, weights: vec2f) -> SplitPosition {
  let center = addDisplacement(trajectory.start.center, weights.x * trajectory.initialDelta[0]);
  return addDisplacement(center, weights.y * trajectory.finalDelta[0]);
}

fn curveOffset(trajectory: Trajectory, particle: u32, weights: vec2f) -> vec2f {
  return (trajectory.start.offsets[particle] + weights.x * trajectory.initialDelta[particle]) +
    weights.y * trajectory.finalDelta[particle];
}

fn reachesSeparation(offset: vec2f, separation: f32) -> bool {
  // Scale only when both components are smaller, avoiding overflow in the squared norm.
  if (any(abs(offset) >= vec2f(separation))) {
    return true;
  }
  let scaled = offset / separation;
  return dot(scaled, scaled) >= 1.0;
}

fn inspectInterval(trajectory: Trajectory, lower: f32, upper: f32, placement: FieldPlacement, separation: f32) -> IntervalEvents {
  let firstWeights = getCurveWeights(lower, lower);
  let middleWeights = getCurveWeights(lower, upper);
  let lastWeights = getCurveWeights(upper, upper);
  let centerFirst = curveCenter(trajectory, firstWeights);
  let centerMiddle = curveCenter(trajectory, middleWeights);
  let centerLast = curveCenter(trajectory, lastWeights);
  var possible: IntervalEvents;
  for (var particle = 0u; particle < CLUSTER_SIZE; particle++) {
    var first = centerFirst;
    var middle = centerMiddle;
    var last = centerLast;
    if (particle != 0u) {
      let offsetFirst = curveOffset(trajectory, particle, firstWeights);
      let offsetMiddle = curveOffset(trajectory, particle, middleWeights);
      let offsetLast = curveOffset(trajectory, particle, lastWeights);
      // The curve remains in the convex hull of its three Bezier control points.
      possible.passage = possible.passage || reachesSeparation(offsetFirst, separation) ||
        reachesSeparation(offsetMiddle, separation) || reachesSeparation(offsetLast, separation);
      first = addDisplacement(first, offsetFirst);
      middle = addDisplacement(middle, offsetMiddle);
      last = addDisplacement(last, offsetLast);
    }
    if (!possible.domainExit) {
      let localFirst = getFieldPoint(first, placement);
      let localMiddle = getFieldPoint(middle, placement);
      let localLast = getFieldPoint(last, placement);
      possible.domainExit =
        localFirst.z == 0.0 || localMiddle.z == 0.0 || localLast.z == 0.0 ||
        !isFootprintUsable(
          min(localFirst.xy, min(localMiddle.xy, localLast.xy)),
          max(localFirst.xy, max(localMiddle.xy, localLast.xy))
        );
    }
  }
  return possible;
}

fn endpointLeavesDomain(trajectory: Trajectory, fraction: f32, placement: FieldPlacement) -> bool {
  let weights = getCurveWeights(fraction, fraction);
  let center = curveCenter(trajectory, weights);
  for (var particle = 0u; particle < CLUSTER_SIZE; particle++) {
    var position = center;
    if (particle != 0u) {
      position = addDisplacement(center, curveOffset(trajectory, particle, weights));
    }
    let local = getFieldPoint(position, placement);
    if (local.z == 0.0 || !isFootprintUsable(local.xy, local.xy)) {
      return true;
    }
  }
  return false;
}

fn endpointReaches(trajectory: Trajectory, fraction: f32, separation: f32) -> bool {
  let weights = getCurveWeights(fraction, fraction);
  for (var particle = 1u; particle < CLUSTER_SIZE; particle++) {
    if (reachesSeparation(curveOffset(trajectory, particle, weights), separation)) {
      return true;
    }
  }
  return false;
}

fn findFirstEvent(trajectory: Trajectory, placement: FieldPlacement, time: f32, step: f32, separation: f32) -> Event {
  var lower = 0.0;
  var upper = 1.0;
  var pending: array<f32, MAXIMUM_EVENT_DEPTH>;
  var pendingCount = 0u;
  for (var visit = 0u; visit < MAXIMUM_EVENT_INTERVALS; visit++) {
    let possible = inspectInterval(trajectory, lower, upper, placement, separation);
    if (!possible.passage && !possible.domainExit) {
      if (pendingCount == 0u) {
        return Event(0.0, ADVANCING);
      }
      lower = upper;
      pendingCount--;
      upper = pending[pendingCount];
      continue;
    }

    let elapsedUpper = time + upper * step;
    if (!possible.domainExit && (upper - lower) * step <= RELATIVE_TIME_TOLERANCE * elapsedUpper &&
        endpointReaches(trajectory, upper, separation)) {
      return Event(elapsedUpper, REACHED);
    }
    if (!possible.passage && endpointLeavesDomain(trajectory, upper, placement)) {
      return Event(0.0, LEFT_DOMAIN);
    }

    // Visit the left interval first. When both events are possible, keep subdividing even after
    // meeting the relative time tolerance until the earlier event is separated from the other.
    let middle = lower + 0.5 * (upper - lower);
    if (middle <= lower || middle >= upper || pendingCount >= MAXIMUM_EVENT_DEPTH) {
      break;
    }
    pending[pendingCount] = upper;
    pendingCount++;
    upper = middle;
  }
  return Event(0.0, NUMERICAL_FAILURE);
}

fn getTrialEnd(start: f32, end: f32, duration: f32) -> f32 {
  return select(end, duration, start < duration && duration < end);
}

fn integrateInterval(initial: Cluster, placement: FieldPlacement, start: f32, end: f32, duration: f32, separation: f32) -> IntervalResult {
  var cluster = initial;
  var time = start;
  var trialEnd = getTrialEnd(time, end, duration);
  for (var trial = 0u; trial < MAXIMUM_INTERVAL_TRIALS; trial++) {
    let step = trialEnd - time;
    if (step < MINIMUM_NORMAL) {
      break;
    }
    let trajectory = prepareTrajectory(cluster, placement, time, step, duration);
    if (!trajectory.usable) {
      trialEnd = time + 0.5 * step;
      continue;
    }
    let event = findFirstEvent(trajectory, placement, time, step, separation);
    if (event.code != ADVANCING) {
      return IntervalResult(cluster, event);
    }
    let displacement = trajectory.finalDelta[0];
    let nextCenter = addDisplacement(cluster.center, displacement);
    let lostX = displacement.x != 0.0 && nextCenter.high.x == cluster.center.high.x &&
      nextCenter.low.x == cluster.center.low.x;
    let lostY = displacement.y != 0.0 && nextCenter.high.y == cluster.center.high.y &&
      nextCenter.low.y == cluster.center.low.y;
    if (lostX || lostY) {
      return IntervalResult(cluster, Event(0.0, NUMERICAL_FAILURE));
    }
    var offsets: ParticleVectors;
    for (var particle = 1u; particle < CLUSTER_SIZE; particle++) {
      offsets[particle] = curveOffset(trajectory, particle, vec2f(0.0, 1.0));
    }
    cluster = Cluster(nextCenter, offsets);
    time = trialEnd;
    if (time == end) {
      return IntervalResult(cluster, Event(0.0, ADVANCING));
    }
    trialEnd = getTrialEnd(time, end, duration);
  }
  return IntervalResult(cluster, Event(0.0, NUMERICAL_FAILURE));
}

fn traceSeed(seed: vec2f) -> TraceResult {
  let extent = vec4f(readParameter(0u), readParameter(1u), readParameter(2u), readParameter(3u));
  let initialSeparation = readParameter(4u);
  let separationRatio = readParameter(5u);
  let timeBudget = readParameter(6u);
  let duration = ${hasEndSnapshot ? 'readParameter(7u)' : '0.0'};
  let targetSeparation = initialSeparation * separationRatio;
  let nominalStep = timeBudget / f32(MAXIMUM_STEPS);
  if (!isFinitePoint(extent.xy) || !isFinitePoint(extent.zw) ||
      any(abs(extent.zw) < vec2f(MINIMUM_NORMAL)) ||
      !isFiniteValue(initialSeparation) || initialSeparation < MINIMUM_NORMAL ||
      !isFiniteValue(separationRatio) || separationRatio <= 1.0 ||
      !isFiniteValue(targetSeparation) || targetSeparation <= initialSeparation ||
      !isFiniteValue(timeBudget) || timeBudget < 0.0 ||
      (timeBudget > 0.0 && nominalStep < MINIMUM_NORMAL)
      ${hasEndSnapshot ? '|| !isFiniteValue(duration) || duration < MINIMUM_NORMAL' : ''}) {
    return TraceResult(getNaN(), INVALID_PARAMETERS);
  }

  let horizontal = vec2f(initialSeparation, 0.0);
  let vertical = vec2f(0.0, initialSeparation);
  let edgeX = getAxisLength(abs(extent.z), FIELD_SIZE.x);
  let edgeY = getAxisLength(abs(extent.w), FIELD_SIZE.y);
  let placement = FieldPlacement(extent.zw,
    SplitPosition(vec2f(edgeX.x, edgeY.x), vec2f(edgeX.y, edgeY.y)));
  let seedCenter = addDisplacement(SplitPosition(seed, vec2f(0.0)), -extent.xy);
  var cluster = Cluster(seedCenter, ParticleVectors(vec2f(0.0), -horizontal, horizontal, -vertical, vertical));
  var roundedSeparationInvalid = false;
  for (var particle = 0u; particle < CLUSTER_SIZE; particle++) {
    let offset = cluster.offsets[particle];
    let local = getFieldPoint(addDisplacement(seedCenter, offset), placement);
    if (local.z == 0.0 || !isFootprintUsable(local.xy, local.xy)) {
      return TraceResult(getNaN(), LEFT_DOMAIN);
    }
    let position = seed + offset;
    roundedSeparationInvalid = roundedSeparationInvalid ||
      (particle != 0u && (all(position == seed) || reachesSeparation(position - seed, targetSeparation)));
  }
  if (roundedSeparationInvalid) {
    return TraceResult(getNaN(), NUMERICAL_FAILURE);
  }
  if (timeBudget == 0.0) {
    return TraceResult(getNaN(), TIME_LIMIT_REACHED);
  }

  for (var stepIndex = 0u; stepIndex < MAXIMUM_STEPS; stepIndex++) {
    let start = (f32(stepIndex) / f32(MAXIMUM_STEPS)) * timeBudget;
    let end = (f32(stepIndex + 1u) / f32(MAXIMUM_STEPS)) * timeBudget;
    let result = integrateInterval(cluster, placement, start, end, duration, targetSeparation);
    if (result.event.code == ADVANCING) {
      cluster = result.cluster;
      continue;
    }
    if (result.event.code == REACHED) {
      let exponent = log(separationRatio) / result.event.time;
      if (isFiniteValue(exponent) && exponent > 0.0) {
        return TraceResult(exponent, REACHED);
      }
      return TraceResult(getNaN(), NUMERICAL_FAILURE);
    }
    return TraceResult(getNaN(), result.event.code);
  }
  return TraceResult(getNaN(), TIME_LIMIT_REACHED);
}
`,
    body: /* wgsl */ `
  let seedBase = seedsOffset + 2u * index;
  let result = traceSeed(vec2<f32>(seeds[seedBase], seeds[seedBase + 1u]));
  fsle[fsleOffset + index] = result.exponent;
  status[statusOffset + index] = result.code;
`
  };
}
