// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {TRAJECTORY_INTERVAL_ARITHMETIC_WGSL} from './trajectory-interval-arithmetic';

/** Shared closed-disc recovery for continuous encounters and recursion. @internal */
export const TRAJECTORY_CIRCLE_INTERVAL_WGSL = /* wgsl */ `
${TRAJECTORY_INTERVAL_ARITHMETIC_WGSL}
struct TrajectoryCircleInterval {
  hit: u32,
  startOutside: u32,
  endOutside: u32,
  closestAtEnd: u32,
  enter: PlanarDistanceValue,
  exit: PlanarDistanceValue,
  closest: PlanarDistanceValue,
  duration: PlanarDistanceValue,
  minimum: PlanarDistanceValue,
}
// Fourth powers enter the recursion quadratic. Keep them away from the f32 exponent limits.
const CIRCLE_LARGE_EXTENT: f32 = 1073741824.0; // 2^30
const CIRCLE_SMALL_EXTENT: f32 = 9.313225746154785e-10; // 2^-30
// A ratio of 2^12 makes the squared radius no larger than a float32 ULP at the squared extent.
const CIRCLE_CANCELLATION_RATIO: f32 = 4096.0;
fn getTrajectoryIntervalExtent(value: vec2<f32>) -> f32 {
  return max(abs(value.x), abs(value.y));
}
fn isTrajectoryIntervalFinite(value: f32) -> bool {
  return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}
fn isTrajectoryRadiusAmbiguous(radiusResidual: f32, radiusSquared: f32) -> bool {
  // Subtracting the rounded squared radius from the rounded norm can erase a nonzero residual.
  return abs(radiusResidual) <= 4.76837158203125e-7 * radiusSquared;
}
fn isTrajectoryDiscriminantAmbiguous(discriminant: f32, squaredLinear: f32, scaledOffset: f32) -> bool {
  // Use the size of the cancelling terms rather than the size of their rounded difference.
  // This includes a rounded zero, where a miss or a narrow chord could look like tangency.
  let magnitude = max(abs(squaredLinear), abs(scaledOffset));
  return !isTrajectoryIntervalFinite(discriminant) ||
    abs(discriminant) <= 4.76837158203125e-7 * magnitude;
}
fn needsTrajectoryCircleRecovery(extent: f32, motion: f32, radius: f32) -> bool {
  // A long chord loses the transverse term in the quadratic discriminant. Very large/small
  // exponents can lose even its individual squares. Tiny motion can disappear in endpoint sums.
  return extent > CIRCLE_LARGE_EXTENT ||
    (extent > 0.0 && extent < CIRCLE_SMALL_EXTENT) ||
    radius > 1.152921504606847e+18 ||
    (radius > 0.0 && (radius < 8.673617379884035e-19 || extent >= CIRCLE_CANCELLATION_RATIO * radius)) ||
    (radius == 0.0 && extent >= CIRCLE_CANCELLATION_RATIO) ||
    (motion > 0.0 && motion < 9.5367431640625e-7 * extent);
}

// sqrt(square) - |along| or its negation, from the exact signed difference of squares.
// The caller tells us which of these two nonnegative differences it needs.
fn getTrajectoryChordDifference(
  differenceOfSquares: IntervalNumber, along: PlanarDistanceValue, halfChord: PlanarDistanceValue
) -> PlanarDistanceValue {
  if (differenceOfSquares.count == 0u) { return PlanarDistanceValue(0.0, 0); }
  var magnitude = scaleIntervalNumber(differenceOfSquares);
  magnitude.significand = abs(magnitude.significand);
  return divideIntervalScales(magnitude, addPlanarDistanceValues(along, halfChord));
}

// Geometry is expressed in numerator coordinates (actual position * denominator). On the line
// through start and end, use q = dot(position, end-start) as the along-track coordinate. The
// closed chord is [-h,h], where h^2 = r^2*denominator^2*|end-start|^2 - cross^2. The sign of h^2
// and the endpoint tests are decided before rounding either the projection or the square root.
// The time scale is span / |end-start|^2. Keep its exponent until multiplying by a chord length.
fn recoverTrajectoryCircle(
  start: IntervalPoint, end: IntervalPoint, denominator: IntervalNumber,
  radius: f32, span: IntervalNumber
) -> TrajectoryCircleInterval {
  var result: TrajectoryCircleInterval;
  let step = subtractIntervalPoints(end, start);
  let stepSquared = dotIntervalPoints(step, step);
  let radiusSquared = squareIntervalNumber(multiplyIntervalNumbers(getIntervalNumber(radius, 0), denominator));
  let startSquared = dotIntervalPoints(start, start);
  let endSquared = dotIntervalPoints(end, end);
  result.startOutside = select(0u, 1u, compareIntervalMagnitudes(startSquared, radiusSquared) > 0);
  result.endOutside = select(0u, 1u, compareIntervalMagnitudes(endSquared, radiusSquared) > 0);
  let timeSpan = scaleIntervalNumber(span);
  let positionScale = scaleIntervalNumber(denominator);
  if (stepSquared.count == 0u) {
    if (result.startOutside == 0u) {
      result.hit = 1u;
      result.exit = timeSpan;
      result.duration = timeSpan;
      result.minimum = divideIntervalScales(sqrtIntervalNumber(startSquared), positionScale);
    }
    return result;
  }
  let alongStart = dotIntervalPoints(start, step);
  let alongEnd = dotIntervalPoints(end, step);
  if ((result.startOutside != 0u && alongStart.negative == 0u) ||
      (result.endOutside != 0u && alongEnd.negative != 0u)) {
    return result;
  }
  let cross = crossIntervalPoints(start, step);
  let halfChordSquared = subtractIntervalNumbers(multiplyIntervalNumbers(radiusSquared, stepSquared),
    squareIntervalNumber(cross));
  if (halfChordSquared.negative != 0u) { return result; }
  result.hit = 1u;
  let timeScale = divideIntervalScales(timeSpan, scaleIntervalNumber(stepSquared));
  if (alongStart.negative == 0u) {
    result.minimum = divideIntervalScales(sqrtIntervalNumber(startSquared), positionScale);
  } else if (alongEnd.negative != 0u || alongEnd.count == 0u) {
    result.closestAtEnd = 1u;
    result.closest = timeSpan;
    result.minimum = divideIntervalScales(sqrtIntervalNumber(endSquared), positionScale);
  } else {
    var perpendicular = scaleIntervalNumber(cross);
    perpendicular.significand = abs(perpendicular.significand);
    result.minimum = divideIntervalScales(perpendicular,
      multiplyPlanarDistanceValues(sqrtIntervalNumber(stepSquared), positionScale));
    result.closest = multiplyPlanarDistanceValues(timeScale, scaleIntervalNumber(negateIntervalNumber(alongStart)));
  }
  if (result.startOutside == 0u && result.endOutside == 0u) {
    result.duration = timeSpan;
    result.exit = timeSpan;
    return result;
  }

  let halfChord = sqrtIntervalNumber(halfChordSquared);
  var startMagnitude = scaleIntervalNumber(alongStart);
  startMagnitude.significand = abs(startMagnitude.significand);
  // h^2 - q^2 = (r^2*denominator^2 - |position|^2) * |step|^2. This avoids
  // subtracting rounded projections when a root and an endpoint nearly coincide.
  let startDifference = multiplyIntervalNumbers(subtractIntervalNumbers(radiusSquared, startSquared), stepSquared);
  if (result.startOutside != 0u) {
    result.enter = multiplyPlanarDistanceValues(timeScale,
      getTrajectoryChordDifference(startDifference, startMagnitude, halfChord));
  }
  var exitFromStart = addPlanarDistanceValues(halfChord, startMagnitude);
  if (alongStart.negative == 0u) {
    exitFromStart = getTrajectoryChordDifference(startDifference, startMagnitude, halfChord);
  }
  result.exit = timeSpan;
  if (result.endOutside != 0u) {
    result.exit = multiplyPlanarDistanceValues(timeScale, exitFromStart);
  }
  if (result.startOutside == 0u) {
    result.duration = result.exit;
  } else if (result.endOutside != 0u) {
    result.duration = multiplyPlanarDistanceValues(timeScale,
      getPlanarDistanceValue(halfChord.significand, halfChord.exponent + 1));
  } else {
    var endMagnitude = scaleIntervalNumber(alongEnd);
    endMagnitude.significand = abs(endMagnitude.significand);
    var width = addPlanarDistanceValues(halfChord, endMagnitude);
    if (alongEnd.negative != 0u) {
      let endDifference = multiplyIntervalNumbers(subtractIntervalNumbers(radiusSquared, endSquared), stepSquared);
      width = getTrajectoryChordDifference(endDifference, endMagnitude, halfChord);
    }
    result.duration = multiplyPlanarDistanceValues(timeScale, width);
  }
  return result;
}
`;
