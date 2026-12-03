// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  EXACT_ORIENTATION_MAGNITUDE_WGSL,
  EXACT_ORIENTATION_WGSL
} from '../../analysis-core/kernels/exact-orientation-wgsl';
import {SCALED_PLANAR_DISTANCE_WGSL} from '../../analysis-core/kernels/scaled-planar-distance-wgsl';
import {GET_NAN_WGSL, IS_FINITE_BITS_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {DENSITY_NORMAL_INTERVAL_WGSL} from '../point-density/density-normal-interval-wgsl';

const PROBABILITY_INPUT_WGSL = /* wgsl */ `
${GET_NAN_WGSL}

// Keep projected lengths, normalized differences and sampled positions finite in f32.
const MAXIMUM_MAGNITUDE: f32 = 1152921504606846976.0; // 2^60
const MINIMUM_POSITIVE_SCALE: f32 = 8.673617379884035e-19; // 2^-60

fn validProbabilityPoint(point: vec2f) -> bool {
  return isFiniteBits(point.x) && isFiniteBits(point.y) &&
    all(abs(point) <= vec2f(MAXIMUM_MAGNITUDE));
}

fn validProbabilityScale(value: f32) -> bool {
  let magnitudeBits = bitcast<u32>(value) & 0x7fffffffu;
  return magnitudeBits == 0u || (isFiniteBits(value) &&
    value >= MINIMUM_POSITIVE_SCALE && value <= MAXIMUM_MAGNITUDE);
}

fn probabilityPointsCoincide(first: vec2f, second: vec2f) -> bool {
  let firstBits = bitcast<vec2u>(first);
  let secondBits = bitcast<vec2u>(second);
  let magnitudes = (firstBits | secondBits) & vec2u(0x7fffffffu);
  return (firstBits.x == secondBits.x || magnitudes.x == 0u) &&
    (firstBits.y == secondBits.y || magnitudes.y == 0u);
}
`;

export const PROBABILISTIC_GEOMETRY_ROW_WGSL = /* wgsl */ `
${IS_FINITE_BITS_WGSL}
${PROBABILITY_INPUT_WGSL}
`;

// At the largest permitted Poisson radius mean (< 70), the omitted tail is below 4e-19.
const RICE_POISSON_MAXIMUM_TERMS = 160;
const RICE_QUADRATURE_PANEL_COUNT = 4;

export const RADIUS_GAP_WGSL = /* wgsl */ `
// Resolve near-boundary cancellation in the original coordinates. Expanding the
// squared distance gives six products; subtracting the radius squared gives seven.
// Each product uses the shared exact 24-by-24-bit multiply and 256-bit accumulator.
fn probabilityRadiusGap(first: vec2f, second: vec2f, separation: f32, radius: f32) -> f32 {
  if (radius == 0.0) {
    // Compare the original bits, including distinct points whose distance rounds to zero.
    return select(-1.0, 0.0, probabilityPointsCoincide(first, second));
  }
  let gap = radius - separation;
  if (abs(gap) > 2.0e-6 * max(radius, separation)) { return gap; }

  var left = array<f32, 7>(first.x, second.x, first.x, first.y, second.y, first.y, radius);
  var right = array<f32, 7>(first.x, second.x, second.x, first.y, second.y, second.y, radius);
  var products: array<vec2u, 7>;
  var exponents: array<i32, 7>;
  var negatives: array<bool, 7>;
  var minimumExponent = 100000;
  var maximumExponent = -100000;
  for (var term = 0u; term < 7u; term++) {
    let leftBits = bitcast<u32>(left[term]);
    let rightBits = bitcast<u32>(right[term]);
    let leftMagnitude = leftBits & 0x7fffffffu;
    let rightMagnitude = rightBits & 0x7fffffffu;
    if (leftMagnitude == 0u || rightMagnitude == 0u) { continue; }
    let leftExponent = leftMagnitude >> 23u;
    let rightExponent = rightMagnitude >> 23u;
    let leftMantissa = (leftMagnitude & 0x7fffffu) | select(0u, 0x800000u, leftExponent != 0u);
    let rightMantissa = (rightMagnitude & 0x7fffffu) | select(0u, 0x800000u, rightExponent != 0u);
    let doubled = term == 2u || term == 5u;
    let exponent = i32(max(1u, leftExponent)) + i32(max(1u, rightExponent)) - 300 +
      select(0, 1, doubled);
    products[term] = multiply24(leftMantissa, rightMantissa);
    exponents[term] = exponent;
    negatives[term] = (((leftBits ^ rightBits) >> 31u) != 0u) != (doubled || term == 6u);
    minimumExponent = min(minimumExponent, exponent);
    maximumExponent = max(maximumExponent, exponent);
  }
  if (maximumExponent - minimumExponent > ORIENT_MAXIMUM_SPAN) { return getNaN(); }
  var positive: array<u32, 8>;
  var negative: array<u32, 8>;
  for (var term = 0u; term < 7u; term++) {
    let product = products[term];
    if (all(product == vec2u(0u))) { continue; }
    let shift = u32(exponents[term] - minimumExponent);
    if (negatives[term]) {
      accumulateShifted(&negative, product.x, product.y, shift);
    } else {
      accumulateShifted(&positive, product.x, product.y, shift);
    }
  }

  // Subtract smaller from larger with exact integer borrow, then convert the leading words.
  var distanceExceedsRadius = false;
  for (var count = 8u; count > 0u; count--) {
    let slot = count - 1u;
    if (positive[slot] != negative[slot]) {
      distanceExceedsRadius = positive[slot] > negative[slot];
      break;
    }
    if (slot == 0u) { return 0.0; }
  }
  var difference: array<u32, 8>;
  var borrow = 0u;
  var leading = 0u;
  for (var slot = 0u; slot < 8u; slot++) {
    let larger = select(negative[slot], positive[slot], distanceExceedsRadius);
    let smaller = select(positive[slot], negative[slot], distanceExceedsRadius);
    let unborrowed = larger - smaller;
    let word = unborrowed - borrow;
    borrow = select(0u, 1u, larger < smaller || unborrowed < borrow);
    difference[slot] = word;
    if (word != 0u) { leading = slot; }
  }
  var significand = f32(difference[leading]);
  if (leading > 0u) { significand += f32(difference[leading - 1u]) * 2.3283064365386963e-10; }
  let divisor = frexp(separation + radius);
  let quotient = frexp(significand / divisor.fract);
  let exponent = minimumExponent + 32 * i32(leading) + quotient.exp - divisor.exp;
  // At a subnormal gap preserve the certified sign for the deterministic comparison.
  var magnitude = 1.17549435e-38;
  if (exponent >= -125) { magnitude = ldexp(quotient.fract, exponent); }
  return select(magnitude, -magnitude, distanceExceedsRadius);
}
`;

export const DISTANCE_METRICS_WGSL = /* wgsl */ `
${EXACT_ORIENTATION_WGSL}
${PROBABILITY_INPUT_WGSL}
${SCALED_PLANAR_DISTANCE_WGSL}
${RADIUS_GAP_WGSL}
`;

const NORMAL_MASS_WGSL = /* wgsl */ `
${DENSITY_NORMAL_INTERVAL_WGSL}
// Beyond 15 sigma even the entire one-sided tail rounds to zero in binary32.
const MAXIMUM_NORMAL_ARGUMENT: f32 = 15.0;
fn probabilityNormalMass(lower: f32, upper: f32, width: f32) -> f32 {
  if (upper <= -MAXIMUM_NORMAL_ARGUMENT || lower >= MAXIMUM_NORMAL_ARGUMENT || width <= 0.0) {
    return 0.0;
  }
  let clippedLower = max(-MAXIMUM_NORMAL_ARGUMENT, lower);
  let clippedUpper = min(MAXIMUM_NORMAL_ARGUMENT, upper);
  let clippedWidth = select(clippedUpper - clippedLower, width,
    lower >= -MAXIMUM_NORMAL_ARGUMENT && upper <= MAXIMUM_NORMAL_ARGUMENT);
  return clamp(getDensityNormalIntervalMassWithWidth(clippedLower, clippedUpper, clippedWidth), 0.0, 1.0);
}
`;

const RICE_CDF_WGSL = /* wgsl */ `
// Positive 8-point Gauss-Legendre nodes and weights on [-1, 1].
const RICE_NODES = array<f32, 4>(0.1834346425, 0.5255324099, 0.7966664774, 0.9602898565);
const RICE_WEIGHTS = array<f32, 4>(0.3626837834, 0.3137066459, 0.2223810345, 0.1012285363);

fn riceSlice(
  angle: f32, span: f32, radius: f32, separation: f32, gap: f32
) -> f32 {
  let ordinate = span * sin(angle);
  let relativeOrdinate = ordinate / radius;
  let boundaryCosine = select(
    sqrt(max(0.0, 1.0 - relativeOrdinate * relativeOrdinate)), cos(angle), radius == span);
  let halfChord = radius * boundaryCosine;
  // sqrt(radius^2 - ordinate^2) - separation = gap - ordinate^2 / (radius + halfChord).
  let upper = gap - (relativeOrdinate * ordinate) / (1.0 + boundaryCosine);
  let lower = -halfChord - separation;
  let conditional = probabilityNormalMass(lower, upper, 2.0 * halfChord);
  return cos(angle) * exp(-0.5 * ordinate * ordinate) * conditional;
}

fn riceCDF(meanDistance: f32, radius: f32, signedGap: f32, deviation: f32) -> f32 {
  if (deviation == 0.0) { return select(0.0, 1.0, signedGap >= 0.0); }
  if (radius == 0.0) { return 0.0; }
  let gap = signedGap / deviation;
  // By the reverse triangle inequality, saturation errors are at most exp(-gap^2 / 2).
  if (gap >= 9.0) { return 1.0; }
  if (gap <= -MAXIMUM_NORMAL_ARGUMENT) { return 0.0; }
  let separation = meanDistance / deviation;
  let scaledRadius = radius / deviation;

  if (separation <= 8.0 && scaledRadius <= 11.75) {
    let meanNoncentral = 0.5 * separation * separation;
    let meanRadius = 0.5 * scaledRadius * scaledRadius;
    // The noncentral chi-square with 2 df mixes central chi-squares with 2+2N df
    // for N ~ Poisson(meanNoncentral). Their lower tails are P(K > N) for
    // K ~ Poisson(meanRadius). Sum positive terms with a single forward recurrence.
    var noncentralMass = exp(-meanNoncentral);
    var radiusMass = exp(-meanRadius);
    var noncentralPrefix = 0.0;
    var probability = 0.0;
    for (var count = 1u; count <= ${RICE_POISSON_MAXIMUM_TERMS}u; count++) {
      noncentralPrefix += noncentralMass;
      radiusMass *= meanRadius / f32(count);
      probability += radiusMass * noncentralPrefix;
      noncentralMass *= meanNoncentral / f32(count);
    }
    return clamp(probability, 0.0, 1.0);
  }

  // Equivalent conditional-normal integral over the disk. Symmetry halves the ordinate domain.
  // y = span*sin(angle) removes the endpoint square root when span is the disk radius.
  let span = min(8.0, scaledRadius);
  let panelHalfWidth = 0.7853981633974483 / f32(${RICE_QUADRATURE_PANEL_COUNT}u);
  var integral = 0.0;
  for (var panel = 0u; panel < ${RICE_QUADRATURE_PANEL_COUNT}u; panel++) {
    let midpoint = f32(2u * panel + 1u) * panelHalfWidth;
    for (var node = 0u; node < 4u; node++) {
      let offset = panelHalfWidth * RICE_NODES[node];
      integral += RICE_WEIGHTS[node] * (
        riceSlice(midpoint - offset, span, scaledRadius, separation, gap) +
        riceSlice(midpoint + offset, span, scaledRadius, separation, gap));
    }
  }
  return clamp(0.7978845608028654 * span * panelHalfWidth * integral, 0.0, 1.0);
}
`;

export const DISTANCE_PROBABILITY_WGSL = /* wgsl */ `
${PROBABILISTIC_GEOMETRY_ROW_WGSL}
${NORMAL_MASS_WGSL}
${RICE_CDF_WGSL}
`;

const DIRECTED_LINE_WGSL = /* wgsl */ `
fn loadProbabilityAxis(direction: vec2f) -> vec2f {
  let scale = max(abs(direction.x), abs(direction.y));
  if (scale < 1.17549435e-38) { return vec2f(getNaN()); }
  let scaled = direction / scale;
  return scaled / length(scaled);
}

fn leftNormalProjection(point: vec2f, lineStart: vec2f, lineEnd: vec2f, lineLength: f32) -> f32 {
  if (!(lineLength > 0.0)) { return getNaN(); }
  let direction = lineEnd - lineStart;
  let delta = point - lineStart;
  let first = direction.x * delta.y;
  let second = direction.y * delta.x;
  let determinant = first - second;
  if (abs(determinant) > max(1.17549435e-38, 3.0e-7 * (abs(first) + abs(second)))) {
    return determinant / lineLength;
  }
  return orientExactDeterminant(lineStart, lineEnd, point) / lineLength;
}

fn normalCDF(value: f32) -> f32 {
  if (value <= -MAXIMUM_NORMAL_ARGUMENT) { return 0.0; }
  if (value >= MAXIMUM_NORMAL_ARGUMENT) { return 1.0; }
  if (value < 0.0) { return getDensityNormalSurvival(-value); }
  return 1.0 - getDensityNormalSurvival(value);
}
`;

export const HALF_PLANE_PROBABILITY_WGSL = /* wgsl */ `
${EXACT_ORIENTATION_WGSL}
${EXACT_ORIENTATION_MAGNITUDE_WGSL}
${PROBABILITY_INPUT_WGSL}
${NORMAL_MASS_WGSL}
${DIRECTED_LINE_WGSL}
`;

export const SEGMENT_BUFFER_PROBABILITY_WGSL = /* wgsl */ `
${HALF_PLANE_PROBABILITY_WGSL}
${SCALED_PLANAR_DISTANCE_WGSL}
${RADIUS_GAP_WGSL}
${RICE_CDF_WGSL}

fn segmentBufferProbabilityBounds(
  point: vec2f, segmentStart: vec2f, segmentEnd: vec2f, radius: f32, deviation: f32
) -> vec2f {
  let direction = segmentEnd - segmentStart;
  if (probabilityPointsCoincide(segmentStart, segmentEnd)) {
    let separation = getPlanarPointSegmentDistance(point, segmentStart, segmentEnd);
    let gap = probabilityRadiusGap(point, segmentStart, separation, radius);
    if (!isFiniteBits(gap)) { return vec2f(getNaN()); }
    return vec2f(riceCDF(separation, radius, gap, deviation));
  }
  if (deviation == 0.0) {
    let separation = getPlanarPointSegmentDistance(point, segmentStart, segmentEnd);
    return vec2f(riceCDF(separation, radius, radius - separation, deviation));
  }
  if (radius == 0.0) { return vec2f(0.0); }

  let axis = loadProbabilityAxis(direction);
  if (!isFiniteBits(axis.x) || !isFiniteBits(axis.y)) { return vec2f(getNaN()); }
  let fromStart = point - segmentStart;
  let fromEnd = point - segmentEnd;
  let lineLength = dot(direction, axis);
  let normalProjection = leftNormalProjection(point, segmentStart, segmentEnd, lineLength);
  if (!isFiniteBits(normalProjection)) { return vec2f(getNaN()); }
  let across = normalProjection / deviation;
  let startCut = -dot(fromStart, axis) / deviation;
  let endCut = -dot(fromEnd, axis) / deviation;
  let span = lineLength / deviation;
  let height = radius / deviation;
  let inset = height * 0.7071067811865476;
  let strip = probabilityNormalMass(-height - across, height - across, 2.0 * height);
  let insetStrip = probabilityNormalMass(-inset - across, inset - across, 2.0 * inset);

  // The capsule contains its central rectangle and an inscribed rectangle in each half-disk.
  // Its outer bounding rectangle contains the whole capsule.
  let central = probabilityNormalMass(startCut, endCut, span) * strip;
  let startCap = probabilityNormalMass(startCut - inset, startCut, inset);
  let endCap = probabilityNormalMass(endCut, endCut + inset, inset);
  let lower = clamp(central + insetStrip * (startCap + endCap), 0.0, 1.0);
  let upper = probabilityNormalMass(startCut - height, endCut + height,
    span + 2.0 * height) * strip;
  return vec2f(lower, clamp(upper, lower, 1.0));
}
`;
