// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SPLAT_FRAME_DYADIC_WGSL} from '../operations/splat-frame-dyadic-wgsl';
import {
  GPU_SPLAT_COLLISION_QUERY_CONTACT_TOLERANCE,
  GPU_SPLAT_COLLISION_QUERY_MAXIMUM_ITERATIONS,
  GPU_SPLAT_COLLISION_QUERY_MAXIMUM_ROWS
} from './splat-collision-query-parameters';

/** Four packed vec4 rows per prepared shape (centre and three axes with their radii). @internal */
export const SPLAT_COLLISION_SHAPE_BYTE_LENGTH = 64;

/** WGSL types, layout and sentinels shared by the shape and collision passes. @internal */
export const SPLAT_COLLISION_SHAPE_LAYOUT_WGSL = /* wgsl */ `
struct CollisionShape {
  axes: mat3x3f,
  radiusWords: vec3u,
}

const COLLISION_SHAPE_WORD_COUNT: u32 = ${SPLAT_COLLISION_SHAPE_BYTE_LENGTH / 4}u;
const NO_CONTACT_SCORE: u32 = 0xffffffffu;

fn isCollisionCapValid(word: u32) -> bool {
  if ((word & 0x7fffffffu) == 0u) { return true; }
  if (word < 0x3f800000u || word > bitcast<u32>(f32(${GPU_SPLAT_COLLISION_QUERY_MAXIMUM_ROWS}u))) {
    return false;
  }
  let value = bitcast<f32>(word);
  return value == floor(value);
}

fn isCollisionParametersValid(sigmaWord: u32, capWord: u32) -> bool {
  return sigmaWord >= 0x00800000u && sigmaWord < 0x7f800000u && isCollisionCapValid(capWord);
}

`;

/** Reads the packed preparation output without converting the original centre and radius words. @internal */
export function getShapeReaders(
  name: 'Query' | 'Splat',
  binding: 'preparedQueries' | 'preparedScene'
) {
  return /* wgsl */ `
    fn read${name}Group(base: u32) -> vec4u {
      return vec4u(${binding}[base], ${binding}[base + 1u], ${binding}[base + 2u], ${binding}[base + 3u]);
    }
    fn read${name}Shape(base: u32) -> CollisionShape {
      let first = read${name}Group(base + 4u);
      let second = read${name}Group(base + 8u);
      let third = read${name}Group(base + 12u);
      let axes = mat3x3f(bitcast<vec3f>(first.xyz), bitcast<vec3f>(second.xyz), bitcast<vec3f>(third.xyz));
      return CollisionShape(axes, vec3u(first.w, second.w, third.w));
    }
  `;
}

/**
 * Centre and radius exponent arithmetic on original storage words. Calculations stay in a
 * scaled normal range even when the raw displacement exceeds float32 or a centre is subnormal.
 * @internal
 */
export const SPLAT_COLLISION_NUMERIC_WGSL = /* wgsl */ `
${SPLAT_FRAME_DYADIC_WGSL}

fn getCollisionWordParts(word: u32) -> FrameFloatParts {
  let exponent = (word >> 23u) & 255u;
  return FrameFloatParts((word & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u),
    i32(max(1u, exponent)) - 150, word >> 31u);
}

fn getCollisionWordDyadic(word: u32) -> FrameDyadic {
  let parts = getCollisionWordParts(word);
  return normalizeFrameWords(vec4u(0u, 0u, 0u, parts.mantissa), parts.exponent, parts.negative);
}

fn getCollisionDifference(sceneWord: u32, queryWord: u32) -> FrameDyadic {
  if (sceneWord == queryWord) { return FRAME_DYADIC_ZERO; }
  return sumFrameTerms(getCollisionWordDyadic(sceneWord), getCollisionWordDyadic(queryWord ^ 0x80000000u),
    FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO, FRAME_DYADIC_ZERO);
}

fn getCollisionRadiusProduct(radiusWord: u32, sigma: FrameFloatParts) -> FrameDyadic {
  let radius = getCollisionWordParts(radiusWord);
  let significand = multiplyUint32Wide(radius.mantissa, sigma.mantissa);
  return normalizeFrameWords(vec4u(vec2u(0u), significand), radius.exponent + sigma.exponent, 0u);
}

fn isCollisionRadiusSupported(radius: FrameDyadic) -> bool {
  let lower = getCollisionWordDyadic(0x00800000u);
  let upper = getCollisionWordDyadic(0x7f7fffffu);
  return radius.exponent >= lower.exponent &&
    (radius.exponent < upper.exponent ||
      (radius.exponent == upper.exponent && !isLessFrameWords(upper.words, radius.words)));
}

// Restore the power-of-two scale by adjusting the exponent word. A score that would be
// subnormal rounds to the same published margin as zero. No floating-point overflow can occur.
fn getCollisionScaledScoreWord(normalizedScore: f32, scaleExponent: i32) -> u32 {
  let word = bitcast<u32>(normalizedScore);
  if (word >= 0x7f800000u) { return NO_CONTACT_SCORE; }
  if (word == 0u) { return 0u; }
  let exponent = i32(word >> 23u) + 2 * scaleExponent;
  if (exponent >= 255) { return NO_CONTACT_SCORE; }
  if (exponent <= 0) { return 0u; }
  return (u32(exponent) << 23u) | (word & 0x7fffffu);
}
`;

/**
 * Original WGSL evaluation of the Gilitschenski–Hanebeck/Splat-Nav contact condition.
 * Cauchy–Binet expresses both the determinant and the adjugate quadratic as sums of squared
 * triple products. This avoids subtracting nearly equal terms in an inverse of a thin ellipsoid's
 * covariance matrix. Group the triples by the number of axes taken from each shape so the
 * objective samples are scalar polynomial evaluations.
 * @internal
 */
export const SPLAT_COLLISION_CONTACT_WGSL = /* wgsl */ `
${SPLAT_COLLISION_SHAPE_LAYOUT_WGSL}
${SPLAT_COLLISION_NUMERIC_WGSL}

struct CollisionContactPolynomial {
  numerator: vec3f,
  denominator: vec4f,
}

const COLLISION_RELATIVE_SCORE_ERROR: f32 = 1.0 / 262144.0;

fn largestCollisionComponent(value: vec3f) -> f32 {
  return max(value.x, max(value.y, value.z));
}

fn smallestCollisionComponent(value: vec3f) -> f32 {
  return min(value.x, min(value.y, value.z));
}

fn getCollisionScaledAxes(axes: mat3x3f, radii: vec3f) -> mat3x3f {
  return mat3x3f(axes[0] * radii.x, axes[1] * radii.y, axes[2] * radii.z);
}

// The local-to-scene matrix is a proper rotation; the cross product of two unscaled local
// axes is the third. Form these cofactors directly to avoid cancellation.
fn getCollisionAreaRadii(radii: vec3f) -> vec3f {
  return radii.yzx * radii.zxy;
}

fn getCollisionContactPolynomial(
  query: CollisionShape, scene: CollisionShape, queryRadii: vec3f, sceneRadii: vec3f,
  direction: vec3f
) -> CollisionContactPolynomial {
  let queryFactors = getCollisionScaledAxes(query.axes, queryRadii);
  let sceneFactors = getCollisionScaledAxes(scene.axes, sceneRadii);
  let queryAreas = getCollisionScaledAxes(query.axes, getCollisionAreaRadii(queryRadii));
  let sceneAreas = getCollisionScaledAxes(scene.axes, getCollisionAreaRadii(sceneRadii));
  let projectedQuery = transpose(queryAreas) * direction;
  let projectedScene = transpose(sceneAreas) * direction;
  var mixedNumerator = 0.0;
  var mixedQueryDenominator = 0.0;
  var mixedSceneDenominator = 0.0;
  for (var axis = 0u; axis < 3u; axis++) {
    let mixedDirection = transpose(sceneFactors) * cross(direction, queryFactors[axis]);
    let mixedQuery = transpose(queryAreas) * sceneFactors[axis];
    let mixedScene = transpose(sceneAreas) * queryFactors[axis];
    mixedNumerator += dot(mixedDirection, mixedDirection);
    mixedQueryDenominator += dot(mixedQuery, mixedQuery);
    mixedSceneDenominator += dot(mixedScene, mixedScene);
  }
  let queryVolume = queryRadii.x * queryRadii.y * queryRadii.z;
  let sceneVolume = sceneRadii.x * sceneRadii.y * sceneRadii.z;
  return CollisionContactPolynomial(
    vec3f(dot(projectedQuery, projectedQuery), mixedNumerator, dot(projectedScene, projectedScene)),
    vec4f(queryVolume * queryVolume, mixedQueryDenominator, mixedSceneDenominator, sceneVolume * sceneVolume)
  );
}

// Each square-root coefficient is the length of a vector of signed projections or
// triple products. Bound the error in each signed term before squaring: a term can
// nearly vanish through cancellation even when all of its operands are large.
fn getCollisionEvaluationScales(
  polynomial: CollisionContactPolynomial, queryRadii: vec3f, sceneRadii: vec3f, direction: vec3f
) -> vec2f {
  // Allow 64 float32 ULPs at one for the Euclidean error in a unit axis, including
  // scaled quaternion normalization (dot, inverseSqrt, and products) and matrix formation.
  // Each term has at most two such axes. A further 16 ULPs at one cover rounded radii,
  // cross and dot arithmetic, and the conversion of summed squares back to lengths.
  const AXIS_ERROR: f32 = 1.0 / 131072.0;
  const ARITHMETIC_ERROR: f32 = 1.0 / 524288.0;
  const PROJECTION_ERROR: f32 = AXIS_ERROR + ARITHMETIC_ERROR;
  const TRIPLE_ERROR: f32 = 2.0 * AXIS_ERROR + 2.0 * ARITHMETIC_ERROR;
  let queryAreaLength = length(getCollisionAreaRadii(queryRadii));
  let sceneAreaLength = length(getCollisionAreaRadii(sceneRadii));
  let queryRadiusLength = length(queryRadii);
  let sceneRadiusLength = length(sceneRadii);
  let numeratorError = length(direction) * vec3f(
    PROJECTION_ERROR * queryAreaLength,
    TRIPLE_ERROR * queryRadiusLength * sceneRadiusLength,
    PROJECTION_ERROR * sceneAreaLength);
  let numeratorLength = sqrt(polynomial.numerator);
  let denominatorLength = sqrt(polynomial.denominator);
  let denominatorError = vec4f(
    ARITHMETIC_ERROR * denominatorLength.x,
    TRIPLE_ERROR * queryAreaLength * sceneRadiusLength,
    TRIPLE_ERROR * sceneAreaLength * queryRadiusLength,
    ARITHMETIC_ERROR * denominatorLength.w);
  if (any(numeratorLength <= 2.0 * numeratorError) ||
      any(denominatorLength <= 2.0 * denominatorError)) {
    return vec2f(0.0);
  }

  // The triangle inequality bounds the true lengths. Since the polynomial weights
  // are nonnegative, the largest relative error of either set of coefficients
  // bounds that entire sum at every weight.
  let numeratorRelativeError = largestCollisionComponent(numeratorError / numeratorLength);
  let denominatorRatios = denominatorError / denominatorLength;
  let denominatorRelativeError = max(max(denominatorRatios.x, denominatorRatios.y),
    max(denominatorRatios.z, denominatorRatios.w));
  let lower = (1.0 - numeratorRelativeError) / (1.0 + denominatorRelativeError);
  let upper = (1.0 + numeratorRelativeError) / (1.0 - denominatorRelativeError);
  // Leave additional relative room for forming weights, summing positive terms and dividing.
  return vec2f(lower * lower * (1.0 - COLLISION_RELATIVE_SCORE_ERROR),
    upper * upper * (1.0 + COLLISION_RELATIVE_SCORE_ERROR));
}

fn getCollisionContactValue(polynomial: CollisionContactPolynomial, weight: f32) -> f32 {
  let complement = 1.0 - weight;
  let mixed = weight * complement;
  let querySquared = complement * complement;
  let sceneSquared = weight * weight;
  let numerator = dot(polynomial.numerator, vec3f(querySquared, mixed, sceneSquared));
  let denominator = dot(polynomial.denominator,
    vec4f(querySquared * complement, mixed * complement, mixed * weight, sceneSquared * weight));
  return (mixed * numerator) / denominator;
}

// Return the best sampled score and bounds on the true maximum for the rounded direction.
fn maximizeCollisionContact(polynomial: CollisionContactPolynomial, scales: vec2f) -> vec3f {
  const SECTION: f32 = 0.3819660112501051;
  const MAXIMUM_ITERATIONS: u32 = ${GPU_SPLAT_COLLISION_QUERY_MAXIMUM_ITERATIONS}u;
  var lower = 0.0;
  var upper = 1.0;
  var first = SECTION;
  var second = 1.0 - SECTION;
  var firstValue = getCollisionContactValue(polynomial, first);
  var secondValue = getCollisionContactValue(polynomial, second);
  var upperBound = 0.0;
  for (var iteration = 0u; iteration < MAXIMUM_ITERATIONS; iteration++) {
    // Stop before rounded weights become too close for a stable secant.
    let weightGap = second - first;
    if (weightGap <= (upper - lower) * 0.125) { break; }
    // The exact contact function is concave. Extend the secant through the sample
    // intervals to bound the discarded side if evaluation error reversed the comparison.
    if (firstValue < secondValue) {
      let firstUpper = firstValue * scales.y;
      let rise = max(0.0, firstUpper - secondValue * scales.x);
      upperBound = max(upperBound, firstUpper + rise * ((first - lower) / weightGap));
      lower = first;
      first = second;
      firstValue = secondValue;
      second = upper - (upper - lower) * SECTION;
      secondValue = getCollisionContactValue(polynomial, second);
    } else {
      let secondUpper = secondValue * scales.y;
      let rise = max(0.0, secondUpper - firstValue * scales.x);
      upperBound = max(upperBound, secondUpper + rise * ((upper - second) / weightGap));
      upper = second;
      second = first;
      secondValue = firstValue;
      first = lower + (upper - lower) * SECTION;
      firstValue = getCollisionContactValue(polynomial, first);
    }
  }
  // The exact objective vanishes at 0 and 1. Interpolating from either endpoint
  // through the remaining sample bounds the maximum anywhere in the retained interval.
  let best = max(firstValue, secondValue);
  let remainingFactor = max(upper / first, (1.0 - lower) / (1.0 - first));
  return vec3f(best, best * scales.x, max(upperBound, firstValue * scales.y * remainingFactor));
}

// Nonnegative finite scores sort by their bit patterns. The sentinel is the identity of
// the published uint32 minimum and cannot mask a resolved result.
fn getCollisionContactScore(
  query: CollisionShape, scene: CollisionShape, queryCentre: vec3u, sceneCentre: vec3u,
  sigmaWord: u32
) -> u32 {
  let sigma = getCollisionWordParts(sigmaWord);
  let sceneFirst = getCollisionRadiusProduct(scene.radiusWords.x, sigma);
  let sceneSecond = getCollisionRadiusProduct(scene.radiusWords.y, sigma);
  let sceneThird = getCollisionRadiusProduct(scene.radiusWords.z, sigma);
  if (any(query.radiusWords < vec3u(0x00800000u)) ||
      !isCollisionRadiusSupported(sceneFirst) || !isCollisionRadiusSupported(sceneSecond) ||
      !isCollisionRadiusSupported(sceneThird)) {
    return NO_CONTACT_SCORE;
  }
  let queryFirst = getCollisionWordDyadic(query.radiusWords.x);
  let querySecond = getCollisionWordDyadic(query.radiusWords.y);
  let queryThird = getCollisionWordDyadic(query.radiusWords.z);
  let radiusExponent = max(max(queryFirst.exponent, max(querySecond.exponent, queryThird.exponent)),
    max(sceneFirst.exponent, max(sceneSecond.exponent, sceneThird.exponent)));
  let queryRadii = vec3f(getFrameAlignedFraction(queryFirst, radiusExponent),
    getFrameAlignedFraction(querySecond, radiusExponent), getFrameAlignedFraction(queryThird, radiusExponent));
  let sceneRadii = vec3f(getFrameAlignedFraction(sceneFirst, radiusExponent),
    getFrameAlignedFraction(sceneSecond, radiusExponent), getFrameAlignedFraction(sceneThird, radiusExponent));
  let minimumRadius = smallestCollisionComponent(min(queryRadii, sceneRadii));
  let maximumRadius = largestCollisionComponent(max(queryRadii, sceneRadii));
  // This bound keeps even the square of the smallest normalized volume in the normal range.
  if (minimumRadius < maximumRadius * 0x1p-16f) { return NO_CONTACT_SCORE; }

  let east = getCollisionDifference(sceneCentre.x, queryCentre.x);
  let north = getCollisionDifference(sceneCentre.y, queryCentre.y);
  let up = getCollisionDifference(sceneCentre.z, queryCentre.z);
  let distanceExponent = max(east.exponent, max(north.exponent, up.exponent));
  if (distanceExponent == FRAME_DYADIC_ZERO.exponent) { return 0u; }
  let direction = vec3f(getFrameAlignedFraction(east, distanceExponent),
    getFrameAlignedFraction(north, distanceExponent), getFrameAlignedFraction(up, distanceExponent));
  var scores: vec3f;
  if (all(query.radiusWords == vec3u(query.radiusWords.x)) &&
      all(scene.radiusWords == vec3u(scene.radiusWords.x))) {
    // Sphere contact depends only on displacement and the sum of radii.
    let distance = length(direction) / (queryRadii.x + sceneRadii.x);
    scores = distance * distance *
      vec3f(1.0, 1.0 - COLLISION_RELATIVE_SCORE_ERROR, 1.0 + COLLISION_RELATIVE_SCORE_ERROR);
  } else {
    let polynomial = getCollisionContactPolynomial(query, scene, queryRadii, sceneRadii, direction);
    let scales = getCollisionEvaluationScales(polynomial, queryRadii, sceneRadii, direction);
    if (scales.x == 0.0) { return NO_CONTACT_SCORE; }
    scores = maximizeCollisionContact(polynomial, scales);
  }
  let scoreWord = getCollisionScaledScoreWord(scores.x, distanceExponent - radiusExponent);
  if (scoreWord == NO_CONTACT_SCORE || scoreWord == 0u) { return scoreWord; }

  // For each s, sqrt(F(s)) is a norm with Lipschitz constant <= 1/(2*minimumRadius).
  // The same bound holds for max_s sqrt(F(s)). Add the centre-conversion error to the
  // score interval in this metric. Express the interval relative to the scaled score.
  let contactDistance = sqrt(bitcast<f32>(scoreWord));
  let centreGuard = 0x1p-22f * length(direction) / (minimumRadius * sqrt(scores.x));
  let threshold = sqrt(1.0 + ${GPU_SPLAT_COLLISION_QUERY_CONTACT_TOLERANCE});
  let relativeThreshold = threshold / contactDistance;
  let lower = sqrt(scores.y / scores.x) - centreGuard - 0x1p-20f;
  let upper = sqrt(scores.z / scores.x) + centreGuard + 0x1p-20f;
  if (relativeThreshold >= lower && relativeThreshold <= upper) {
    return NO_CONTACT_SCORE;
  }
  return scoreWord;
}
`;
