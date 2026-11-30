// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {MULTIPLICATION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/multiplication-rounding-error-wgsl';

/**
 * Inclusive Gaussian support test shared by density and voxel counts. The caller supplies the
 * squared Mahalanobis distance, validated nonnegative float32 opacity and threshold words, and
 * whether the sample coincides with the Gaussian centre before rounding the displacement.
 * This block is also included in SPLAT_DENSITY_WGSL.
 * @internal
 */
export const SPLAT_DENSITY_SUPPORT_WGSL = /* wgsl */ `
struct SplatDensityPositiveParts {
  fraction: f32,
  exponent: i32,
}

fn getSplatDensityPositiveParts(word: u32) -> SplatDensityPositiveParts {
  if (word < 0x00800000u) {
    let parts = frexp(f32(word));
    return SplatDensityPositiveParts(parts.fract, parts.exp - 149);
  }
  let parts = frexp(bitcast<f32>(word));
  return SplatDensityPositiveParts(parts.fract, parts.exp);
}

fn getSplatDensitySupports(
  squaredOffset: f32, opacityWord: u32, minimumAlphaWord: u32, coincident: bool
) -> bool {
  let threshold = minimumAlphaWord & 0x7fffffffu;
  let opacity = opacityWord & 0x7fffffffu;
  if (threshold == 0u) { return true; }
  if (opacity < threshold) { return false; }
  // With positive opacity and scales, the Gaussian reaches its peak only at its centre.
  if (opacity == threshold) { return coincident; }
  let numerator = getSplatDensityPositiveParts(opacity);
  let denominator = getSplatDensityPositiveParts(threshold);
  let gap = numerator.exponent - denominator.exponent;
  var logRatio: f32;
  if (gap <= 1) {
    let scaled = ldexp(numerator.fraction, gap);
    let difference = scaled - denominator.fraction;
    let relativeGap = difference / denominator.fraction;
    if (relativeGap < 0.00390625) {
      // log1p(t) through t^3 avoids first rounding a ratio close to one. At t <= 2^-8,
      // the next term is below 1.5e-8 relative to the logarithm.
      logRatio = relativeGap * (1.0 + relativeGap * (-0.5 + relativeGap / 3.0));
    } else {
      logRatio = log(scaled / denominator.fraction);
    }
  } else {
    logRatio = f32(gap) * 0.6931471805599453 + log(numerator.fraction / denominator.fraction);
  }
  return squaredOffset <= 2.0 * logRatio;
}
`;

const SPLAT_DENSITY_WIDE_WGSL = /* wgsl */ `
// A pair carries the rounded value and a low part from integer significands. Keep both parts
// through quaternion products so cancellation cannot hide an offset along a very thin axis.
fn getSplatDensityWideSum(first: f32, second: f32) -> vec2f {
  let total = first + second;
  return vec2f(total, getAdditionRoundingError(first, second, total));
}

fn addSplatDensityWide(first: vec2f, second: vec2f) -> vec2f {
  let leading = getSplatDensityWideSum(first.x, second.x);
  return getSplatDensityWideSum(leading.x, leading.y + (first.y + second.y));
}

fn scaleSplatDensityWide(value: vec2f, coefficient: f32) -> vec2f {
  let product = value.x * coefficient;
  let residual = getMultiplicationRoundingError(value.x, coefficient, product);
  return getSplatDensityWideSum(product, residual + value.y * coefficient);
}

struct SplatDensityWideQuaternion {
  scalar: vec2f,
  first: vec2f,
  second: vec2f,
  third: vec2f,
}

fn getSplatDensityWideDot(coefficients: vec4f, value: SplatDensityWideQuaternion) -> vec2f {
  return addSplatDensityWide(
    addSplatDensityWide(scaleSplatDensityWide(value.scalar, coefficients.x),
      scaleSplatDensityWide(value.first, coefficients.y)),
    addSplatDensityWide(scaleSplatDensityWide(value.second, coefficients.z),
      scaleSplatDensityWide(value.third, coefficients.w)));
}

`;

function getSplatDensityThinRotationWGSL(signature: string, displacement: string): string {
  return /* wgsl */ `fn ${signature} -> vec3f {
  let absolute = abs(rotation);
  let maximum = max(max(absolute.x, absolute.y), max(absolute.z, absolute.w));
  // Power-of-two scaling preserves the encoded quaternion ratios without rounding them through
  // unit normalization. Use the shared subnormal-safe normalizer for an all-subnormal quaternion.
  var quaternion: vec4f;
  if (maximum >= 0x1p-126f) {
    let exponent: i32 = clamp(frexp(maximum).exp, -120, 120);
    quaternion = ldexp(rotation, vec4i(-exponent));
  } else {
    quaternion = getSplatUnitQuaternion(rotation);
  }
  let scalar = quaternion.x;
  let first = quaternion.y;
  let second = quaternion.z;
  let third = quaternion.w;
  let offset = SplatDensityWideQuaternion(vec2f(0.0),
    ${displacement});
  // Apply conjugate(q) * (0, position - center) * q, then divide by the squared quaternion
  // length only after the two products. In this scaled range that denominator is positive and normal.
  let left = SplatDensityWideQuaternion(
    getSplatDensityWideDot(vec4f(scalar, first, second, third), offset),
    getSplatDensityWideDot(vec4f(-first, scalar, third, -second), offset),
    getSplatDensityWideDot(vec4f(-second, -third, scalar, first), offset),
    getSplatDensityWideDot(vec4f(-third, second, -first, scalar), offset));
  let rotatedFirst = getSplatDensityWideDot(vec4f(first, scalar, third, -second), left);
  let rotatedSecond = getSplatDensityWideDot(vec4f(second, -third, scalar, first), left);
  let rotatedThird = getSplatDensityWideDot(vec4f(third, second, -first, scalar), left);
  return vec3f(rotatedFirst.x + rotatedFirst.y, rotatedSecond.x + rotatedSecond.y,
    rotatedThird.x + rotatedThird.y) / dot(quaternion, quaternion);
}
`;
}

/**
 * Compensated scene-to-local displacement for thin Gaussians sampled on a regular grid.
 * Supply the cell index plus one half, the encoded cell size and origin, the Gaussian
 * centre and the original quaternion. Use with SPLAT_COVARIANCE_WGSL and independently
 * of SPLAT_DENSITY_WGSL, which already declares the shared rounding helpers. This path
 * assumes the affine products and differences fit in finite float32.
 * @internal
 */
export const SPLAT_DENSITY_AFFINE_OFFSET_WGSL = /* wgsl */ `
${ADDITION_ROUNDING_ERROR_WGSL}
${MULTIPLICATION_ROUNDING_ERROR_WGSL}
${SPLAT_DENSITY_WIDE_WGSL}
fn getSplatDensityAffineAxisOffset(cellCentre: f32, cellSize: f32, origin: f32, centre: f32) -> vec2f {
  let magnitude = abs(centre);
  // The adder drops residuals below 2^-103. Cancel an exact, sufficiently large grid step
  // against its origin first so a tiny normal centre can survive as the whole displacement.
  if (magnitude >= 0x1p-126f && magnitude < 0x1p-103f) {
    let product = cellCentre * cellSize;
    if (product >= 0x1p-78f && product == -origin &&
        getMultiplicationRoundingError(cellCentre, cellSize, product) == 0.0) {
      return vec2f(-centre, 0.0);
    }
  }
  let step = scaleSplatDensityWide(vec2f(cellCentre, 0.0), cellSize);
  return addSplatDensityWide(getSplatDensityWideSum(origin, -centre), step);
}

${getSplatDensityThinRotationWGSL(
  'getSplatDensityThinAffineOffset(cellCentre: vec3f, cellSize: f32, origin: vec3f, center: vec3f, rotation: vec4f)',
  `getSplatDensityAffineAxisOffset(cellCentre.x, cellSize, origin.x, center.x),
    getSplatDensityAffineAxisOffset(cellCentre.y, cellSize, origin.y, center.y),
    getSplatDensityAffineAxisOffset(cellCentre.z, cellSize, origin.z, center.z)`
)}
`;

/** Field and ball-density arithmetic for the bounded neighbour walk. @internal */
export const SPLAT_DENSITY_WGSL = /* wgsl */ `
${ADDITION_ROUNDING_ERROR_WGSL}
${MULTIPLICATION_ROUNDING_ERROR_WGSL}
${SPLAT_DENSITY_SUPPORT_WGSL}
${SPLAT_DENSITY_WIDE_WGSL}${getSplatDensityThinRotationWGSL(
  'getSplatDensityThinOffset(position: vec3f, center: vec3f, rotation: vec4f)',
  `getSplatDensityWideSum(position.x, -center.x),
    getSplatDensityWideSum(position.y, -center.y),
    getSplatDensityWideSum(position.z, -center.z)`
)}
// Evaluate the whitened displacement in a Gaussian's own principal axes. The ratio
// needs only the range [-16, 16]: exp(-16^2 / 2) rounds to zero even with subnormals.
fn getSplatDensityAxisOffset(offset: f32, scale: f32) -> f32 {
  if (offset == 0.0) { return 0.0; }
  let numerator = frexp(abs(offset));
  let scaleWord = bitcast<u32>(scale);
  let isSubnormal = scaleWord < 0x00800000u;
  // Rescale a positive subnormal by 2^23 using its integer significand.
  let scaledScale: f32 = select(scale, f32(scaleWord) * 0x1p-126f, isSubnormal);
  let divisor = frexp(scaledScale);
  let exponent: i32 = numerator.exp - divisor.exp + select(0, 23, isSubnormal);
  if (exponent > 5) { return 16.0; }
  return min(16.0, ldexp(numerator.fract / divisor.fract, exponent));
}

fn getSplatDensitySquaredOffset(position: vec3f, center: vec3f, scale: vec3f, rotation: vec4f) -> f32 {
  let displacement = position - center;
  let extent = max(max(abs(displacement.x), abs(displacement.y)), abs(displacement.z));
  let narrowest = min(min(scale.x, scale.y), scale.z);
  var localOffset: vec3f;
  if (extent * 0.015625 > narrowest && isSplatFinite(extent)) {
    localOffset = getSplatDensityThinOffset(position, center, rotation);
  } else {
    localOffset = transpose(getSplatRotationMatrix(rotation)) * displacement;
  }
  if (!isSplatFinite(localOffset.x) || !isSplatFinite(localOffset.y) ||
      !isSplatFinite(localOffset.z)) { return 768.0; }
  let normalizedOffset = vec3f(
    getSplatDensityAxisOffset(localOffset.x, scale.x),
    getSplatDensityAxisOffset(localOffset.y, scale.y),
    getSplatDensityAxisOffset(localOffset.z, scale.z));
  return dot(normalizedOffset, normalizedOffset);
}

fn getSplatDensityPositionWords(position: vec3f) -> vec3u {
  let words = bitcast<vec3u>(position);
  return select(words, vec3u(0u), (words & vec3u(0x7fffffffu)) == vec3u(0u));
}

fn areSplatDensityCentersCoincident(first: vec3f, second: vec3f) -> bool {
  return all(getSplatDensityPositionWords(first) == getSplatDensityPositionWords(second));
}

// Decode subnormal squared distances before sqrt so the input cannot be flushed to zero.
fn getSplatDensityDistance(distanceWord: u32) -> f32 {
  if (distanceWord < 0x00800000u) {
    return sqrt(2.0 * f32(distanceWord)) * 0x1p-75f;
  }
  return sqrt(bitcast<f32>(distanceWord));
}

// Valid nonnegative squared word with its sign bit cleared. A zero return for distinct
// centres means the float32 displacement could not produce a positive normal distance.
fn getSplatDensityNeighborDistance(distanceWord: u32, position: vec3f, center: vec3f) -> f32 {
  if (distanceWord != 0u) { return getSplatDensityDistance(distanceWord); }
  let offset = position - center;
  let extent = max(max(abs(offset.x), abs(offset.y)), abs(offset.z));
  if (extent < 0x1p-126f || !isSplatFinite(extent)) { return 0.0; }
  let exponent = frexp(extent).exp;
  let scaled = ldexp(offset, vec3i(-exponent));
  let distance = ldexp(length(scaled), exponent);
  return select(0.0, distance, isSplatFinite(distance));
}

// The kernel calls this only with a positive normal float32 distance. Forming radius cubed
// directly would lose a representable quotient when that intermediate overflows or underflows.
fn getSplatBallDensity(count: u32, radius: f32) -> f32 {
  if (count == 0u) { return 0.0; }
  let distance = frexp(radius);
  let mantissa = distance.fract;
  let quotient = frexp(f32(count) / (4.188790204786391 * mantissa * mantissa * mantissa));
  let exponent = quotient.exp - 3 * distance.exp;
  if (exponent > 128) { return bitcast<f32>(0x7f7fffffu); }
  return ldexp(quotient.fract, exponent);
}
`;
