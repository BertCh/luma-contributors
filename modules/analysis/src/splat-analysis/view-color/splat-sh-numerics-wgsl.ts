// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';

const SPLAT_SH_RESULT_WGSL = /* wgsl */ `
struct SplatSHResult {
  value: vec3f,
  valid: bool,
}
const SPLAT_SH_INVALID_RESULT = SplatSHResult(vec3f(0.0), false);
`;

/** Compensated sums for the small rotation bands. @internal */
export const SPLAT_SH_SUM_WGSL = /* wgsl */ `
${ADDITION_ROUNDING_ERROR_WGSL}
${SPLAT_SH_RESULT_WGSL}

// With up to seven terms and weights smaller than 4, 2^120 leaves headroom for every partial
// sum. Scale only channels that need it, preserving small values in the other channels.
const SPLAT_SH_UNSCALED_LIMIT: f32 = 0x1p120;
const SPLAT_SH_DOWNSCALE: f32 = 0x1p-8;
const SPLAT_SH_FLOAT32_MAXIMUM: f32 = 0x1.fffffep127;

struct SplatSHSum {
  high: vec3f,
  low: vec3f,
}
const SPLAT_SH_ZERO_SUM = SplatSHSum(vec3f(0.0), vec3f(0.0));

fn getSplatSHSumScale(maximumCoefficient: vec3f) -> vec3f {
  return select(vec3f(1.0), vec3f(SPLAT_SH_DOWNSCALE),
    maximumCoefficient > vec3f(SPLAT_SH_UNSCALED_LIMIT));
}

fn getSplatSHSumError(first: vec3f, second: vec3f, rounded: vec3f) -> vec3f {
  return vec3f(getAdditionRoundingError(first.x, second.x, rounded.x),
    getAdditionRoundingError(first.y, second.y, rounded.y),
    getAdditionRoundingError(first.z, second.z, rounded.z));
}

fn addSplatSHSum(total: SplatSHSum, term: vec3f) -> SplatSHSum {
  let next = total.high + term;
  return SplatSHSum(next, total.low + getSplatSHSumError(total.high, term, next));
}

fn restoreSplatSHSum(total: SplatSHSum, scale: vec3f) -> SplatSHResult {
  let value = total.high + total.low;
  let limit = vec3f(SPLAT_SH_FLOAT32_MAXIMUM) * scale;
  if (any(abs(value) > limit)) { return SPLAT_SH_INVALID_RESULT; }
  // When rounding lands exactly on the limit, the discarded error can still cross it.
  let atLimit = abs(value) == limit;
  if (any(atLimit)) {
    let error = getSplatSHSumError(total.high, total.low, value);
    if (any(select(vec3<bool>(false), sign(value) * error > vec3f(0.0), atLimit))) {
      return SPLAT_SH_INVALID_RESULT;
    }
  }
  let restored = value * select(vec3f(1.0), vec3f(1.0 / SPLAT_SH_DOWNSCALE), scale < vec3f(1.0));
  return SplatSHResult(restored, true);
}
`;

/** Exact sum of the rounded color products, with one final rounding. @internal */
export const SPLAT_SH_COLOR_SUM_WGSL = /* wgsl */ `
${SPLAT_SH_RESULT_WGSL}

// Each finite f32 is an integer multiple of 2^-149 with at most 277 bits.
// Eighteen base-2^16 bins leave room for up to 17 signed terms (16 products and the bias).
// Accumulating before carrying keeps each signed bin well within i32 range.
const SH_COLOR_BIN_COUNT: u32 = 18u;
const SH_COLOR_BIN_MASK: u32 = 0xffffu;
const SH_COLOR_OVERFLOW: u32 = 0x7f800000u;
alias SplatSHColorBins = array<i32, SH_COLOR_BIN_COUNT>;

fn addSplatSHColorTerm(bins: ptr<function, SplatSHColorBins>, term: f32) {
  let word = bitcast<u32>(term);
  let exponent = (word >> 23u) & 0xffu;
  let significand = (word & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  if (significand == 0u) { return; }
  let firstBit = max(exponent, 1u) - 1u;
  let bin = firstBit / 16u;
  let offset = firstBit % 16u;
  let signMultiplier = select(1, -1, (word >> 31u) != 0u);
  let lower = significand << offset;
  (*bins)[bin] += signMultiplier * i32(lower & SH_COLOR_BIN_MASK);
  (*bins)[bin + 1u] += signMultiplier * i32((lower >> 16u) & SH_COLOR_BIN_MASK);
  if (offset > 8u) {
    (*bins)[bin + 2u] += signMultiplier * i32(significand >> (32u - offset));
  }
}

fn finishSplatSHColorChannel(bins: ptr<function, SplatSHColorBins>) -> u32 {
  for (var bin = 0u; bin + 1u < SH_COLOR_BIN_COUNT; bin++) {
    (*bins)[bin + 1u] += (*bins)[bin] >> 16u;
    (*bins)[bin] &= 0xffff;
  }
  // After carrying, the last bin is signed and the rest are unsigned digits.
  var leadingBin = SH_COLOR_BIN_COUNT - 1u;
  if ((*bins)[leadingBin] < 0) { return 0u; }
  while (leadingBin > 0u && (*bins)[leadingBin] == 0) {
    leadingBin--;
  }
  let leadingDigit = u32((*bins)[leadingBin]);
  if (leadingDigit == 0u) { return 0u; }
  let leadingBit = leadingBin * 16u + firstLeadingBit(leadingDigit);
  if (leadingBit > 276u) { return SH_COLOR_OVERFLOW; }
  if (leadingBit <= 23u) {
    // Subnormals and the first normal binade have the same integer and f32 bit patterns.
    return u32((*bins)[0u]) | (u32((*bins)[1u]) << 16u);
  }

  // Read the leading 24 bits plus the next bit for rounding.
  let guardBit = leadingBit - 24u;
  let bin = guardBit / 16u;
  let offset = guardBit % 16u;
  let digit = u32((*bins)[bin]);
  var window = (digit >> offset) | (u32((*bins)[bin + 1u]) << (16u - offset));
  if (offset > 7u) {
    window |= u32((*bins)[bin + 2u]) << (32u - offset);
  }
  let significand = (window >> 1u) & 0xffffffu;
  let guard = (window & 1u) != 0u;
  var sticky = (digit & ((1u << offset) - 1u)) != 0u;
  for (var lowerBin = 0u; lowerBin < bin && !sticky; lowerBin++) {
    sticky = (*bins)[lowerBin] != 0;
  }
  if (leadingBit == 276u && significand == 0xffffffu && (guard || sticky)) {
    return SH_COLOR_OVERFLOW;
  }
  let roundUp = guard && (sticky || (significand & 1u) != 0u);
  // Addition carries a rounded significand into the exponent if needed.
  return ((leadingBit - 22u) << 23u) + (significand & 0x7fffffu) + u32(roundUp);
}

fn finishSplatSHColor(red: u32, green: u32, blue: u32) -> SplatSHResult {
  if (red == SH_COLOR_OVERFLOW || green == SH_COLOR_OVERFLOW || blue == SH_COLOR_OVERFLOW) {
    return SPLAT_SH_INVALID_RESULT;
  }
  return SplatSHResult(vec3f(bitcast<f32>(red), bitcast<f32>(green), bitcast<f32>(blue)), true);
}
`;

/** Unit camera-to-centre direction from the uploaded float32 words. @internal */
export const SPLAT_SH_DIRECTION_WGSL = /* wgsl */ `
struct SplatSHDisplacementAxis {
  fraction: f32,
  exponent: i32,
}

fn getSplatSHCoordinateExponent(word: u32) -> i32 {
  return i32(max(1u, (word >> 23u) & 0xffu));
}

fn getSplatSHScaledCoordinate(word: u32, exponent: i32, commonExponent: i32) -> f32 {
  let shift = exponent - commonExponent;
  if (shift < -125) { return 0.0; }
  let magnitude = word & 0x7fffffffu;
  let significand = (magnitude & 0x7fffffu) | select(0u, 0x800000u, magnitude >= 0x800000u);
  let fraction = ldexp(f32(significand), -24);
  return ldexp(select(fraction, -fraction, (word >> 31u) != 0u), shift);
}

fn getSplatSHDisplacementAxis(position: u32, camera: u32) -> SplatSHDisplacementAxis {
  let positionExponent = getSplatSHCoordinateExponent(position);
  let cameraExponent = getSplatSHCoordinateExponent(camera);
  // Use a separate scale for each subtraction. Equal large coordinates on one axis
  // cannot erase a small real displacement on another axis.
  let commonExponent = max(positionExponent, cameraExponent);
  let difference = getSplatSHScaledCoordinate(position, positionExponent, commonExponent) -
    getSplatSHScaledCoordinate(camera, cameraExponent, commonExponent);
  if (difference == 0.0) { return SplatSHDisplacementAxis(0.0, -256); }
  let parts = frexp(difference);
  return SplatSHDisplacementAxis(parts.fract, commonExponent - 126 + parts.exp);
}

fn alignSplatSHDisplacementAxis(axis: SplatSHDisplacementAxis, commonExponent: i32) -> f32 {
  let shift = axis.exponent - commonExponent;
  if (shift < -125) { return 0.0; }
  return ldexp(axis.fraction, shift);
}

fn getSplatSHViewDirection(position: vec3u, camera: vec3u) -> vec3f {
  let first = getSplatSHDisplacementAxis(position.x, camera.x);
  let second = getSplatSHDisplacementAxis(position.y, camera.y);
  let third = getSplatSHDisplacementAxis(position.z, camera.z);
  let maximumExponent = max(first.exponent, max(second.exponent, third.exponent));
  if (maximumExponent == -256) { return vec3f(0.0); }
  // frexp fractions have their leading bit at 2^-1. Align that bit to 1 so
  // normalization can retain any component that is still normal at unit length.
  let commonExponent = maximumExponent - 1;
  return normalize(vec3f(alignSplatSHDisplacementAxis(first, commonExponent),
    alignSplatSHDisplacementAxis(second, commonExponent),
    alignSplatSHDisplacementAxis(third, commonExponent)));
}
`;
