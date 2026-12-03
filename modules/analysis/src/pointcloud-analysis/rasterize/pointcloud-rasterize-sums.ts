// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Float32 spans [-149, 128) in binary magnitude. Leave another 24 bits for the input row count
// and one for the sign. The weighted sum extends the lower bound so tiny weights can still
// multiply large observations before quantization.
export const RASTERIZE_MEAN_WORD_COUNT = 10;
export const RASTERIZE_WEIGHTED_VALUE_WORD_COUNT = 15;

/** Decode finite float32 values into a signed significand and an unbiased binary exponent. */
export const RASTERIZE_FLOAT_PARTS_WGSL = /* wgsl */ `
struct RasterizeScaledValue {
  fraction: f32,
  exponent: i32,
}

fn getRasterizeParts(value: f32) -> RasterizeScaledValue {
  let bits = bitcast<u32>(value);
  let magnitude = bits & 0x7fffffffu;
  if (magnitude == 0u) { return RasterizeScaledValue(0.0, 0); }
  let biasedExponent = magnitude >> 23u;
  let significand = (magnitude & 0x7fffffu) | select(0u, 0x800000u, biasedExponent != 0u);
  let leading = i32(firstLeadingBit(significand));
  let fraction = ldexp(f32(significand), -leading);
  return RasterizeScaledValue(select(fraction, -fraction, (bits >> 31u) != 0u),
    i32(max(biasedExponent, 1u)) - 150 + leading);
}
`;

/** Fixed-point formats for the value and weighted-value sums. */
export const RASTERIZE_SUM_LAYOUT_WGSL = /* wgsl */ `
const MEAN_WORDS = ${RASTERIZE_MEAN_WORD_COUNT}u;
const WEIGHTED_VALUE_WORDS = ${RASTERIZE_WEIGHTED_VALUE_WORD_COUNT}u;
const MEAN_UNIT = -149i;
const WEIGHTED_VALUE_UNIT = -320i;
`;

/** Point-to-cell scatter of signed significands into 320- or 480-bit little-endian storage. */
export const RASTERIZE_ADD_WIDE_SUM_WGSL = /* wgsl */ `
fn addRasterizeWideSum(
  base: u32, wordCount: u32, value: f32, exponent: i32, unitExponent: i32
) {
  let bits = bitcast<u32>(value);
  let magnitude = bits & 0x7fffffffu;
  if (magnitude == 0u) { return; }
  let biasedExponent = magnitude >> 23u;
  var significand = (magnitude & 0x7fffffu) | select(0u, 0x800000u, biasedExponent != 0u);
  var shift = i32(max(biasedExponent, 1u)) - 150 + exponent - unitExponent;
  if (shift < 0) {
    if (shift < -24) { return; }
    // Round below the accumulator's unit, nearest with ties to even.
    let right = u32(-shift);
    let retained = significand >> right;
    let leftover = significand & ((1u << right) - 1u);
    let halfway = 1u << (right - 1u);
    significand = retained + u32(leftover > halfway || (leftover == halfway && (retained & 1u) != 0u));
    shift = 0;
  }
  let firstWord = u32(shift) / 32u;
  let bit = u32(shift) % 32u;
  let lowWord = significand << bit;
  let highWord = (significand >> 1u) >> (31u - bit);
  let negative = (bits >> 31u) != 0u;
  var carry = 0u;
  // Each atomic returns the old word. The carry or borrow applies to the next word regardless
  // of interleaving. Any modular wrap during an encoding cancels by publication.
  for (var word = firstWord; word < wordCount; word += 1u) {
    var segment = 0u;
    if (word == firstWord) {
      segment = lowWord;
    } else if (word == firstWord + 1u) {
      segment = highWord;
    } else if (carry == 0u) {
      break;
    }
    let term = segment + carry;
    carry = u32(term < segment);
    if (term == 0u) { continue; }
    if (negative) {
      let prior = atomicSub(&sums[base + word], term);
      carry += u32(prior < term);
    } else {
      let prior = atomicAdd(&sums[base + word], term);
      carry += u32(prior + term < prior);
    }
  }
}
`;

/** Decode after all carries and cancellations have settled. Uses the shared 96-bit rounder. */
export const RASTERIZE_READ_WIDE_SUM_WGSL = /* wgsl */ `
fn readRasterizeWideSum(base: u32, wordCount: u32, unitExponent: i32) -> RasterizeScaledValue {
  let negative = (sums[base + wordCount - 1u] >> 31u) != 0u;
  var carry = u32(negative);
  var highest = 0u;
  var high = 0u;
  var low = 0u;
  var previous = 0u;
  var earlierNonzero = false;
  var sticky = false;
  for (var word = 0u; word < wordCount; word += 1u) {
    let stored = sums[base + word];
    let magnitude = select(stored, ~stored + carry, negative);
    carry = u32(carry == 1u && magnitude == 0u);
    if (magnitude != 0u) {
      highest = word;
      high = magnitude;
      low = previous;
      sticky = earlierNonzero;
    }
    earlierNonzero = earlierNonzero || previous != 0u;
    previous = magnitude;
  }
  if (high == 0u) { return RasterizeScaledValue(0.0, 0); }
  let leadingBit = i32(firstLeadingBit(high));
  let fraction = getFixedPointFloat(vec3u(low | u32(sticky), high, 0u), -32 - leadingBit);
  return RasterizeScaledValue(select(fraction, -fraction, negative),
    unitExponent + 32 * i32(highest) + leadingBit);
}

fn divideRasterizeSum(
  total: RasterizeScaledValue, denominator: f32, smallest: f32, largest: f32
) -> f32 {
  if (total.fraction == 0.0) { return clamp(0.0, smallest, largest); }
  let quotient = frexp(total.fraction / denominator);
  let exponent = total.exponent + quotient.exp;
  // A rounded quotient can reach the next binade at the extreme of the float32 range.
  if (exponent > 128) { return select(largest, smallest, total.fraction < 0.0); }
  return clamp(ldexp(quotient.fract, exponent), smallest, largest);
}
`;

/** Retains the distance exponent through the power and through multiplication by the value. */
export const RASTERIZE_WEIGHT_WGSL = /* wgsl */ `
fn getRasterizeWeight(nearest: f32, distance: f32, power: f32) -> RasterizeScaledValue {
  if (bitcast<u32>(nearest) == bitcast<u32>(distance)) {
    return RasterizeScaledValue(1.0, 0);
  }
  let nearParts = getRasterizeParts(nearest);
  let farParts = getRasterizeParts(distance);
  if (power == 1.0) {
    return RasterizeScaledValue(nearParts.fraction / farParts.fraction,
      nearParts.exponent - farParts.exponent);
  }
  let logRatio = f32(nearParts.exponent - farParts.exponent) +
    log2(nearParts.fraction / farParts.fraction);
  let logWeight = min(0.0, power * logRatio);
  let exponent = floor(logWeight);
  return RasterizeScaledValue(exp2(logWeight - exponent), i32(exponent));
}
`;
