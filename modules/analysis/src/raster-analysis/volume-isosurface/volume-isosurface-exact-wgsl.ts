// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';

/**
 * Exact signed sums of binary32 products for the saddle decision, affine bounds and edge
 * interpolation. Terms are measured in units of 2^-298. The largest term uses 506 exponent
 * bits plus a 48-bit significand and up to 24 bits for twice the grid index. Nineteen words
 * leave room for the sign and carries, including when comparing the quotient to a midpoint.
 * @internal
 */
export const VOLUME_ISOSURFACE_EXACT_WGSL = /* wgsl */ `
${UINT64_WGSL}

const VOLUME_INTEGER_WORDS = 19u;
const VOLUME_SIGN_BIT = 0x80000000u;
const VOLUME_MAXIMUM_FINITE = 0x1.fffffep127f;

fn getVolumeSignificand(bits: u32) -> u32 {
  return (bits & 0x7fffffu) | select(0u, 0x800000u, (bits & 0x7f800000u) != 0u);
}

fn addVolumeProduct(
  accumulator: ptr<function, array<u32, 19>>,
  multiplicand: f32, multiplier: f32, factor: u32, negate: bool
) {
  let firstBits = bitcast<u32>(multiplicand);
  let secondBits = bitcast<u32>(multiplier);
  let firstSignificand = getVolumeSignificand(firstBits);
  let secondSignificand = getVolumeSignificand(secondBits);
  if (firstSignificand == 0u || secondSignificand == 0u || factor == 0u) { return; }

  let product = multiplyUint32Wide(firstSignificand, secondSignificand);
  let lower = multiplyUint32Wide(product.y, factor);
  let upper = multiplyUint32Wide(product.x, factor);
  let middle = lower.x + upper.y;
  let high = upper.x + select(0u, 1u, middle < lower.x);
  let shift = max((firstBits >> 23u) & 255u, 1u) + max((secondBits >> 23u) & 255u, 1u) - 2u;
  let firstWord = shift / 32u;
  let bit = shift % 32u;
  var words = vec4u(lower.y << bit, middle << bit, high << bit, 0u);
  if (bit != 0u) {
    words |= extractBits(vec4u(0u, lower.y, middle, high), 32u - bit, bit);
  }

  let negative = select(0u, 1u, (((firstBits ^ secondBits) & VOLUME_SIGN_BIT) != 0u) != negate);
  let signMask = 0u - negative;
  var carry = negative;
  // contract-allow: single-invocation Carries span at most 19 words of the exact product sum.
  for (var word = firstWord; word < VOLUME_INTEGER_WORDS; word++) {
    let relative = word - firstWord;
    if (relative >= 4u && carry == negative) { break; }
    let addend = select(0u, words[min(relative, 3u)], relative < 4u) ^ signMask;
    let partial = (*accumulator)[word] + addend;
    let total = partial + carry;
    carry = select(0u, 1u, partial < addend || total < partial);
    (*accumulator)[word] = total;
  }
}

fn isVolumeIntegerNegative(accumulator: ptr<function, array<u32, 19>>) -> bool {
  return ((*accumulator)[VOLUME_INTEGER_WORDS - 1u] & VOLUME_SIGN_BIT) != 0u;
}

// A signed significand times 2^exponent, with an unbiased exponent.
struct VolumeMagnitude {
  significand: f32,
  exponent: i32,
}

fn getVolumeIntegerMagnitude(accumulator: ptr<function, array<u32, 19>>) -> VolumeMagnitude {
  let negative = isVolumeIntegerNegative(accumulator);
  let signMask = select(0u, 0xffffffffu, negative);
  var carry = select(0u, 1u, negative);
  var leadingWord = 0u;
  var leadingIndex = 0u;
  var lowerWord = 0u;
  var lowerWordSticky = 0u;
  var earlierWords = 0u;
  var previous = 0u;
  // contract-allow: single-invocation Sign conversion visits exactly 19 accumulator words.
  for (var word = 0u; word < VOLUME_INTEGER_WORDS; word++) {
    let inverted = (*accumulator)[word] ^ signMask;
    let magnitude = inverted + carry;
    carry = select(0u, 1u, magnitude < inverted);
    if (magnitude != 0u) {
      leadingWord = magnitude;
      leadingIndex = word;
      lowerWord = previous;
      lowerWordSticky = earlierWords;
    }
    earlierWords |= previous;
    previous = magnitude;
  }
  if (leadingWord == 0u) { return VolumeMagnitude(0.0, 0); }
  let shift = countLeadingZeros(leadingWord);
  var aligned = leadingWord << shift;
  if (shift != 0u) {
    aligned |= extractBits(lowerWord, 32u - shift, shift);
  }
  let leading = extractBits(aligned, 8u, 24u);
  let remainder = aligned & 255u;
  let sticky = (lowerWord << shift) | lowerWordSticky;
  let roundUp = remainder > 128u || (remainder == 128u && (sticky != 0u || (leading & 1u) != 0u));
  let significand = leading + select(0u, 1u, roundUp);
  let fraction: f32 = f32(significand) * 0x1p-24f;
  let normalized = frexp(fraction);
  let exponent = i32(leadingIndex * 32u + 32u - shift) - 298 + normalized.exp;
  return VolumeMagnitude(select(normalized.fract, -normalized.fract, negative), exponent);
}

fn getVolumeIntegerSign(accumulator: ptr<function, array<u32, 19>>) -> i32 {
  if (isVolumeIntegerNegative(accumulator)) { return -1; }
  // contract-allow: single-invocation A positive sum has a set bit in at most 19 words.
  for (var word = 0u; word < VOLUME_INTEGER_WORDS; word++) {
    if ((*accumulator)[word] != 0u) { return 1; }
  }
  return 0;
}
`;
