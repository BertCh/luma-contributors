// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getExactFloat32ProductWGSL} from '../../analysis-core/kernels/exact-float32-product-wgsl';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';

const VOLUME_ACCUMULATOR_WORD_COUNT = 19;

/**
 * Exact signed sums of binary32 products for the saddle decision, affine bounds and edge
 * interpolation. Terms are measured in units of 2^-298. The largest term uses 506 exponent
 * bits plus a 48-bit significand and up to 24 bits for twice the grid index. Nineteen words
 * leave room for the sign and carries, including when comparing the quotient to a midpoint.
 * @internal
 */
export const VOLUME_ISOSURFACE_EXACT_WGSL = /* wgsl */ `
${UINT64_WGSL}
${getExactFloat32ProductWGSL(VOLUME_ACCUMULATOR_WORD_COUNT)}

const VOLUME_INTEGER_WORDS = ${VOLUME_ACCUMULATOR_WORD_COUNT}u;
const VOLUME_SIGN_BIT = 0x80000000u;
const VOLUME_MAXIMUM_FINITE = 0x1.fffffep127f;

fn addVolumeProduct(
  accumulator: ptr<function, array<u32, ${VOLUME_ACCUMULATOR_WORD_COUNT}>>,
  multiplicand: f32, multiplier: f32, factor: u32, negate: bool
) {
  addExactFloat32Product(accumulator, bitcast<u32>(multiplicand), bitcast<u32>(multiplier),
    factor, negate);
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
