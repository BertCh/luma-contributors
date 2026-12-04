// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getExactFloat32ProductWGSL} from '../../analysis-core/kernels/exact-float32-product-wgsl';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';

const WINDOW_ACCUMULATOR_WORD_COUNT = 18;

/**
 * Accumulate the exact sum and sum of squares of up to 256 finite binary32 observations.
 * The smallest nonzero square is 2^-298. In those units the largest sum of squares is
 * below 2^562 (each observation is less than 2^128 in magnitude), so 18 words suffice.
 * Using the same unit for the signed sum lets both statistics share the rounding code.
 * No floating-point operations are needed, including for subnormal inputs and outputs.
 * @internal
 */
export const STREAMING_WINDOW_FLOAT_ACCUMULATOR_WGSL = /* wgsl */ `
${UINT64_WGSL}
${getExactFloat32ProductWGSL(WINDOW_ACCUMULATOR_WORD_COUNT)}

const FLOAT_SIGN_BIT: u32 = 0x80000000u;
const FLOAT_INFINITY_BITS: u32 = 0x7f800000u;
alias WindowAccumulator = array<u32, ${WINDOW_ACCUMULATOR_WORD_COUNT}>;

fn accumulateObservation(
  sum: ptr<function, WindowAccumulator>,
  sumOfSquares: ptr<function, WindowAccumulator>,
  bits: u32
) {
  let significand = getExactFloat32Significand(bits);
  if (significand == 0u) { return; }
  // Promote the observation from units of 2^-149 to the shared accumulator's 2^-298.
  addExactShiftedMagnitude(sum, vec3u(significand, 0u, 0u),
    getExactFloat32Shift(bits) + 149u, (bits & FLOAT_SIGN_BIT) != 0u);
  addExactFloat32Product(sumOfSquares, bits, bits, 1u, false);
}

// Takes ownership of the local accumulator contents and returns one rounded binary32 bit pattern.
fn roundWindowAccumulator(accumulator: ptr<function, WindowAccumulator>) -> u32 {
  let signBit = (*accumulator)[17u] & FLOAT_SIGN_BIT;
  if (signBit != 0u) {
    var carry = 1u;
    for (var wordIndex = 0u; wordIndex < 18u; wordIndex++) {
      let word = (*accumulator)[wordIndex];
      (*accumulator)[wordIndex] = ~word + carry;
      carry = u32(word == 0u && carry != 0u);
    }
  }

  var highestBit = 0u;
  var nonzero = false;
  // contract-allow: single-invocation highest set bit over 18 accumulator words.
  for (var wordLimit = 18u; wordLimit > 0u; wordLimit--) {
    let wordIndex = wordLimit - 1u;
    let word = (*accumulator)[wordIndex];
    if (word != 0u) {
      highestBit = 32u * wordIndex + firstLeadingBit(word);
      nonzero = true;
      break;
    }
  }
  if (!nonzero) { return 0u; }
  if (highestBit >= 426u) { return signBit | FLOAT_INFINITY_BITS; }

  // Keep at most 24 significant bits, with a minimum quantum of 2^-149 (149 accumulator bits).
  let shift = max(149u, max(highestBit, 23u) - 23u);
  let wordIndex = shift / 32u;
  let words = vec2<u32>((*accumulator)[wordIndex + 1u], (*accumulator)[wordIndex]);
  var significand = shiftRightUint64(words, shift % 32u).y;
  let guardPosition = shift - 1u;
  let guardWord = guardPosition / 32u;
  let guardBit = 1u << (guardPosition % 32u);
  var sticky = ((*accumulator)[guardWord] & (guardBit - 1u)) != 0u;
  // contract-allow: single-invocation the sticky bits occupy at most 18 accumulator words.
  for (var lowerWord = 0u; lowerWord < guardWord; lowerWord++) {
    sticky = sticky || (*accumulator)[lowerWord] != 0u;
  }
  let guard = ((*accumulator)[guardWord] & guardBit) != 0u;
  significand += u32(guard && (sticky || (significand & 1u) != 0u));

  // 2^-126 (smallest normal) is bit 172. A carry from subnormal rounding already has
  // the smallest normal encoding. A normal carry instead shifts the significand right.
  if (highestBit < 172u) { return signBit | significand; }
  if (significand == 0x1000000u) {
    highestBit++;
    significand >>= 1u;
  }
  return signBit | ((highestBit - 171u) << 23u) | (significand & 0x7fffffu);
}
`;
