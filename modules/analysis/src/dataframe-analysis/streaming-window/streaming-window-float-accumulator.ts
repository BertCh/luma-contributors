// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';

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

const FLOAT_SIGN_BIT: u32 = 0x80000000u;
const FLOAT_INFINITY_BITS: u32 = 0x7f800000u;
alias WindowAccumulator = array<u32, 18>;

fn addWindowTerm(
  accumulator: ptr<function, WindowAccumulator>,
  magnitude: vec2<u32>,
  bitOffset: u32,
  subtractTerm: bool
) {
  let firstWord = bitOffset / 32u;
  let shift = bitOffset % 32u;
  let shifted = shiftLeftUint64(magnitude, shift);
  var upperWord = 0u;
  if (shift != 0u) { upperWord = magnitude.x >> (32u - shift); }
  let term = vec3<u32>(shifted.y, shifted.x, upperWord);
  var carry = 0u;
  // contract-allow: single-invocation carry or borrow through at most 18 accumulator words.
  for (var wordIndex = firstWord; wordIndex < 18u; wordIndex++) {
    let termIndex = wordIndex - firstWord;
    var part = 0u;
    if (termIndex < 3u) {
      part = term[termIndex];
    } else if (carry == 0u) {
      break;
    }
    let previous = (*accumulator)[wordIndex];
    if (subtractTerm) {
      let difference = previous - part;
      (*accumulator)[wordIndex] = difference - carry;
      carry = u32(previous < part || difference < carry);
    } else {
      let combined = previous + part;
      let next = combined + carry;
      (*accumulator)[wordIndex] = next;
      carry = u32(combined < previous || next < combined);
    }
  }
}

fn accumulateObservation(
  sum: ptr<function, WindowAccumulator>,
  sumOfSquares: ptr<function, WindowAccumulator>,
  bits: u32
) {
  let exponent = (bits >> 23u) & 255u;
  let significand = (bits & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  if (significand == 0u) { return; }
  // The absolute observation is significand * 2^(shift - 149).
  let shift = max(exponent, 1u) - 1u;
  addWindowTerm(sum, vec2<u32>(0u, significand), shift + 149u, (bits & FLOAT_SIGN_BIT) != 0u);
  addWindowTerm(sumOfSquares, multiplyUint32Wide(significand, significand), 2u * shift, false);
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
