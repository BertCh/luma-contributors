// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getExactFloat32ProductWGSL} from '../../analysis-core/kernels/exact-float32-product-wgsl';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';

// In units of 2^-149, each finite binary32 has magnitude < 2^277. A radius-64 square
// has 16,641 < 2^15 cells, so every partial sum has magnitude < 2^292 and fits in
// ten 32-bit words with room for the sign.
const FOCAL_SUM_WORD_COUNT = 10;

/** Exact signed accumulation and final rounding for the focal overflow replay. */
export const FOCAL_OVERFLOW_WGSL = /* wgsl */ `
${UINT64_WGSL}
${getExactFloat32ProductWGSL(FOCAL_SUM_WORD_COUNT)}

const FOCAL_SUM_WORD_COUNT: u32 = ${FOCAL_SUM_WORD_COUNT}u;
alias FocalSumWords = array<u32, ${FOCAL_SUM_WORD_COUNT}>;

// Check the exact range before adding finite operands. An overflowing WGSL runtime addition
// may return an indeterminate value, so inspecting its result cannot reliably detect overflow.
fn exceedsFocalSumRange(first: f32, second: f32) -> bool {
  let firstWord = bitcast<u32>(first);
  let secondWord = bitcast<u32>(second);
  if (((firstWord ^ secondWord) & 0x80000000u) != 0u) { return false; }
  let firstMagnitude = firstWord & 0x7fffffffu;
  let secondMagnitude = secondWord & 0x7fffffffu;
  let largerMagnitude = max(firstMagnitude, secondMagnitude);
  if (largerMagnitude < 0x7f000000u) { return false; }
  let smallerMagnitude = min(firstMagnitude, secondMagnitude);
  // The larger operand and the finite endpoint share the 2^104 spacing. Encode the
  // exact gap to the endpoint so even an addend smaller than one endpoint ULP is tested.
  let headroom = 0x7f7fffffu - largerMagnitude;
  if (headroom == 0u) { return smallerMagnitude != 0u; }
  let leadingBit = firstLeadingBit(headroom);
  let headroomExponent = 231u + leadingBit;
  let headroomFraction = (headroom << (23u - leadingBit)) & 0x7fffffu;
  return smallerMagnitude > ((headroomExponent << 23u) | headroomFraction);
}

fn accumulateFocalValue(accumulator: ptr<function, FocalSumWords>, value: f32) {
  let bits = bitcast<u32>(value);
  let significand = getExactFloat32Significand(bits);
  if (significand != 0u) {
    addExactShiftedMagnitude(accumulator, vec3u(significand, 0u, 0u),
      getExactFloat32Shift(bits), (bits & 0x80000000u) != 0u);
  }
}

// Make the local sum an unsigned magnitude and return its binary32 sign bit.
fn makeFocalSumMagnitude(accumulator: ptr<function, FocalSumWords>) -> u32 {
  let sign = (*accumulator)[FOCAL_SUM_WORD_COUNT - 1u] & 0x80000000u;
  if (sign != 0u) {
    var carry = 1u;
    // contract-allow: single-invocation two's-complement negation over ten accumulator words.
    for (var wordIndex = 0u; wordIndex < FOCAL_SUM_WORD_COUNT; wordIndex++) {
      let word = (*accumulator)[wordIndex];
      let magnitude = ~word + carry;
      carry = u32(word == 0u && carry != 0u);
      (*accumulator)[wordIndex] = magnitude;
    }
  }
  return sign;
}

// Long division in base 2^16. The incoming remainder is below the valid-cell
// count (at most 16,641), so each dividend fits in a u32.
fn divideFocalSumMagnitude(magnitude: ptr<function, FocalSumWords>, divisor: u32) -> u32 {
  var remainder = 0u;
  // contract-allow: single-invocation division over ten accumulator words.
  for (var wordLimit = FOCAL_SUM_WORD_COUNT; wordLimit > 0u; wordLimit--) {
    let wordIndex = wordLimit - 1u;
    let word = (*magnitude)[wordIndex];
    let upperDividend = (remainder << 16u) | (word >> 16u);
    let upperQuotient = upperDividend / divisor;
    let lowerDividend = ((upperDividend % divisor) << 16u) | (word & 0xffffu);
    let lowerQuotient = lowerDividend / divisor;
    (*magnitude)[wordIndex] = (upperQuotient << 16u) | lowerQuotient;
    remainder = lowerDividend % divisor;
  }
  return remainder;
}

// Round the magnitude plus remainder/divisor in units of 2^-149, ties to even.
fn roundFocalSumBits(
  magnitude: ptr<function, FocalSumWords>, sign: u32, remainder: u32, divisor: u32
) -> u32 {
  var highestBit = 0u;
  // contract-allow: single-invocation leading-bit search over ten accumulator words.
  for (var wordLimit = FOCAL_SUM_WORD_COUNT; wordLimit > 0u; wordLimit--) {
    let wordIndex = wordLimit - 1u;
    let word = (*magnitude)[wordIndex];
    if (word != 0u) {
      highestBit = 32u * wordIndex + firstLeadingBit(word);
      break;
    }
  }

  if (highestBit <= 23u) {
    // The subnormals and the first normal binade share the 2^-149 spacing.
    // Their encodings are exactly the integer magnitude in those units.
    let units = (*magnitude)[0u];
    let twiceRemainder = 2u * remainder;
    let increment = u32(twiceRemainder > divisor ||
      (twiceRemainder == divisor && (units & 1u) != 0u));
    return sign | (units + increment);
  }
  if (highestBit >= 277u) {
    return sign | 0x7f800000u;
  }

  let discardedBits = highestBit - 23u;
  let firstWord = discardedBits / 32u;
  let retainedWords = vec2u((*magnitude)[firstWord + 1u], (*magnitude)[firstWord]);
  let significand = shiftRightUint64(retainedWords, discardedBits % 32u).y;
  let guardPosition = discardedBits - 1u;
  let guardWord = guardPosition / 32u;
  let guardMask = 1u << (guardPosition % 32u);
  let guard = ((*magnitude)[guardWord] & guardMask) != 0u;
  var sticky = remainder != 0u || ((*magnitude)[guardWord] & (guardMask - 1u)) != 0u;
  // contract-allow: single-invocation sticky-bit search over at most ten accumulator words.
  for (var wordIndex = 0u; wordIndex < guardWord; wordIndex++) {
    sticky = sticky || (*magnitude)[wordIndex] != 0u;
  }
  let increment = u32(guard && (sticky || (significand & 1u) != 0u));
  // Adding the increment to the packed magnitude also carries into the exponent,
  // including the transition from the largest finite encoding to infinity.
  let exponent = highestBit - 22u;
  return sign | (((exponent << 23u) | (significand & 0x7fffffu)) + increment);
}
`;
