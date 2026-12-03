// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';

/** Exact sign of three float32 products, with UINT64_WGSL supplied by the caller. */
export const NORMAL_ORIENTATION_DOT_SIGN_BODY_WGSL = /* wgsl */ `
// The smallest nonzero product is 2^-298. This exponent orders zero below every product
// and every nonzero difference of two products.
const ZERO_PRODUCT_EXPONENT: i32 = -1000i;

struct DotMagnitude {
  // Exact significand normalized so that its leading bit is bit 47, or zero.
  significand: vec2u,
  exponent: i32,
}

fn normalizeDotMagnitude(significand: vec2u, power: i32) -> DotMagnitude {
  if (all(significand == vec2u(0u))) {
    return DotMagnitude(significand, ZERO_PRODUCT_EXPONENT);
  }
  var highest = firstLeadingBit(significand.y);
  if (significand.x != 0u) {
    highest = 32u + firstLeadingBit(significand.x);
  }
  return DotMagnitude(shiftLeftUint64(significand, 47u - highest), power + i32(highest));
}

fn getDotProductMagnitude(first: u32, second: u32) -> DotMagnitude {
  let firstExponent = (first >> 23u) & 0xffu;
  let secondExponent = (second >> 23u) & 0xffu;
  let firstSignificand = (first & 0x007fffffu) | select(0u, 0x00800000u, firstExponent != 0u);
  let secondSignificand = (second & 0x007fffffu) | select(0u, 0x00800000u, secondExponent != 0u);
  let power = i32(max(1u, firstExponent) + max(1u, secondExponent)) - 300i;
  return normalizeDotMagnitude(multiplyUint32Wide(firstSignificand, secondSignificand), power);
}

fn compareDotMagnitude(first: DotMagnitude, second: DotMagnitude) -> i32 {
  if (first.exponent != second.exponent) {
    return select(-1i, 1i, first.exponent > second.exponent);
  }
  return compareUint64(first.significand, second.significand);
}

fn compareDotMagnitudeWithSum(lone: DotMagnitude, larger: DotMagnitude, smaller: DotMagnitude) -> i32 {
  let order = compareDotMagnitude(lone, larger);
  if (order < 0i || smaller.exponent == ZERO_PRODUCT_EXPONENT) { return order; }
  if (order == 0i) { return -1i; }

  // If the leading exponents differ by at least two, lone is at least twice the next
  // power of two above each addend. Otherwise the exact difference fits in 49 bits.
  let exponentGap = lone.exponent - larger.exponent;
  if (exponentGap >= 2i) { return 1i; }
  let difference = subtractUint64(
    shiftLeftUint64(lone.significand, u32(exponentGap)), larger.significand
  );
  // A 49-bit difference already exceeds the smaller (at most 48-bit) addend
  // at the same scale. The remaining differences can be normalized exactly.
  if (difference.x >= 0x10000u) { return 1i; }
  return compareDotMagnitude(normalizeDotMagnitude(difference, larger.exponent - 47i), smaller);
}

fn isNormalInputDotNegative(first: vec3u, second: vec3u) -> bool {
  let firstNonzero = (first & vec3u(LOW_BITS)) != vec3u(0u);
  let bothNonzero = select(vec3u(0u), second & vec3u(LOW_BITS), firstNonzero) != vec3u(0u);
  // Code zero for an absent product, one for a positive product and two for a negative one.
  let signs = select(vec3u(0u), vec3u(1u) + ((first ^ second) >> vec3u(31u)), bothNonzero);
  let hasNegative = any(signs == vec3u(2u));
  if (!hasNegative || !any(signs == vec3u(1u))) { return hasNegative; }

  // Mixed signs are the only case where cancellation can change the result. Compare the
  // term with the lone sign against the sum of the opposing terms, including a zero term.
  let negativeCount = u32(signs.x == 2u) + u32(signs.y == 2u) + u32(signs.z == 2u);
  let loneCode = select(1u, 2u, negativeCount == 1u);
  let loneLane = select(select(2u, 1u, signs.y == loneCode), 0u, signs.x == loneCode);
  let otherLane = (loneLane + 1u) % 3u;
  let lastLane = (loneLane + 2u) % 3u;
  let lone = getDotProductMagnitude(first[loneLane], second[loneLane]);
  var larger = getDotProductMagnitude(first[otherLane], second[otherLane]);
  var smaller = getDotProductMagnitude(first[lastLane], second[lastLane]);
  if (compareDotMagnitude(larger, smaller) < 0i) {
    let previousLarger = larger;
    larger = smaller;
    smaller = previousLarger;
  }
  let comparison = compareDotMagnitudeWithSum(lone, larger, smaller);
  // Separate the comparisons so the WGSL parser cannot read the angle brackets as a template.
  let opposingTermsDominate = comparison < 0i;
  let loneTermDominates = comparison > 0i;
  return select(opposingTermsDominate, loneTermDominates, loneCode == 2u);
}
`;

/** Exact sign of the sum of three finite float32 products. Inputs are the original IEEE words. */
export const NORMAL_ORIENTATION_DOT_SIGN_WGSL = /* wgsl */ `
${UINT64_WGSL}${NORMAL_ORIENTATION_DOT_SIGN_BODY_WGSL}`;
