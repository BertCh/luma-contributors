// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';

export const DISPLACEMENT_COORDINATE_WGSL = /* wgsl */ `
const DISPLACEMENT_SIGN_BIT: u32 = 0x80000000u;
const DISPLACEMENT_MAGNITUDE_BITS: u32 = 0x7fffffffu;

fn equalDisplacementCoordinateBits(first: u32, second: u32) -> bool {
  return first == second || ((first | second) & DISPLACEMENT_MAGNITUDE_BITS) == 0u;
}

fn equalDisplacementPositions(first: vec2f, second: vec2f) -> bool {
  let firstBits = bitcast<vec2u>(first);
  let secondBits = bitcast<vec2u>(second);
  return equalDisplacementCoordinateBits(firstBits.x, secondBits.x)
    && equalDisplacementCoordinateBits(firstBits.y, secondBits.y);
}
`;

/**
 * Squared-distance comparison for the represented coordinates. A float32 filter decides clear
 * cases. Near equality, each signed product of coordinate significands is accumulated exactly
 * in units of 2^-298 (the square of the smallest subnormal). Admitted coordinates including
 * displaced positions have magnitude < 2^51, so 26 base-65536 digits cover the full range.
 */
export const DISPLACEMENT_DISTANCE_COMPARISON_WGSL = /* wgsl */ `
${UINT64_WGSL}
${DISPLACEMENT_COORDINATE_WGSL}
const DISPLACEMENT_DISTANCE_DIGITS: u32 = 26u;

fn addDisplacementProduct(
  digits: ptr<function, array<i32, DISPLACEMENT_DISTANCE_DIGITS>>,
  firstBits: u32,
  secondBits: u32,
  sign: i32,
  doublingShift: u32
) {
  let firstExponent = (firstBits & DISPLACEMENT_MAGNITUDE_BITS) >> 23u;
  let secondExponent = (secondBits & DISPLACEMENT_MAGNITUDE_BITS) >> 23u;
  let firstSignificand = (firstBits & 0x7fffffu) | select(0u, 0x800000u, firstExponent != 0u);
  let secondSignificand = (secondBits & 0x7fffffu) | select(0u, 0x800000u, secondExponent != 0u);
  if (firstSignificand == 0u || secondSignificand == 0u) { return; }

  // Each operand is its significand times 2^(max(1, biasedExponent) - 150).
  let shift = max(1u, firstExponent) + max(1u, secondExponent) - 2u + doublingShift;
  let digit = shift / 16u;
  let product = shiftLeftUint64(multiplyUint32Wide(firstSignificand, secondSignificand), shift % 16u);
  let productSign = select(sign, -sign, ((firstBits ^ secondBits) & DISPLACEMENT_SIGN_BIT) != 0u);
  // Defer carry until all terms are added. Even 12 full terms fit in i32 in each digit.
  (*digits)[digit] += productSign * i32(product.y & 0xffffu);
  (*digits)[digit + 1u] += productSign * i32(product.y >> 16u);
  (*digits)[digit + 2u] += productSign * i32(product.x & 0xffffu);
  (*digits)[digit + 3u] += productSign * i32(product.x >> 16u);
}

fn addDisplacementAxisSquare(
  digits: ptr<function, array<i32, DISPLACEMENT_DISTANCE_DIGITS>>,
  first: f32,
  second: f32,
  sign: i32
) {
  let firstBits = bitcast<u32>(first);
  let secondBits = bitcast<u32>(second);
  if (equalDisplacementCoordinateBits(firstBits, secondBits)) { return; }
  // (first - second)^2 = first^2 + second^2 - 2 * first * second.
  addDisplacementProduct(digits, firstBits, firstBits, sign, 0u);
  addDisplacementProduct(digits, secondBits, secondBits, sign, 0u);
  addDisplacementProduct(digits, firstBits, secondBits, -sign, 1u);
}

fn addDisplacementDistanceSquare(
  digits: ptr<function, array<i32, DISPLACEMENT_DISTANCE_DIGITS>>,
  first: vec2f,
  second: vec2f,
  sign: i32
) {
  addDisplacementAxisSquare(digits, first.x, second.x, sign);
  addDisplacementAxisSquare(digits, first.y, second.y, sign);
}

fn compareDisplacementDistances(
  first: vec2f,
  second: vec2f,
  referenceFirst: vec2f,
  referenceSecond: vec2f
) -> i32 {
  let delta = first - second;
  let referenceDelta = referenceFirst - referenceSecond;
  let squared = dot(delta, delta);
  let referenceSquared = dot(referenceDelta, referenceDelta);
  let difference = squared - referenceSquared;
  // Cover the rounding in two subtractions, squared components, addition and the final
  // difference, plus any flushed subnormal intermediates.
  let bound = max(squared, referenceSquared) * 3.814697265625e-6 + 1e-35;
  if (abs(difference) > bound) { return select(-1i, 1i, difference > 0.0); }

  var digits: array<i32, DISPLACEMENT_DISTANCE_DIGITS>;
  addDisplacementDistanceSquare(&digits, first, second, 1i);
  addDisplacementDistanceSquare(&digits, referenceFirst, referenceSecond, -1i);
  var carry = 0i;
  var nonzero = 0u;
  for (var digit = 0u; digit < DISPLACEMENT_DISTANCE_DIGITS; digit++) {
    let value = digits[digit] + carry;
    nonzero |= bitcast<u32>(value) & 0xffffu;
    carry = value >> 16u;
  }
  if (carry < 0i) { return -1i; }
  return select(0i, 1i, carry > 0i || nonzero != 0u);
}

fn compareDisplacementToRadius(first: vec2f, second: vec2f, radius: f32) -> i32 {
  return compareDisplacementDistances(first, second, vec2f(radius, 0.0), vec2f(0.0));
}
`;

export const DISPLACEMENT_SEPARATION_SHORTFALL_WGSL = /* wgsl */ `
fn getDisplacementSeparationShortfall(
  first: vec2f,
  second: vec2f,
  separation: f32,
  approximateDistance: f32
) -> f32 {
  let approximateShortfall = separation - approximateDistance;
  if (approximateShortfall > separation * 3.814697265625e-6) { return approximateShortfall; }

  // The exact conflict flag guarantees a positive difference. Subtract the squares before
  // converting to float, then divide by separation + distance to recover the shortfall.
  var digits: array<i32, DISPLACEMENT_DISTANCE_DIGITS>;
  let separationBits = bitcast<u32>(separation);
  addDisplacementProduct(&digits, separationBits, separationBits, 1i, 0u);
  addDisplacementDistanceSquare(&digits, first, second, -1i);
  // Scale both terms by the same power of two. The extra digit of range keeps ldexp
  // from flushing the leading word of a normal-sized shortfall.
  let separationExponent = i32(separationBits >> 23u) - 127i;
  let scaleExponent = 16i - separationExponent;
  var carry = 0i;
  var scaledDifference = 0.0;
  for (var digit = 0u; digit < DISPLACEMENT_DISTANCE_DIGITS; digit++) {
    let value = digits[digit] + carry;
    let word = bitcast<u32>(value) & 0xffffu;
    if (word != 0u) {
      scaledDifference += ldexp(f32(word), i32(digit) * 16i - 298i + scaleExponent);
    }
    carry = value >> 16u;
  }
  return scaledDifference / ldexp(separation + approximateDistance, scaleExponent);
}
`;
