// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SCALED_PLANAR_DISTANCE_WGSL} from '../../analysis-core/kernels/scaled-planar-distance-wgsl';

/** 272 bits in units of 2^-149 cover 262144 masses up to 2^100, with room for differences. */
export const ALLOCATION_MASS_DIGIT_COUNT = 34;
/** Bounded shards limit contention when many points choose the same facility. */
const ALLOCATION_MASS_SHARD_COUNT = 16;
export const ALLOCATION_MASS_WORDS_PER_GROUP =
  ALLOCATION_MASS_DIGIT_COUNT * ALLOCATION_MASS_SHARD_COUNT;

/**
 * Exact unsigned dyadic mass arithmetic. Each base-256 digit is stored in a u32; this leaves
 * enough headroom to add every row into a single digit without overflow. Carries are resolved
 * after reduction. The scale is fixed by binary32, so every admissible mass contributes exactly,
 * independently of the other terms, the point order or the facility partition.
 */
export const ALLOCATION_MASS_WGSL = /* wgsl */ `
${SCALED_PLANAR_DISTANCE_WGSL}
const MASS_DIGIT_COUNT: u32 = ${ALLOCATION_MASS_DIGIT_COUNT}u;
const MASS_SHARD_COUNT: u32 = ${ALLOCATION_MASS_SHARD_COUNT}u;
const MASS_DIGITS_PER_GROUP: u32 = ${ALLOCATION_MASS_WORDS_PER_GROUP}u;
const MASS_DIGIT_MASK: u32 = 0xffu;
const FLOAT_FRACTION_MASK: u32 = 0x7fffffu;
const FLOAT_IMPLICIT_BIT: u32 = 0x800000u;
const FLOAT_EXPONENT_MASK: u32 = 0xffu;
const MASS_BALANCE_DENOMINATOR: u32 = 50000u;
alias AllocationMass = array<u32, MASS_DIGIT_COUNT>;

fn getAllocationMassShift(bits: u32) -> u32 {
  return max((bits >> 23u) & FLOAT_EXPONENT_MASK, 1u) - 1u;
}

fn getAllocationSignificand(bits: u32) -> u32 {
  let implicitBit = select(0u, FLOAT_IMPLICIT_BIT, (bits & 0x7f800000u) != 0u);
  return (bits & FLOAT_FRACTION_MASK) | implicitBit;
}

fn getAllocationMass(bits: u32) -> AllocationMass {
  var mass: AllocationMass;
  let shift = getAllocationMassShift(bits);
  let firstDigit = shift / 8u;
  let packedDigits = getAllocationSignificand(bits) << (shift % 8u);
  for (var digit = 0u; digit < 4u; digit++) {
    mass[firstDigit + digit] = (packedDigits >> (digit * 8u)) & MASS_DIGIT_MASK;
  }
  return mass;
}

fn addAllocationMass(first: AllocationMass, second: AllocationMass) -> AllocationMass {
  var result: AllocationMass;
  var carry = 0u;
  for (var digit = 0u; digit < MASS_DIGIT_COUNT; digit++) {
    let sum = first[digit] + second[digit] + carry;
    result[digit] = sum & MASS_DIGIT_MASK;
    carry = sum >> 8u;
  }
  return result;
}

fn compareAllocationMass(first: AllocationMass, second: AllocationMass) -> i32 {
  for (var remaining = MASS_DIGIT_COUNT; remaining > 0u; remaining--) {
    let digit = remaining - 1u;
    if (first[digit] != second[digit]) {
      return select(-1, 1, first[digit] > second[digit]);
    }
  }
  return 0;
}

// first must be at least second.
fn subtractAllocationMass(first: AllocationMass, second: AllocationMass) -> AllocationMass {
  var result: AllocationMass;
  var borrow = 0u;
  for (var digit = 0u; digit < MASS_DIGIT_COUNT; digit++) {
    let difference = first[digit] - second[digit] - borrow;
    result[digit] = difference & MASS_DIGIT_MASK;
    borrow = difference >> 31u;
  }
  return result;
}

// floor(mass / 50000) implements the decimal 2e-5 total-balance tolerance exactly.
fn getAllocationBalanceThreshold(mass: AllocationMass) -> AllocationMass {
  var result: AllocationMass;
  var remainder = 0u;
  for (var remaining = MASS_DIGIT_COUNT; remaining > 0u; remaining--) {
    let digit = remaining - 1u;
    let dividend = (remainder << 8u) | mass[digit];
    result[digit] = dividend / MASS_BALANCE_DENOMINATOR;
    remainder = dividend % MASS_BALANCE_DENOMINATOR;
  }
  return result;
}

// floor(mass * tolerance) in mass units. The tolerance is a binary32 value in [0, 1].
// Three extra digits cover its up-to-24-bit integer significand before the right shift.
fn getAllocationErrorThreshold(mass: AllocationMass, toleranceBits: u32) -> AllocationMass {
  var result: AllocationMass;
  let significand = getAllocationSignificand(toleranceBits);
  if (significand == 0u) { return result; }
  const PRODUCT_DIGIT_COUNT: u32 = ${ALLOCATION_MASS_DIGIT_COUNT + 3}u;
  var product: array<u32, PRODUCT_DIGIT_COUNT>;
  var carry = 0u;
  for (var digit = 0u; digit < MASS_DIGIT_COUNT; digit++) {
    let value = mass[digit] * significand + carry;
    product[digit] = value & MASS_DIGIT_MASK;
    carry = value >> 8u;
  }
  for (var digit = 0u; digit < 3u; digit++) {
    product[MASS_DIGIT_COUNT + digit] = (carry >> (digit * 8u)) & MASS_DIGIT_MASK;
  }
  let shift = 149u - getAllocationMassShift(toleranceBits);
  for (var digit = 0u; digit < MASS_DIGIT_COUNT; digit++) {
    let source = digit + shift / 8u;
    if (source >= PRODUCT_DIGIT_COUNT) { break; }
    var pair = product[source];
    if (source + 1u < PRODUCT_DIGIT_COUNT) { pair |= product[source + 1u] << 8u; }
    result[digit] = (pair >> (shift % 8u)) & MASS_DIGIT_MASK;
  }
  return result;
}

fn getAllocationMassDigit(mass: AllocationMass, digit: u32) -> u32 {
  if (digit >= MASS_DIGIT_COUNT) { return 0u; }
  return mass[digit];
}

// Round the exact integer to a 24-bit significand, retaining a separate exponent.
fn scaleAllocationMass(mass: AllocationMass) -> PlanarDistanceValue {
  var remaining = MASS_DIGIT_COUNT;
  while (remaining > 0u) {
    if (mass[remaining - 1u] != 0u) { break; }
    remaining--;
  }
  if (remaining == 0u) { return PlanarDistanceValue(0.0, 0); }
  let highestDigit = remaining - 1u;
  var highestBit = highestDigit * 8u + firstLeadingBit(mass[highestDigit]);
  let shift = max(highestBit, 23u) - 23u;
  let firstDigit = shift / 8u;
  let offset = shift % 8u;
  let window = getAllocationMassDigit(mass, firstDigit) |
    (getAllocationMassDigit(mass, firstDigit + 1u) << 8u) |
    (getAllocationMassDigit(mass, firstDigit + 2u) << 16u) |
    (getAllocationMassDigit(mass, firstDigit + 3u) << 24u);
  var significand = ((window >> offset) & 0xffffffu) << (23u - min(highestBit, 23u));
  if (shift > 0u) {
    let guardBit = shift - 1u;
    let guardDigit = guardBit / 8u;
    let guardMask = 1u << (guardBit % 8u);
    let guard = (mass[guardDigit] & guardMask) != 0u;
    var sticky = (mass[guardDigit] & (guardMask - 1u)) != 0u;
    for (var digit = 0u; digit < guardDigit; digit++) {
      sticky = sticky || mass[digit] != 0u;
    }
    significand += u32(guard && (sticky || (significand & 1u) != 0u));
    if (significand == 0x1000000u) {
      significand >>= 1u;
      highestBit++;
    }
  }
  return PlanarDistanceValue(
    bitcast<f32>(0x3f000000u | (significand & FLOAT_FRACTION_MASK)),
    i32(highestBit) - 148
  );
}

// Encode the result directly to keep subnormals and to saturate overflow to IEEE infinity.
fn encodeAllocationValue(value: PlanarDistanceValue) -> u32 {
  if (value.significand == 0.0) { return 0u; }
  let bits = bitcast<u32>(value.significand);
  let sign = bits & 0x80000000u;
  let biasedExponent = value.exponent + 126;
  if (biasedExponent > 254) { return sign | 0x7f800000u; }
  let fraction = bits & FLOAT_FRACTION_MASK;
  if (biasedExponent > 0) { return sign | (u32(biasedExponent) << 23u) | fraction; }
  let shift = 1 - biasedExponent;
  if (shift > 24) { return sign; }
  let significand = fraction | FLOAT_IMPLICIT_BIT;
  let halfway = 1u << u32(shift - 1);
  let rounded = (significand >> u32(shift)) +
    u32((significand & halfway) != 0u &&
      ((significand & (halfway - 1u)) != 0u || ((significand >> u32(shift)) & 1u) != 0u));
  return sign | rounded;
}

fn decodeAllocationValue(bits: u32) -> PlanarDistanceValue {
  let significand = getAllocationSignificand(bits);
  if (significand == 0u) { return PlanarDistanceValue(0.0, 0); }
  let highestBit = firstLeadingBit(significand);
  let fraction = (significand << (23u - highestBit)) & FLOAT_FRACTION_MASK;
  let signedFraction = bitcast<f32>((bits & 0x80000000u) | 0x3f000000u | fraction);
  return PlanarDistanceValue(signedFraction, i32(getAllocationMassShift(bits) + highestBit) - 148);
}

fn getAllocationErrorBits(error: AllocationMass, capacityBits: u32) -> u32 {
  // Divide by the 24-bit capacity significand with 48 extra fractional bits. Stream only
  // the retained bits, guard and sticky bit instead of rereading a local quotient table.
  const FRACTION_DIGITS: u32 = 6u;
  const QUOTIENT_DIGITS: u32 = MASS_DIGIT_COUNT + FRACTION_DIGITS;
  let denominator = getAllocationSignificand(capacityBits);
  let quotientScale = getAllocationMassShift(capacityBits) + FRACTION_DIGITS * 8u;
  var remainder = 0u;
  var exponentField = 0u;
  var discardedBits = 0u;
  var significand = 0u;
  var guard = false;
  var sticky = false;
  for (var remaining = QUOTIENT_DIGITS; remaining > 0u; remaining--) {
    let digit = remaining - 1u;
    var source = 0u;
    if (digit >= FRACTION_DIGITS) { source = error[digit - FRACTION_DIGITS]; }
    let dividend = (remainder << 8u) | source;
    let divided = dividend / denominator;
    remainder = dividend % denominator;
    let digitBit = digit * 8u;
    if (discardedBits == 0u) {
      if (divided == 0u) { continue; }
      let highestBit = digitBit + firstLeadingBit(divided);
      if (highestBit > quotientScale + 127u) { return 0x7f800000u; }
      // Every nonzero integer quotient has at least 25 bits, so the discard count is positive.
      if (highestBit + 126u >= quotientScale) {
        exponentField = highestBit + 127u - quotientScale;
        discardedBits = highestBit - 23u;
      } else {
        // Subnormals round directly on the 2^-149 grid.
        discardedBits = quotientScale - 149u;
        if (discardedBits > highestBit + 1u) { return 0u; }
      }
    }
    if (digitBit >= discardedBits) {
      significand |= divided << (digitBit - discardedBits);
    } else {
      let lowBitCount = discardedBits - digitBit;
      if (lowBitCount <= 8u) {
        significand |= divided >> lowBitCount;
        let guardMask = 1u << (lowBitCount - 1u);
        guard = (divided & guardMask) != 0u;
        sticky = (divided & (guardMask - 1u)) != 0u;
      } else {
        sticky = sticky || divided != 0u;
      }
    }
  }
  sticky = sticky || remainder != 0u;
  let rounded = significand + u32(guard && (sticky || (significand & 1u) != 0u));
  if (exponentField == 0u) { return rounded; }
  // A rounding carry can advance the exponent, including into infinity.
  return (exponentField << 23u) + rounded - FLOAT_IMPLICIT_BIT;
}
`;

/** Only used by passes binding a sharded mass bin array named massBins. */
export const ALLOCATION_MASS_BINS_WGSL = /* wgsl */ `
fn accumulateAllocationMass(group: u32, point: u32, bits: u32) {
  let shift = getAllocationMassShift(bits);
  let packedDigits = getAllocationSignificand(bits) << (shift % 8u);
  let shard = point % MASS_SHARD_COUNT;
  let first = massBinsOffset + group * MASS_DIGITS_PER_GROUP + shard * MASS_DIGIT_COUNT + shift / 8u;
  for (var digit = 0u; digit < 4u; digit++) {
    let contribution = (packedDigits >> (digit * 8u)) & MASS_DIGIT_MASK;
    if (contribution != 0u) { atomicAdd(&massBins[first + digit], contribution); }
  }
}

fn foldAllocationMass(group: u32) -> AllocationMass {
  var mass: AllocationMass;
  var carry = 0u;
  let first = massBinsOffset + group * MASS_DIGITS_PER_GROUP;
  for (var digit = 0u; digit < MASS_DIGIT_COUNT; digit++) {
    var sum = carry;
    for (var shard = 0u; shard < MASS_SHARD_COUNT; shard++) {
      sum += atomicLoad(&massBins[first + shard * MASS_DIGIT_COUNT + digit]);
    }
    mass[digit] = sum & MASS_DIGIT_MASK;
    carry = sum >> 8u;
  }
  return mass;
}
`;
