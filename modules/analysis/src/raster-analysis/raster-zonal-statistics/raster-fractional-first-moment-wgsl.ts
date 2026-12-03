// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';

/**
 * Exact first moment of the accepted, already calibrated and weighted float32 records.
 * A float32 is an integer significand shifted by at most 253 bits in units of 2^-149.
 * A product therefore uses at most 554 bits in units of 2^-298. Summing at most 65536
 * products adds at most 16 bits. Eighteen words also leave room for the optional anchor
 * term and for doubling the remainder during rounding.
 * The weight sum uses the same word layout with units of 2^-149. Dividing the two thus
 * gives the mean in units of 2^-149, including for a subnormal result.
 * @internal
 */
export const RASTER_FRACTIONAL_FIRST_MOMENT_WGSL = /* wgsl */ `
${UINT64_WGSL}
alias FractionalMomentWords = array<u32, 18>;

fn fractionalMomentSignificand(bits: u32, exponent: u32) -> u32 {
  return (bits & 0x007fffffu) | select(0u, 0x00800000u, exponent != 0u);
}

fn addFractionalMomentWords(words: ptr<function, FractionalMomentWords>, term: vec2<u32>, shift: u32) {
  let firstWord = shift / 32u;
  let shiftInWord = shift % 32u;
  let shifted = shiftLeftUint64(term, shiftInWord);
  var highestWord = 0u;
  if (shiftInWord != 0u) { highestWord = term.x >> (32u - shiftInWord); }
  var carry = 0u;
  for (var word = firstWord; word < 18u; word++) {
    var addend = 0u;
    switch (word - firstWord) {
      case 0u: { addend = shifted.y; }
      case 1u: { addend = shifted.x; }
      case 2u: { addend = highestWord; }
      default: {}
    }
    if (word - firstWord > 2u && carry == 0u) { break; }
    let partial = (*words)[word] + addend;
    let total = partial + carry;
    carry = u32(partial < addend || total < partial);
    (*words)[word] = total;
  }
}

fn fractionalMomentWordAtShift(
  words: ptr<function, FractionalMomentWords>, word: u32, shift: u32
) -> u32 {
  let offset = shift / 32u;
  if (word < offset) { return 0u; }
  let sourceWord = word - offset;
  let shiftInWord = shift % 32u;
  var result = (*words)[sourceWord] << shiftInWord;
  if (sourceWord > 0u && shiftInWord != 0u) {
    result |= (*words)[sourceWord - 1u] >> (32u - shiftInWord);
  }
  return result;
}

fn compareFractionalMomentWords(
  first: ptr<function, FractionalMomentWords>, firstShift: u32,
  second: ptr<function, FractionalMomentWords>, secondShift: u32
) -> i32 {
  for (var word = 17i; word >= 0i; word--) {
    let left = fractionalMomentWordAtShift(first, u32(word), firstShift);
    let right = fractionalMomentWordAtShift(second, u32(word), secondShift);
    if (left != right) { return select(-1i, 1i, left > right); }
  }
  return 0i;
}

// The caller has compared the magnitudes and guarantees the result is nonnegative.
fn subtractFractionalMomentWords(
  first: ptr<function, FractionalMomentWords>,
  second: ptr<function, FractionalMomentWords>, shift: u32
) {
  var borrow = 0u;
  for (var word = shift / 32u; word < 18u; word++) {
    let left = (*first)[word];
    let right = fractionalMomentWordAtShift(second, word, shift);
    let partial = left - right;
    (*first)[word] = partial - borrow;
    borrow = u32(left < right || partial < borrow);
  }
}

fn highestFractionalMomentBit(words: ptr<function, FractionalMomentWords>) -> i32 {
  for (var word = 17i; word >= 0i; word--) {
    let value = (*words)[word];
    if (value != 0u) { return word * 32i + i32(firstLeadingBit(value)); }
  }
  return -1i;
}

fn divideFractionalFirstMoment(
  numerator: ptr<function, FractionalMomentWords>,
  denominator: ptr<function, FractionalMomentWords>, signBits: u32
) -> u32 {
  var leading = highestFractionalMomentBit(numerator) - highestFractionalMomentBit(denominator);
  if (leading >= 0i && compareFractionalMomentWords(numerator, 0u, denominator, u32(leading)) < 0i) {
    leading--;
  }
  // Keep at most 24 quotient bits and retain the full remainder for round-to-nearest-even.
  let discarded = max(0i, leading - 23i);
  var significand = 0u;
  for (var bit = leading; bit >= discarded; bit--) {
    if (compareFractionalMomentWords(numerator, 0u, denominator, u32(bit)) >= 0i) {
      subtractFractionalMomentWords(numerator, denominator, u32(bit));
      significand |= 1u << u32(bit - discarded);
    }
  }
  let halfway = compareFractionalMomentWords(numerator, 1u, denominator, u32(discarded));
  if (halfway > 0i || (halfway == 0i && (significand & 1u) != 0u)) { significand++; }
  // A normal significand's high bit supplies the extra biased-exponent unit. A carry
  // from rounding advances that exponent, including the transition out of subnormals.
  let magnitudeBits = (u32(discarded) << 23u) + significand;
  return signBits | min(magnitudeBits, 0x7f800000u);
}

fn roundSignedFractionalFirstMoment(
  positive: ptr<function, FractionalMomentWords>, negative: ptr<function, FractionalMomentWords>,
  denominator: ptr<function, FractionalMomentWords>
) -> u32 {
  let order = compareFractionalMomentWords(positive, 0u, negative, 0u);
  if (order == 0i) { return 0u; }
  var magnitude: FractionalMomentWords;
  for (var word = 0u; word < 18u; word++) {
    magnitude[word] = select((*positive)[word], (*negative)[word], order < 0i);
  }
  if (order < 0i) {
    subtractFractionalMomentWords(&magnitude, positive, 0u);
    return divideFractionalFirstMoment(&magnitude, denominator, 0x80000000u);
  }
  subtractFractionalMomentWords(&magnitude, negative, 0u);
  return divideFractionalFirstMoment(&magnitude, denominator, 0u);
}

// Multiply the weight limbs by a single float32 anchor. Each 32 x 24-bit product fits
// the same three-word shifted addition as an observation product.
fn addFractionalMomentAnchor(
  words: ptr<function, FractionalMomentWords>,
  weights: ptr<function, FractionalMomentWords>, anchorBits: u32
) {
  let exponent = (anchorBits & 0x7fffffffu) >> 23u;
  let significand = fractionalMomentSignificand(anchorBits, exponent);
  let shift = max(1u, exponent) - 1u;
  for (var word = 0u; word < 18u; word++) {
    let weightLimb = (*weights)[word];
    if (weightLimb != 0u) {
      addFractionalMomentWords(words, multiplyUint32Wide(significand, weightLimb), shift + word * 32u);
    }
  }
}
`;
