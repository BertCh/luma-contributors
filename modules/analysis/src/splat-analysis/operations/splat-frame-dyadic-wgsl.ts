// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';

/** Fixed-width arithmetic for a frame's cancellation-sensitive decisions. @internal */
export const SPLAT_FRAME_DYADIC_WGSL = /* wgsl */ `
${UINT64_WGSL}

struct FrameFloatParts {
  mantissa: u32,
  exponent: i32,
  negative: u32,
}
fn getFrameFloatParts(value: f32) -> FrameFloatParts {
  let word = bitcast<u32>(value);
  let exponent = (word >> 23u) & 255u;
  return FrameFloatParts((word & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u),
    i32(max(1u, exponent)) - 150, word >> 31u);
}

// Most-significant word first, with 7 high bits reserved for sign and sums of up to five terms.
// Products of up to four f32 inputs have at most 96 significant bits. Alignment discards bits
// only when they are more than 120 places below the largest term, relative to the sum's scale.
struct FrameDyadic {
  words: vec4u,
  exponent: i32,
  negative: u32,
}
const FRAME_DYADIC_ZERO = FrameDyadic(vec4u(0u), -2048, 0u);
fn shiftFrameWordsLeft(words: vec4u, bits: u32) -> vec4u {
  if (bits >= 128u) { return vec4u(0u); }
  if (bits >= 64u) { return vec4u(shiftLeftUint64(words.zw, bits - 64u), vec2u(0u)); }
  return vec4u(shiftLeftUint64(words.xy, bits) | shiftRightUint64(words.zw, 64u - bits),
    shiftLeftUint64(words.zw, bits));
}
fn shiftFrameWordsRight(words: vec4u, bits: u32) -> vec4u {
  if (bits >= 128u) { return vec4u(0u); }
  if (bits >= 64u) { return vec4u(vec2u(0u), shiftRightUint64(words.xy, bits - 64u)); }
  return vec4u(shiftRightUint64(words.xy, bits),
    shiftRightUint64(words.zw, bits) | shiftLeftUint64(words.xy, 64u - bits));
}
fn addFrameWords(left: vec4u, right: vec4u) -> vec4u {
  let low = addUint64(left.zw, right.zw);
  let carry = select(0u, 1u, isLessUint64(low, left.zw));
  return vec4u(addUint64(addUint64(left.xy, right.xy), vec2u(0u, carry)), low);
}
fn negateFrameWords(words: vec4u) -> vec4u {
  return addFrameWords(~words, vec4u(0u, 0u, 0u, 1u));
}
fn getFrameLeadingBit(words: vec4u) -> i32 {
  if (words.x != 0u) { return 96 + i32(firstLeadingBit(words.x)); }
  if (words.y != 0u) { return 64 + i32(firstLeadingBit(words.y)); }
  if (words.z != 0u) { return 32 + i32(firstLeadingBit(words.z)); }
  if (words.w != 0u) { return i32(firstLeadingBit(words.w)); }
  return -1;
}
fn normalizeFrameWords(words: vec4u, exponent: i32, negative: u32) -> FrameDyadic {
  let leading = getFrameLeadingBit(words);
  if (leading < 0) { return FRAME_DYADIC_ZERO; }
  let shift = 120 - leading;
  if (shift < 0) {
    return FrameDyadic(shiftFrameWordsRight(words, u32(-shift)), exponent - shift, negative);
  }
  return FrameDyadic(shiftFrameWordsLeft(words, u32(shift)), exponent - shift, negative);
}
fn getFrameProduct(first: f32, second: f32) -> FrameDyadic {
  let left = getFrameFloatParts(first);
  let right = getFrameFloatParts(second);
  let words = vec4u(vec2u(0u), multiplyUint32Wide(left.mantissa, right.mantissa));
  return normalizeFrameWords(words, left.exponent + right.exponent, left.negative ^ right.negative);
}
fn multiplyFrameWordPairs(left: vec2u, right: vec2u) -> vec4u {
  let low = multiplyUint32Wide(left.y, right.y);
  let middleLeft = multiplyUint32Wide(left.x, right.y);
  let middleRight = multiplyUint32Wide(left.y, right.x);
  let high = multiplyUint32Wide(left.x, right.x);
  return addFrameWords(vec4u(high, low),
    addFrameWords(vec4u(0u, middleLeft, 0u), vec4u(0u, middleRight, 0u)));
}
fn getFrameScaledProduct(first: f32, second: f32, scaleSquared: vec2u, exponent: i32) -> FrameDyadic {
  let left = getFrameFloatParts(first);
  let right = getFrameFloatParts(second);
  let product = multiplyUint32Wide(left.mantissa, right.mantissa);
  return normalizeFrameWords(multiplyFrameWordPairs(product, scaleSquared),
    left.exponent + right.exponent + exponent, left.negative ^ right.negative);
}

fn isLessFrameWords(left: vec4u, right: vec4u) -> bool {
  let order = compareUint64(left.xy, right.xy);
  if (order != 0) { return order < 0; }
  return isLessUint64(left.zw, right.zw);
}
struct FrameWideProduct {
  high: vec4u,
  low: vec4u,
}
fn addFrameMiddleTerm(product: FrameWideProduct, middle: vec4u) -> FrameWideProduct {
  let low = addFrameWords(product.low, vec4u(middle.zw, vec2u(0u)));
  let carry = select(0u, 1u, isLessFrameWords(low, product.low));
  let high = addFrameWords(product.high, vec4u(0u, 0u, middle.xy));
  return FrameWideProduct(addFrameWords(high, vec4u(0u, 0u, 0u, carry)), low);
}
fn getFrameWideProduct(left: vec4u, right: vec4u) -> FrameWideProduct {
  let outer = FrameWideProduct(multiplyFrameWordPairs(left.xy, right.xy), multiplyFrameWordPairs(left.zw, right.zw));
  let partial = addFrameMiddleTerm(outer, multiplyFrameWordPairs(left.xy, right.zw));
  return addFrameMiddleTerm(partial, multiplyFrameWordPairs(left.zw, right.xy));
}
fn shiftFrameWideProductOnce(product: FrameWideProduct) -> FrameWideProduct {
  let carry = vec4u(0u, 0u, 0u, product.low.x >> 31u);
  return FrameWideProduct(shiftFrameWordsLeft(product.high, 1u) | carry, shiftFrameWordsLeft(product.low, 1u));
}
// Both products are nonzero and their factors begin at bit 120. Product leading
// bits are therefore 240 or 241, so equal-magnitude exponents need at most one shift.
fn frameSquareExceedsProduct(square: FrameDyadic, first: FrameDyadic, second: FrameDyadic) -> bool {
  var left = getFrameWideProduct(square.words, square.words);
  var right = getFrameWideProduct(first.words, second.words);
  let leftLeading = getFrameLeadingBit(left.high);
  let rightLeading = getFrameLeadingBit(right.high);
  let leftExponent = 2 * square.exponent + leftLeading;
  let rightExponent = first.exponent + second.exponent + rightLeading;
  if (leftExponent != rightExponent) { return leftExponent > rightExponent; }
  if (leftLeading < rightLeading) { left = shiftFrameWideProductOnce(left); }
  if (rightLeading < leftLeading) { right = shiftFrameWideProductOnce(right); }
  if (any(left.high != right.high)) { return isLessFrameWords(right.high, left.high); }
  return isLessFrameWords(right.low, left.low);
}

fn alignFrameTerm(term: FrameDyadic, exponent: i32) -> vec4u {
  let words = shiftFrameWordsRight(term.words, u32(exponent - term.exponent));
  if (term.negative != 0u) { return negateFrameWords(words); }
  return words;
}
fn sumFrameTerms(first: FrameDyadic, second: FrameDyadic, third: FrameDyadic,
    fourth: FrameDyadic, fifth: FrameDyadic) -> FrameDyadic {
  let exponent = max(max(first.exponent, second.exponent), max(max(third.exponent, fourth.exponent), fifth.exponent));
  let words = addFrameWords(
    addFrameWords(alignFrameTerm(first, exponent), alignFrameTerm(second, exponent)),
    addFrameWords(addFrameWords(alignFrameTerm(third, exponent), alignFrameTerm(fourth, exponent)), alignFrameTerm(fifth, exponent))
  );
  if ((words.x & 0x80000000u) != 0u) { return normalizeFrameWords(negateFrameWords(words), exponent, 1u); }
  return normalizeFrameWords(words, exponent, 0u);
}

// Convert only after cancellation. Round the leading 24 bits to nearest even.
fn getFrameDyadicFraction(value: FrameDyadic) -> f32 {
  let leading = value.words.x >> 1u;
  let increment = (value.words.x & 1u) != 0u && ((leading & 1u) != 0u || any(value.words.yzw != vec3u(0u)));
  let mantissa = ldexp(f32(leading + select(0u, 1u, increment)), -24);
  return select(mantissa, -mantissa, value.negative != 0u);
}
fn getFrameDyadicValue(value: FrameDyadic) -> f32 {
  if (value.words.x == 0u) { return 0.0; }
  return ldexp(getFrameDyadicFraction(value), value.exponent + 121);
}
fn getFrameAlignedFraction(value: FrameDyadic, exponent: i32) -> f32 {
  let shift = value.exponent - exponent;
  if (value.words.x == 0u || shift < -126) { return 0.0; }
  return ldexp(getFrameDyadicFraction(value), shift);
}
`;
