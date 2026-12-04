// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getExactFloat32ProductWGSL} from '../kernels/exact-float32-product-wgsl';
import {UINT64_WGSL} from '../kernels/uint64-wgsl';
import {GET_ORDERED_KEY_WGSL} from '../kernels/wgsl-common';

/**
 * A coordinate at 2^46 selects the wide route. Below that cutoff each translated
 * cross product has magnitude < 2^95 and a uint32-sized ring sum fits in float32.
 * The cutoff also leaves the ordinary path and its rounding intact.
 */
const RING_WIDE_COORDINATE_BITS = 0x56800000;
/** Number of uint32 words in a full-range shoelace sum. @internal */
export const RING_WIDE_WORD_COUNT = 19;

export const RING_COUNTER_QUARTER_EXTENT = 6;
export const RING_COUNTER_WIDE_FRAME = 7;
export const RING_COUNTER_ORIGIN_ROW = 8;
export const RING_COUNTER_WORDS = 9;

/** Shared predicates for selecting the wide route and measuring its frame extent. @internal */
export const RING_RANGE_WGSL = /* wgsl */ `
const RING_FULL_EXPONENT_BITS: u32 = 0x7f000000u; // 2^127

fn ringCoordinateMagnitude(value: f32) -> u32 {
  return bitcast<u32>(value) & 0x7fffffffu;
}

fn ringNeedsExactPoint(point: vec2f) -> bool {
  return ringNeedsExactWord(bitcast<u32>(point.x)) || ringNeedsExactWord(bitcast<u32>(point.y));
}

fn ringNeedsExactWord(word: u32) -> bool {
  let magnitude = word & 0x7fffffffu;
  return (magnitude != 0u && magnitude < 0x00800000u) ||
    (magnitude >= ${RING_WIDE_COORDINATE_BITS}u && magnitude < 0x7f800000u);
}

fn ringFullExponentPoint(point: vec2f) -> bool {
  return max(ringCoordinateMagnitude(point.x), ringCoordinateMagnitude(point.y)) >= RING_FULL_EXPONENT_BITS;
}

fn ringAxisNeedsScaling(first: f32, second: f32) -> bool {
  let opposite = ((bitcast<u32>(first) ^ bitcast<u32>(second)) >> 31u) != 0u;
  let large = max(ringCoordinateMagnitude(first), ringCoordinateMagnitude(second)) >= RING_FULL_EXPONENT_BITS;
  return opposite && large;
}

fn ringExtentNeedsScaling(first: vec2f, second: vec2f) -> bool {
  return ringAxisNeedsScaling(first.x, second.x) || ringAxisNeedsScaling(first.y, second.y);
}

// Shift the exponent for normal results so the compiler cannot reassociate the subtraction
// before scaling. A tiny component cannot affect the maximum on this route.
fn ringQuarterCoordinate(value: f32) -> f32 {
  if (ringCoordinateMagnitude(value) < 0x01800000u) { return value * 0.25; }
  return bitcast<f32>(bitcast<u32>(value) - 0x01000000u);
}

fn ringQuarterPoint(point: vec2f) -> vec2f {
  return vec2f(ringQuarterCoordinate(point.x), ringQuarterCoordinate(point.y));
}
`;

/** Numeric ordering of stored coordinates, including subnormals and either sign of zero. @internal */
export const RING_WIDE_ORDER_WGSL = /* wgsl */ `
${GET_ORDERED_KEY_WGSL}
fn ringWideOrderedBits(value: f32) -> u32 {
  if ((bitcast<u32>(value) & 0x7fffffffu) == 0u) { return 0x80000000u; }
  return getOrderedKey(value);
}

fn ringWideCompare(first: f32, second: f32) -> i32 {
  let firstKey = ringWideOrderedBits(first);
  let secondKey = ringWideOrderedBits(second);
  return select(select(0, -1, firstKey < secondKey), 1, firstKey > secondKey);
}

fn ringWidePointsEqual(first: vec2f, second: vec2f) -> bool {
  return ringWideCompare(first.x, second.x) == 0 && ringWideCompare(first.y, second.y) == 0;
}

fn ringWideMinimum(first: f32, second: f32) -> f32 {
  return select(second, first, ringWideCompare(first, second) < 0);
}

fn ringWideMaximum(first: f32, second: f32) -> f32 {
  return select(second, first, ringWideCompare(first, second) > 0);
}

fn ringWideMinimumPoint(first: vec2f, second: vec2f) -> vec2f {
  return vec2f(ringWideMinimum(first.x, second.x), ringWideMinimum(first.y, second.y));
}

fn ringWideMaximumPoint(first: vec2f, second: vec2f) -> vec2f {
  return vec2f(ringWideMaximum(first.x, second.x), ringWideMaximum(first.y, second.y));
}

fn ringWidenSubnormalBound(value: f32, lower: bool) -> f32 {
  let magnitude = bitcast<u32>(value) & 0x7fffffffu;
  if (magnitude == 0u || magnitude >= 0x00800000u) { return value; }
  let negative = (bitcast<u32>(value) >> 31u) != 0u;
  if (lower) { return bitcast<f32>(select(0u, 0x80800000u, negative)); }
  return bitcast<f32>(select(0x00800000u, 0u, negative));
}
`;

/**
 * Ring-specific sums of products of two finite binary32 coordinates. Each coordinate is an
 * integer significand times 2^-149 or a higher power of two. The least product bit is 2^-298,
 * and a product occupies at most 554 bits in those units. Two products per edge and fewer
 * than 2^32 edges need at most 587 magnitude bits. Nineteen words leave room for the sign.
 * @internal
 */
export const RING_WIDE_ARITHMETIC_WGSL = /* wgsl */ `
${RING_WIDE_ORDER_WGSL}
${UINT64_WGSL}
${getExactFloat32ProductWGSL(RING_WIDE_WORD_COUNT)}
const RING_WIDE_WORDS: u32 = ${RING_WIDE_WORD_COUNT}u;
alias RingWideSum = array<u32, ${RING_WIDE_WORD_COUNT}>;

fn ringWideSign(sum: ptr<function, RingWideSum>) -> i32 {
  if (((*sum)[RING_WIDE_WORDS - 1u] >> 31u) != 0u) { return -1; }
  for (var word = 0u; word < RING_WIDE_WORDS; word++) {
    if ((*sum)[word] != 0u) { return 1; }
  }
  return 0;
}

fn ringWideAddProduct(sum: ptr<function, RingWideSum>, first: u32, second: u32, subtract: bool) {
  addExactFloat32Product(sum, first, second, 1u, subtract);
}

fn ringWideAddEdge(sum: ptr<function, RingWideSum>, first: vec2f, second: vec2f, subtract: bool) {
  ringWideAddProduct(sum, bitcast<u32>(first.x), bitcast<u32>(second.y), subtract);
  ringWideAddProduct(sum, bitcast<u32>(first.y), bitcast<u32>(second.x), !subtract);
}

fn ringWideAddOrientation(sum: ptr<function, RingWideSum>, first: vec2f, vertex: vec2f, last: vec2f) {
  ringWideAddEdge(sum, first, vertex, false);
  ringWideAddEdge(sum, vertex, last, false);
  ringWideAddEdge(sum, last, first, false);
}

fn ringWideCross(first: vec2f, second: vec2f, third: vec2f, fourth: vec2f) -> i32 {
  var sum: RingWideSum;
  // cross(second - first, fourth - third), expanded before subtracting.
  ringWideAddEdge(&sum, second, fourth, false);
  ringWideAddEdge(&sum, second, third, true);
  ringWideAddEdge(&sum, first, fourth, true);
  ringWideAddEdge(&sum, first, third, false);
  return ringWideSign(&sum);
}

fn ringWideDistanceWithin(first: f32, second: f32, toleranceBits: u32) -> bool {
  let order = ringWideCompare(first, second);
  if (order == 0) { return true; }
  if (toleranceBits == 0u) { return false; }
  var difference: RingWideSum;
  let oneBits = 0x3f800000u;
  ringWideAddProduct(&difference, bitcast<u32>(first), oneBits, order < 0);
  ringWideAddProduct(&difference, bitcast<u32>(second), oneBits, order > 0);
  ringWideAddProduct(&difference, toleranceBits, oneBits, true);
  return ringWideSign(&difference) <= 0;
}
`;

/** Merge and encode the exact ring area. @internal */
export const RING_WIDE_AREA_WGSL = /* wgsl */ `
fn ringWideMerge(sum: ptr<function, RingWideSum>, other: ptr<function, RingWideSum>) {
  var carry = 0u;
  for (var word = 0u; word < RING_WIDE_WORDS; word++) {
    let previous = (*sum)[word];
    let partial = previous + (*other)[word];
    let total = partial + carry;
    (*sum)[word] = total;
    carry = select(0u, 1u, partial < previous || total < partial);
  }
}

fn ringWideMakeMagnitude(sum: ptr<function, RingWideSum>) -> u32 {
  let sign = (*sum)[RING_WIDE_WORDS - 1u] & 0x80000000u;
  if (sign != 0u) {
    var carry = 1u;
    for (var word = 0u; word < RING_WIDE_WORDS; word++) {
      let total = ~(*sum)[word] + carry;
      (*sum)[word] = total;
      carry = select(0u, 1u, total == 0u && carry != 0u);
    }
  }
  return sign;
}

// Converts sum in place to its unsigned magnitude. Returns the signed binary32 area bits and
// a flag when the exact magnitude exceeds FLOAT32_MAX.
fn ringWideArea(sum: ptr<function, RingWideSum>) -> vec2u {
  let sign = ringWideMakeMagnitude(sum);
  var word = RING_WIDE_WORDS;
  loop {
    if (word == 0u) { return vec2u(0u); }
    word--;
    if ((*sum)[word] != 0u) { break; }
  }
  // The sum is twice the area: word zero's least bit has area weight 2^-299.
  let highestBit = word * 32u + u32(firstLeadingBit((*sum)[word]));
  if (highestBit < 173u) { return vec2u(sign | 0x00800000u, 0u); }
  if (highestBit > 426u) { return vec2u(sign | 0x7f7fffffu, 1u); }
  let shift = highestBit - 23u;
  let firstWord = shift / 32u;
  let bit = shift % 32u;
  var significand = (*sum)[firstWord] >> bit;
  if (bit != 0u) { significand |= (*sum)[firstWord + 1u] << (32u - bit); }
  significand &= 0x00ffffffu;
  let halfway = shift - 1u;
  let halfwayWord = halfway / 32u;
  let halfwayMask = 1u << (halfway % 32u);
  let halfwaySet = ((*sum)[halfwayWord] & halfwayMask) != 0u;
  let atMaximum = highestBit == 426u && significand == 0x00ffffffu;
  var sticky = false;
  if (halfwaySet || atMaximum) {
    sticky = ((*sum)[halfwayWord] & (halfwayMask - 1u)) != 0u;
    for (var lowerWord = 0u; lowerWord < halfwayWord; lowerWord++) {
      sticky = sticky || (*sum)[lowerWord] != 0u;
    }
  }
  if (atMaximum && (halfwaySet || sticky)) { return vec2u(sign | 0x7f7fffffu, 1u); }
  significand += select(0u, 1u, halfwaySet && (sticky || (significand & 1u) != 0u));
  // Adding the rounded mantissa allows its carry to increment the exponent.
  let exponent = highestBit - 172u;
  let magnitude = ((exponent - 1u) << 23u) + significand;
  return vec2u(sign | magnitude, 0u);
}
`;
