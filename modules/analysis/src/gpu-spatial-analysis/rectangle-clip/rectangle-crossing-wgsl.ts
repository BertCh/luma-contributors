// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {
  GET_ORDERED_KEY_FROM_BITS_WGSL,
  GET_ZERO_NORMALIZED_ORDERED_KEY_FROM_BITS_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';

/** Exact face predicates and interpolation for ambiguous rectangle crossings. @internal */
export const RECTANGLE_CROSSING_WGSL = /* wgsl */ `
${UINT64_WGSL}
${GET_ORDERED_KEY_FROM_BITS_WGSL}
${GET_ZERO_NORMALIZED_ORDERED_KEY_FROM_BITS_WGSL}
${IS_FINITE_VALUE_WGSL}

const CLIP_SIGN_BIT = 0x80000000u;
// Six signed float32 products, including a half-step for midpoint rounding, in units of 2^-299.
// A product needs at most 507 + 48 bits; six terms and their sign fit in 18 words.
const CLIP_PRODUCT_WORDS = 18u;

fn compareClipCoordinates(first: f32, second: f32) -> i32 {
  let firstKey = getZeroNormalizedOrderedKeyFromBits(bitcast<u32>(first));
  let secondKey = getZeroNormalizedOrderedKeyFromBits(bitcast<u32>(second));
  return i32(firstKey > secondKey) - i32(firstKey < secondKey);
}

fn getClipSignificand(bits: u32, exponent: u32) -> u32 {
  return (bits & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
}

// Coordinates are in (constrained, free) order and sorted by the constrained coordinate.
// The sign of crossing - value is the sign of
// first.y * (second.x - bound) + second.y * (bound - first.x) - value * (second.x - first.x).
// Expand the products so no float subtraction can erase a small bound or a small endpoint.
// With midpoint=true, value is the midpoint between valueWord and the next positive float32.
fn compareRectangleCrossing(
  first: vec2<f32>, second: vec2<f32>, bound: f32, valueWord: u32, midpoint: bool
) -> i32 {
  let firstWords = vec2<u32>(bitcast<u32>(first.x), bitcast<u32>(first.y));
  let secondWords = vec2<u32>(bitcast<u32>(second.x), bitcast<u32>(second.y));
  let boundWord = bitcast<u32>(bound);
  var leftWords = array<u32, 6>(
    firstWords.y, firstWords.y ^ CLIP_SIGN_BIT, secondWords.y, secondWords.y ^ CLIP_SIGN_BIT,
    valueWord, valueWord ^ CLIP_SIGN_BIT
  );
  var rightWords = array<u32, 6>(
    secondWords.x, boundWord, boundWord, firstWords.x, firstWords.x, secondWords.x
  );
  var difference: array<u32, CLIP_PRODUCT_WORDS>;
  for (var term = 0u; term < 6u; term++) {
    let left = leftWords[term];
    let right = rightWords[term];
    let leftExponent = (left >> 23u) & 255u;
    let rightExponent = (right >> 23u) & 255u;
    let halfStep = midpoint && term >= 4u;
    let leftSignificand = getClipSignificand(left, leftExponent);
    let product = multiplyUint32Wide(
      select(leftSignificand, 2u * leftSignificand + 1u, halfStep),
      getClipSignificand(right, rightExponent)
    );
    if (all(product == vec2<u32>(0u))) { continue; }
    let shift = max(leftExponent, 1u) + max(rightExponent, 1u) - 1u - u32(halfStep);
    let firstWord = shift / 32u;
    let offset = shift % 32u;
    let lower = shiftLeftUint64(product, offset);
    let upper = shiftRightUint64(product, 64u - offset);
    let productWords = vec3<u32>(lower.y, lower.x, upper.y);
    let negative = (left ^ right) >> 31u;
    let signMask = 0u - negative;
    var carry = negative;
    for (var word = firstWord; word < CLIP_PRODUCT_WORDS; word++) {
      let relative = word - firstWord;
      if (relative >= 3u && carry == negative) { break; }
      let addend = select(0u, productWords[min(relative, 2u)], relative < 3u) ^ signMask;
      let partial = difference[word] + addend;
      let total = partial + carry;
      carry = u32(partial < addend || total < partial);
      difference[word] = total;
    }
  }
  if ((difference[CLIP_PRODUCT_WORDS - 1u] & CLIP_SIGN_BIT) != 0u) { return -1i; }
  for (var word = 0u; word < CLIP_PRODUCT_WORDS; word++) {
    if (difference[word] != 0u) { return 1i; }
  }
  return 0i;
}

fn getExactRectangleCrossing(start: vec2<f32>, end: vec2<f32>, bound: f32, axis: u32) -> vec2<f32> {
  let startOrdered = select(start, start.yx, axis == 1u);
  let endOrdered = select(end, end.yx, axis == 1u);
  let reversed = compareClipCoordinates(startOrdered.x, endOrdered.x) > 0i;
  let first = select(startOrdered, endOrdered, reversed);
  let second = select(endOrdered, startOrdered, reversed);
  // A true endpoint intersection can copy its free coordinate, including signed zero.
  if (compareClipCoordinates(bound, first.x) == 0i || bitcast<u32>(first.y) == bitcast<u32>(second.y)) {
    return select(vec2<f32>(bound, first.y), vec2<f32>(first.y, bound), axis == 1u);
  }
  if (compareClipCoordinates(bound, second.x) == 0i) {
    return select(vec2<f32>(bound, second.y), vec2<f32>(second.y, bound), axis == 1u);
  }
  let sign = compareRectangleCrossing(first, second, bound, 0u, false);
  let signWord = select(0u, CLIP_SIGN_BIT, sign < 0i);
  let firstMagnitude = vec2<f32>(first.x, bitcast<f32>(bitcast<u32>(first.y) ^ signWord));
  let secondMagnitude = vec2<f32>(second.x, bitcast<f32>(bitcast<u32>(second.y) ^ signWord));
  // Positive finite float32 words are ordered. Search for the floor, then compare the exact
  // midpoint for nearest-even rounding. The free coordinate is between the two endpoint values.
  var lowerWord = 0u;
  var upperWord = max(bitcast<u32>(first.y) & 0x7fffffffu, bitcast<u32>(second.y) & 0x7fffffffu);
  if (sign == 0i) { upperWord = 0u; }
  for (var step = 0u; step < 31u && lowerWord < upperWord; step++) {
    let middle = lowerWord + (upperWord - lowerWord + 1u) / 2u;
    if (compareRectangleCrossing(firstMagnitude, secondMagnitude, bound, middle, false) >= 0i) {
      lowerWord = middle;
    } else {
      upperWord = middle - 1u;
    }
  }
  // A crossing at the largest finite word cannot require rounding up.
  if (lowerWord < 0x7f7fffffu && sign != 0i) {
    let midpointSign = compareRectangleCrossing(firstMagnitude, secondMagnitude, bound, lowerWord, true);
    if (midpointSign > 0i || (midpointSign == 0i && (lowerWord & 1u) != 0u)) {
      lowerWord += 1u;
    }
  }
  let freeCoordinate = bitcast<f32>(lowerWord | signWord);
  return select(vec2<f32>(bound, freeCoordinate), vec2<f32>(freeCoordinate, bound), axis == 1u);
}

fn hasWideClipCoordinates(first: vec2<f32>, second: vec2<f32>) -> bool {
  // Opposite signs at this magnitude can overflow a float32 endpoint difference.
  return any(max(abs(first), abs(second)) >= vec2<f32>(bitcast<f32>(0x7f000000u)));
}

fn isSubnormalClipCoordinate(coordinate: f32) -> bool {
  let magnitude = bitcast<u32>(coordinate) & 0x7fffffffu;
  return magnitude != 0u && magnitude < 0x00800000u;
}

fn hasSubnormalClipPosition(point: vec2<f32>) -> bool {
  return isSubnormalClipCoordinate(point.x) || isSubnormalClipCoordinate(point.y);
}

fn isClipDivisionInRange(difference: f32) -> bool {
  // WGSL specifies f32 division accuracy for divisors with magnitude in [2^-126, 2^126].
  let magnitude = bitcast<u32>(difference) & 0x7fffffffu;
  return magnitude >= 0x00800000u && magnitude <= 0x7e800000u;
}

fn isInteriorClipParameter(parameter: f32) -> bool {
  // A subnormal parameter may already have lost precision or flush before interpolation.
  return parameter >= bitcast<f32>(0x00800000u) && parameter < 1.0;
}

fn losesPolygonCrossingPrecision(
  first: vec2<f32>, second: vec2<f32>, bound: f32, axis: u32, parameter: f32, freeCoordinate: f32
) -> bool {
  let otherAxis = axis ^ 1u;
  let constrainedStart = first[axis];
  let constrainedEnd = second[axis];
  let freeScale = max(abs(first[otherAxis]), abs(second[otherAxis]));
  // Re-evaluate a nonzero face erased in a large subtraction, or a small free coordinate
  // obtained by subtracting values large enough to lose a unit before cancellation.
  let lostBound = bound != 0.0 && abs(bound) <= abs(constrainedStart) * 0.0000002384185791015625 &&
    constrainedStart + parameter * (constrainedEnd - constrainedStart) != bound;
  let cancelledFree = freeScale >= 16777216.0 &&
    abs(freeCoordinate) <= freeScale * 0.0000002384185791015625;
  return lostBound || cancelledFree;
}
`;
