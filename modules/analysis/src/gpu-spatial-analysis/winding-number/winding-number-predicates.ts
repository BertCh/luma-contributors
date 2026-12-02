// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {EXACT_ORIENTATION_WGSL} from '../../analysis-core/kernels/exact-orientation-wgsl';

/** Original-coordinate predicates for winding's ambiguous angle and boundary cases. */
export const WINDING_PREDICATES_WGSL = /* wgsl */ `
${EXACT_ORIENTATION_WGSL}

// A float32 coordinate is a significand of up to 24 bits times a power of two in [-149, 104].
// The homogeneous determinant has at most 24 triple products. Its smallest possible bit is
// 2^-447 and each sign's sum is below 2^389. Twenty-seven words cover the entire finite range.
const WINDING_DETERMINANT_BASE_EXPONENT: i32 = -447;

fn windingSignificand(bits: u32) -> u32 {
  return (bits & 0x7fffffu) | select(0u, 0x800000u, (bits & 0x7f800000u) != 0u);
}

fn windingUnbiasedExponent(bits: u32) -> i32 {
  return i32((bits >> 23u) & 0xffu) - 127;
}

fn windingCoordinateExponent(bits: u32) -> i32 {
  return max(-126, windingUnbiasedExponent(bits)) - 23;
}

fn windingTripleProduct(first: u32, second: u32, third: u32) -> vec3u {
  let firstProduct = multiply24(first, second);
  // Two 24-bit digits, multiplied by the third significand using the shared exact product.
  let lower = multiply24(firstProduct.x & 0xffffffu, third);
  let upper = multiply24(((firstProduct.x >> 24u) & 0xffu) | (firstProduct.y << 8u), third);
  let middleDigit = (((lower.x >> 24u) & 0xffu) | (lower.y << 8u)) + (upper.x & 0xffffffu);
  let highDigit = (((upper.x >> 24u) & 0xffu) | (upper.y << 8u)) + (middleDigit >> 24u);
  return vec3u((lower.x & 0xffffffu) | (middleDigit << 24u),
    ((middleDigit & 0xffffffu) >> 8u) | (highDigit << 16u), highDigit >> 16u);
}

fn windingAddProduct(words: ptr<function, array<u32, 27>>, product: vec3u, shift: u32) {
  let firstWord = shift / 32u;
  let offset = shift % 32u;
  let low = product.x << offset;
  var middle = product.y << offset;
  var high = product.z << offset;
  var spill = 0u;
  if (offset != 0u) {
    let remaining = 32u - offset;
    let spillMask = (1u << offset) - 1u;
    middle |= (product.x >> remaining) & spillMask;
    high |= (product.y >> remaining) & spillMask;
    spill = (product.z >> remaining) & spillMask;
  }
  var carry = 0u;
  for (var slot = firstWord; slot < 27u; slot++) {
    let relative = slot - firstWord;
    var addend = 0u;
    if (relative == 0u) { addend = low; }
    else if (relative == 1u) { addend = middle; }
    else if (relative == 2u) { addend = high; }
    else if (relative == 3u) { addend = spill; }
    else if (carry == 0u) { break; }
    let previous = (*words)[slot];
    let partial = previous + addend;
    let total = partial + carry;
    carry = select(0u, 1u, partial < previous || total < partial);
    (*words)[slot] = total;
  }
}

// Return a signed significand in [1, 2) in magnitude as bits and the leading bit index.
// A zero significand means exact coplanarity. Expand on the homogeneous column before any
// coordinate differences are rounded: det(a-q,b-q,c-q) = det(a,b,c) - det(q,b,c) -
// det(q,c,a) - det(q,a,b).
fn windingExactDeterminant(first: vec3f, second: vec3f, third: vec3f, queryPoint: vec3f) -> vec2u {
  var points = array<vec3u, 4>(bitcast<vec3u>(first), bitcast<vec3u>(second),
    bitcast<vec3u>(third), bitcast<vec3u>(queryPoint));
  var positive: array<u32, 27>;
  var negative: array<u32, 27>;
  for (var omitted = 0u; omitted < 4u; omitted++) {
    let left = points[select(0u, 1u, omitted == 0u)];
    let middle = points[select(1u, 2u, omitted <= 1u)];
    let right = points[select(2u, 3u, omitted <= 2u)];
    for (var term = 0u; term < 6u; term++) {
      let axis = term % 3u;
      let nextAxis = (axis + 1u) % 3u;
      let lastAxis = (axis + 2u) % 3u;
      let oddPermutation = term >= 3u;
      let leftBits = left[axis];
      let middleBits = middle[select(nextAxis, lastAxis, oddPermutation)];
      let rightBits = right[select(lastAxis, nextAxis, oddPermutation)];
      let leftSignificand = windingSignificand(leftBits);
      let middleSignificand = windingSignificand(middleBits);
      let rightSignificand = windingSignificand(rightBits);
      if (leftSignificand == 0u || middleSignificand == 0u || rightSignificand == 0u) { continue; }
      let exponent = windingCoordinateExponent(leftBits) + windingCoordinateExponent(middleBits) +
        windingCoordinateExponent(rightBits);
      let shift = u32(exponent - WINDING_DETERMINANT_BASE_EXPONENT);
      let product = windingTripleProduct(leftSignificand, middleSignificand, rightSignificand);
      let invertTerm = oddPermutation != ((omitted & 1u) == 0u);
      let negativeCoordinates = ((leftBits ^ middleBits ^ rightBits) >> 31u) != 0u;
      if (negativeCoordinates != invertTerm) {
        windingAddProduct(&negative, product, shift);
      } else {
        windingAddProduct(&positive, product, shift);
      }
    }
  }

  var signBit = 0u;
  for (var slot = 27u; slot > 0u; slot--) {
    let larger = positive[slot - 1u];
    let smaller = negative[slot - 1u];
    if (larger != smaller) {
      signBit = select(0u, 0x80000000u, larger < smaller);
      break;
    }
  }

  var borrow = 0u;
  var highestWord = 0u;
  var highestSlot = 0u;
  var precedingWord = 0u;
  var lowerWord = 0u;
  for (var slot = 0u; slot < 27u; slot++) {
    let larger = select(positive[slot], negative[slot], signBit != 0u);
    let smaller = select(negative[slot], positive[slot], signBit != 0u);
    let difference = larger - smaller - borrow;
    borrow = select(0u, 1u, larger < smaller || (larger == smaller && borrow != 0u));
    if (difference != 0u) {
      highestWord = difference;
      highestSlot = slot;
      lowerWord = precedingWord;
    }
    precedingWord = difference;
  }
  if (highestWord == 0u) { return vec2u(0u); }

  let highestBit = 31u - countLeadingZeros(highestWord);
  var leadingBits = 0u;
  if (highestBit >= 23u) {
    leadingBits = highestWord >> (highestBit - 23u);
  } else {
    let fractionalBits = 23u - highestBit;
    let lowerMask = (1u << fractionalBits) - 1u;
    leadingBits = (highestWord << fractionalBits) | ((lowerWord >> (32u - fractionalBits)) & lowerMask);
  }
  let leadingBit = highestSlot * 32u + highestBit;
  return vec2u(signBit | 0x3f800000u | (leadingBits & 0x7fffffu), leadingBit);
}

fn windingOrientation2D(first: vec2f, second: vec2f, third: vec2f) -> i32 {
  // The homogeneous form also covers coordinates beyond the shared 2D predicate's
  // product-exponent span. Its significand products use the shared exact multiply24.
  let exact = windingExactDeterminant(vec3f(first, 1.0), vec3f(second, 1.0),
    vec3f(third, 1.0), vec3f(0.0));
  return i32(sign(bitcast<f32>(exact.x)));
}
`;
