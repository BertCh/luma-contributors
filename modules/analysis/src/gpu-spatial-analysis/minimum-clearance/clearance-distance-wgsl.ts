// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {EXACT_ORIENTATION_WGSL} from '../../analysis-core/kernels/exact-orientation-wgsl';
import {SCALED_PLANAR_DISTANCE_WGSL} from '../../analysis-core/kernels/scaled-planar-distance-wgsl';

/** Squared-distance comparisons for the segment and multipart vertex probes. @internal */
export const CLEARANCE_DISTANCE_WGSL = /* wgsl */ `
${SCALED_PLANAR_DISTANCE_WGSL}
struct ClearanceSquare {
  band: i32,
  value: f32,
}
const CLEARANCE_ZERO_BAND: i32 = -2147483647;
const CLEARANCE_MISSING_BAND: i32 = 2147483647;
const CLEARANCE_FLOAT32_MINIMUM_NORMAL: f32 = 1.1754943508222875e-38;
// Ordinary squares retain their original f32 value in band zero. Outside the normal f32 range
// store the exponent and significand separately so neither the square nor its order is lost.
fn clearanceOrdinarySquare(value: f32) -> ClearanceSquare {
  if (value == 0.0) { return ClearanceSquare(CLEARANCE_ZERO_BAND, 0.0); }
  return ClearanceSquare(0, value);
}
fn clearanceScaledSquare(value: PlanarDistanceValue) -> ClearanceSquare {
  if (value.significand == 0.0) { return ClearanceSquare(CLEARANCE_ZERO_BAND, 0.0); }
  if (value.exponent < -125 || value.exponent > 128) {
    return ClearanceSquare(value.exponent, value.significand);
  }
  return ClearanceSquare(0, convertPlanarDistanceValue(value));
}
fn clearanceSquareBefore(first: ClearanceSquare, second: ClearanceSquare) -> bool {
  return first.band < second.band || (first.band == second.band && first.value < second.value);
}
fn clearanceSquareEqual(first: ClearanceSquare, second: ClearanceSquare) -> bool {
  return first.band == second.band && first.value == second.value;
}
fn clearanceSquareRoot(square: ClearanceSquare) -> f32 {
  if (square.band == 0 || square.band == CLEARANCE_ZERO_BAND) { return sqrt(square.value); }
  if (square.band == CLEARANCE_MISSING_BAND) {
    return bitcast<f32>(0x7f800000u | (bitcast<u32>(square.value) & 0u));
  }
  // Make the square's exponent even, then restore position units after taking the root.
  let odd = square.band & 1;
  let distance = getPlanarDistanceValue(sqrt(square.value * f32(1 + odd)), (square.band - odd) / 2);
  if (distance.exponent < -125 && distance.exponent >= -149) {
    return ldexp(ldexp(distance.significand, -125), distance.exponent + 125);
  }
  return convertPlanarDistanceValue(distance);
}
fn clearanceMagnitude(value: vec2f) -> f32 {
  return max(abs(value.x), abs(value.y));
}
fn clearanceCanSubtract(first: vec2f, second: vec2f) -> bool {
  // Differences of two values with magnitude at most 2^126 are finite.
  return max(clearanceMagnitude(first), clearanceMagnitude(second)) <= 8.507059173023462e37;
}
fn clearanceCanSquare(magnitude: f32) -> bool {
  // In [2^-63, 2^63), at least one square is normal and the sum of two stays finite.
  return magnitude >= 1.0842021724855044e-19 && magnitude < 9.223372036854776e18;
}
fn clearancePointSquare(first: vec2f, second: vec2f) -> ClearanceSquare {
  if (clearanceCanSubtract(first, second)) {
    let delta = first - second;
    if (clearanceCanSquare(clearanceMagnitude(delta))) {
      return clearanceOrdinarySquare(dot(delta, delta));
    }
    if (all(first == second)) { return ClearanceSquare(CLEARANCE_ZERO_BAND, 0.0); }
  }
  let delta = getPlanarDistanceVector(first, second);
  return clearanceScaledSquare(dotPlanarDistanceVectors(delta, delta));
}
fn clearanceBoxSquare(point: vec2f, minimum: vec2f, maximum: vec2f) -> ClearanceSquare {
  if (any(minimum > maximum)) { return ClearanceSquare(CLEARANCE_MISSING_BAND, 0.0); }
  return clearancePointSquare(point, clamp(point, minimum, maximum));
}
`;

/** Exact determinant of packed endpoints, kept in the scaled distance representation. @internal */
export const CLEARANCE_SEGMENT_SIDE_WGSL = /* wgsl */ `
${EXACT_ORIENTATION_WGSL}

// A product of two finite f32 values is a multiple of 2^-298 and below 2^256.
// Eighteen words allow the six signed products to accumulate without overflow.
const CLEARANCE_SIDE_WORDS = 18u;
fn accumulateClearanceSide(words: ptr<function, array<u32, 18>>, product: vec2u, shift: u32) {
  let firstWord = shift / 32u;
  let bit = shift % 32u;
  var middle = product.y << bit;
  var high = 0u;
  if (bit != 0u) {
    middle |= product.x >> (32u - bit);
    high = product.y >> (32u - bit);
  }
  var carry = 0u;
  for (var word = firstWord; word < CLEARANCE_SIDE_WORDS; word++) {
    var addend = 0u;
    switch (word - firstWord) {
      case 0u: { addend = product.x << bit; }
      case 1u: { addend = middle; }
      case 2u: { addend = high; }
      default: {}
    }
    let previous = (*words)[word];
    let partial = previous + addend;
    let sum = partial + carry;
    carry = select(0u, 1u, partial < previous || sum < partial);
    (*words)[word] = sum;
    if (word - firstWord >= 2u && carry == 0u) { break; }
  }
}

fn getClearanceSegmentSide(start: vec2f, end: vec2f, point: vec2f) -> PlanarDistanceValue {
  // Expand cross(end - start, point - start) before subtraction can discard endpoint bits.
  let left = array<u32, 6>(bitcast<u32>(start.x), bitcast<u32>(start.y) ^ 0x80000000u,
    bitcast<u32>(end.x), bitcast<u32>(end.y) ^ 0x80000000u,
    bitcast<u32>(point.x), bitcast<u32>(point.y) ^ 0x80000000u);
  let right = array<u32, 6>(bitcast<u32>(end.y), bitcast<u32>(end.x),
    bitcast<u32>(point.y), bitcast<u32>(point.x), bitcast<u32>(start.y), bitcast<u32>(start.x));
  var positive: array<u32, 18>;
  var negative: array<u32, 18>;
  for (var term = 0u; term < 6u; term++) {
    let leftExponent = (left[term] >> 23u) & 255u;
    let rightExponent = (right[term] >> 23u) & 255u;
    let leftSignificand = (left[term] & 0x7fffffu) | select(0u, 0x800000u, leftExponent > 0u);
    let rightSignificand = (right[term] & 0x7fffffu) | select(0u, 0x800000u, rightExponent > 0u);
    if (leftSignificand == 0u || rightSignificand == 0u) { continue; }
    let product = multiply24(leftSignificand, rightSignificand);
    let shift = max(leftExponent, 1u) + max(rightExponent, 1u) - 2u;
    if (((left[term] ^ right[term]) >> 31u) != 0u) {
      accumulateClearanceSide(&negative, product, shift);
    } else {
      accumulateClearanceSide(&positive, product, shift);
    }
  }
  var negativeResult = false;
  for (var word = CLEARANCE_SIDE_WORDS; word > 0u; word--) {
    if (positive[word - 1u] != negative[word - 1u]) {
      negativeResult = positive[word - 1u] < negative[word - 1u];
      break;
    }
  }

  var borrow = 0u;
  var leadingWord = 0u;
  var precedingWord = 0u;
  var lowerWord = 0u;
  var highest = 0u;
  var lowestBit = 0u;
  for (var word = 0u; word < CLEARANCE_SIDE_WORDS; word++) {
    let larger = select(positive[word], negative[word], negativeResult);
    let smaller = select(negative[word], positive[word], negativeResult);
    let difference = larger - smaller - borrow;
    borrow = select(0u, 1u, larger < smaller || (larger == smaller && borrow != 0u));
    if (difference != 0u) {
      if (leadingWord == 0u) { lowestBit = 32u * word + countTrailingZeros(difference); }
      highest = word;
      leadingWord = difference;
      lowerWord = precedingWord;
    }
    precedingWord = difference;
  }
  if (leadingWord == 0u) { return PlanarDistanceValue(0.0, 0); }

  let highestBit = 31u - countLeadingZeros(leadingWord);
  let leadingBit = 32u * highest + highestBit;
  var significand = 0u;
  if (highestBit >= 23u) {
    significand = leadingWord >> (highestBit - 23u);
  } else {
    significand = (leadingWord << (23u - highestBit)) | (lowerWord >> (9u + highestBit));
  }
  if (leadingBit >= 24u) {
    let roundBit = leadingBit - 24u;
    var roundUp = false;
    if (highestBit >= 24u) {
      roundUp = ((leadingWord >> (highestBit - 24u)) & 1u) != 0u;
    } else {
      roundUp = ((lowerWord >> (highestBit + 8u)) & 1u) != 0u;
    }
    if (roundUp && (lowestBit < roundBit || (significand & 1u) != 0u)) { significand += 1u; }
  }
  return getPlanarDistanceValue(select(f32(significand), -f32(significand), negativeResult),
    i32(leadingBit) - 321i);
}
`;
