// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SCALED_PLANAR_DISTANCE_WGSL} from '../../analysis-core/kernels/scaled-planar-distance-wgsl';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';

export const FOREST_EDGE_ENDPOINTS_WGSL = /* wgsl */ `
fn getLowerEndpoint(endpointsKey: u32) -> u32 { return endpointsKey >> 16u; }
fn getHigherEndpoint(endpointsKey: u32) -> u32 { return endpointsKey & 0xffffu; }
`;

/** Float32 bits represent signed integer significands in units of 2^(wordExponent - 149). */
export const FOREST_DYADIC_COORDINATES_WGSL = /* wgsl */ `
fn getWordExponent(bits: u32) -> u32 {
  return max(1u, (bits >> 23u) & 255u) - 1u;
}

fn getWordSignificand(bits: u32) -> u32 {
  return (bits & 0x7fffffu) | select(0u, 0x800000u, (bits & 0x7f800000u) != 0u);
}

`;

export const FOREST_POINT_WORDS_WGSL = /* wgsl */ `
fn getPointWords(point: u32) -> vec2<u32> {
  let word = positionsOffset + 2u * point;
  return vec2<u32>(positions[word], positions[word + 1u]);
}
`;

// 14 little-endian words cover squared distances in units of 2^-300. At ±2^61 the
// two squared coordinate differences sum to at most 2^125, requiring 426 bits.
export const FOREST_EXACT_SQUARED_DISTANCE_WGSL = /* wgsl */ `
${UINT64_WGSL}
${FOREST_DYADIC_COORDINATES_WGSL}
${FOREST_POINT_WORDS_WGSL}
alias ForestSquaredDistance = array<u32, 14>;

fn accumulateForestProduct(
  words: ptr<function, ForestSquaredDistance>, product: vec2<u32>, shift: u32, subtract: bool
) {
  if (all(product == vec2<u32>(0u))) { return; }
  let firstWord = shift / 32u;
  let bit = shift % 32u;
  var low = product.y << bit;
  var high = product.x << bit;
  var spill = 0u;
  if (bit != 0u) {
    high |= product.y >> (32u - bit);
    spill = product.x >> (32u - bit);
  }
  var carry = 0u;
  for (var word = firstWord; word < 14u; word++) {
    let previous = (*words)[word];
    let partial = select(previous + low, previous - low, subtract);
    let result = select(partial + carry, partial - carry, subtract);
    carry = u32(select(partial < previous || result < partial,
      previous < low || partial < carry, subtract));
    (*words)[word] = result;
    low = high;
    high = spill;
    spill = 0u;
    if ((low | high | carry) == 0u) { break; }
  }
}

fn addForestSquaredAxis(words: ptr<function, ForestSquaredDistance>, first: u32, second: u32) {
  if (first == second) { return; }
  let firstSignificand = getWordSignificand(first);
  let secondSignificand = getWordSignificand(second);
  let firstExponent = getWordExponent(first);
  let secondExponent = getWordExponent(second);
  // (first - second)^2 = first^2 + second^2 - 2 * first * second.
  accumulateForestProduct(words, multiplyUint32Wide(firstSignificand, firstSignificand),
    2u * firstExponent + 2u, false);
  accumulateForestProduct(words, multiplyUint32Wide(secondSignificand, secondSignificand),
    2u * secondExponent + 2u, false);
  accumulateForestProduct(words, multiplyUint32Wide(firstSignificand, secondSignificand),
    firstExponent + secondExponent + 3u, ((first ^ second) & 0x80000000u) == 0u);
}

fn getForestSquaredDistance(first: vec2<u32>, second: vec2<u32>) -> ForestSquaredDistance {
  var squared: ForestSquaredDistance;
  addForestSquaredAxis(&squared, first.x, second.x);
  addForestSquaredAxis(&squared, first.y, second.y);
  return squared;
}

fn compareForestSquaredDistances(
  first: ptr<function, ForestSquaredDistance>, second: ptr<function, ForestSquaredDistance>
) -> i32 {
  for (var remaining = 14u; remaining > 0u; remaining--) {
    let word = remaining - 1u;
    if ((*first)[word] != (*second)[word]) {
      return select(-1i, 1i, (*first)[word] > (*second)[word]);
    }
  }
  return 0i;
}
`;

// Use the scaled length as an estimate, then round exactly by comparing squared midpoints.
export const FOREST_POINT_DISTANCE_WGSL = /* wgsl */ `
${FOREST_EXACT_SQUARED_DISTANCE_WGSL}
${SCALED_PLANAR_DISTANCE_WGSL}

fn getCoordinateValue(bits: u32) -> PlanarDistanceValue {
  let significand = f32(getWordSignificand(bits));
  let signedSignificand = select(significand, -significand, (bits & 0x80000000u) != 0u);
  return getPlanarDistanceValue(signedSignificand, i32(getWordExponent(bits)) - 149i);
}

fn estimatePointDistanceKey(firstWords: vec2<u32>, secondWords: vec2<u32>) -> u32 {
  let delta = PlanarDistanceVector(
    addPlanarDistanceValues(getCoordinateValue(firstWords.x), negatePlanarDistanceValue(getCoordinateValue(secondWords.x))),
    addPlanarDistanceValues(getCoordinateValue(firstWords.y), negatePlanarDistanceValue(getCoordinateValue(secondWords.y)))
  );
  let distanceValue = getPlanarDistanceVectorLength(delta);
  if (distanceValue.significand == 0.0) { return 0u; }
  if (distanceValue.exponent < -125i) {
    return u32(round(ldexp(distanceValue.significand, distanceValue.exponent + 149i)));
  }
  return bitcast<u32>(convertPlanarDistanceValue(distanceValue));
}

fn compareSquaredMidpoint(squared: ptr<function, ForestSquaredDistance>, lower: u32) -> i32 {
  // The float32 above lower is one ULP away, including across binade boundaries and at zero.
  let significand = 2u * getWordSignificand(lower) + 1u;
  var midpointSquared: ForestSquaredDistance;
  accumulateForestProduct(&midpointSquared, multiplyUint32Wide(significand, significand),
    2u * getWordExponent(lower), false);
  return compareForestSquaredDistances(squared, &midpointSquared);
}

fn getPointDistanceKey(first: u32, second: u32) -> u32 {
  let firstWords = getPointWords(first);
  let secondWords = getPointWords(second);
  if (all(firstWords == secondWords)) { return 0u; }
  var key = estimatePointDistanceKey(firstWords, secondWords);
  var squared = getForestSquaredDistance(firstWords, secondWords);
  while (key > 0u) {
    let comparison = compareSquaredMidpoint(&squared, key - 1u);
    if (comparison > 0i || (comparison == 0i && (key & 1u) == 0u)) { break; }
    key--;
  }
  loop {
    let comparison = compareSquaredMidpoint(&squared, key);
    if (comparison < 0i || (comparison == 0i && (key & 1u) == 0u)) { break; }
    key++;
  }
  return key;
}
`;

/** Finite nonnegative float32 keys, with both signed zero encodings mapped to zero. */
export const FOREST_DISTANCE_KEY_WGSL = /* wgsl */ `
fn getDistanceKey(bits: u32) -> u32 {
  return select(bits, 0u, bits == 0x80000000u);
}
`;
