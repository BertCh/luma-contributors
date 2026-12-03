// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {SCALED_PLANAR_DISTANCE_WGSL} from '../../analysis-core/kernels/scaled-planar-distance-wgsl';
import {FOREST_EXACT_SQUARED_DISTANCE_WGSL} from '../../analysis-core/kernels/exact-planar-squared-distance-wgsl';

export const FOREST_EDGE_ENDPOINTS_WGSL = /* wgsl */ `
fn getLowerEndpoint(endpointsKey: u32) -> u32 { return endpointsKey >> 16u; }
fn getHigherEndpoint(endpointsKey: u32) -> u32 { return endpointsKey & 0xffffu; }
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
