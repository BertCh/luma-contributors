// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';

export const RADIATION_WEIGHT_VALIDITY_WGSL = /* wgsl */ `
fn isRadiationWeightValid(bits: u32) -> bool {
  return bits < 0x7f800000u || bits == 0x80000000u;
}
`;

export const RADIATION_DISTANCE_KEYS_WGSL = /* wgsl */ `
// Nonnegative float32 distances sort in unsigned bit order. Canonicalize either zero.
// NaNs sort after even infinity, so they never enter another destination's prefix.
const RADIATION_UNKNOWN_DISTANCE: u32 = 0xfffffffeu;
const RADIATION_SELF_DISTANCE: u32 = 0xffffffffu;
`;

export const RADIATION_MERGE_DECLARATIONS_WGSL = /* wgsl */ `
override ZONE_COUNT: u32;
override RUN_WIDTH: u32;
${getBinarySearchWGSL('sortedDistances')}
`;

export const RADIATION_MERGE_BODY_WGSL = /* wgsl */ `
  let rowStart = index - index % ZONE_COUNT;
  let rank = index - rowStart;
  let pairStart = rowStart + (rank / (2u * RUN_WIDTH)) * (2u * RUN_WIDTH);
  let rightStart = min(pairStart + RUN_WIDTH, rowStart + ZONE_COUNT);
  let pairEnd = min(pairStart + 2u * RUN_WIDTH, rowStart + ZONE_COUNT);
  let key = sortedDistances[sortedDistancesOffset + index];
  var mergedIndex: u32;
  // A left item inserts before equal right keys; a right item inserts after equal left keys.
  // Each output rank is unique, even when all keys are equal or the last run is short.
  if (index < rightStart) {
    mergedIndex = index + lowerBoundSortedDistances(rightStart, pairEnd, key) - rightStart;
  } else {
    mergedIndex = index - rightStart + upperBoundSortedDistances(pairStart, rightStart, key);
  }
  mergedDistances[mergedDistancesOffset + mergedIndex] = key;
  mergedDestinations[mergedDestinationsOffset + mergedIndex] =
    sortedDestinations[sortedDestinationsOffset + index];
`;

// Each scratch row stores two f32 words: a significand in [0.5, 1) and an exactly represented
// binary exponent. Zero has both words zero. A prefix can exceed float32 range even though
// its eventual contribution to the flow is finite.
export const RADIATION_POPULATION_WGSL = /* wgsl */ `
fn getRadiationPopulation(bits: u32) -> vec2<f32> {
  if (bits == 0u || bits >= 0x7f800000u) { return vec2<f32>(0.0); }
  let biasedExponent = bits >> 23u;
  if (biasedExponent == 0u) {
    // Normalize the encoded subnormal via integer bits before doing float arithmetic.
    let leading = i32(firstLeadingBit(bits));
    return vec2<f32>(ldexp(f32(bits), -leading - 1), f32(leading - 148));
  }
  return vec2<f32>(bitcast<f32>((bits & 0x7fffffu) | 0x3f000000u), f32(biasedExponent) - 126.0);
}

fn addRadiationPopulations(first: vec2<f32>, second: vec2<f32>) -> vec2<f32> {
  if (first.x == 0.0) { return second; }
  if (second.x == 0.0) { return first; }
  let large = select(first, second, first.y < second.y);
  let small = select(second, first, first.y < second.y);
  let shift = i32(small.y - large.y);
  // A smaller term beyond this exponent difference cannot change the rounded significand.
  if (shift < -25) { return large; }
  let parts = frexp(large.x + ldexp(small.x, shift));
  return vec2<f32>(parts.fract, large.y + f32(parts.exp));
}
`;

export const RADIATION_PREFIX_BODY_WGSL = /* wgsl */ `
  let rank = index % ZONE_COUNT;
  let currentWord = previousPrefixOffset + index * 2u;
  var population = vec2<f32>(previousPrefix[currentWord], previousPrefix[currentWord + 1u]);
  // Shifted reads stay inside their origin row. Previous and next prefixes never alias.
  if (rank >= PREFIX_STRIDE) {
    let earlierWord = currentWord - PREFIX_STRIDE * 2u;
    population = addRadiationPopulations(
      vec2<f32>(previousPrefix[earlierWord], previousPrefix[earlierWord + 1u]), population);
  }
  let nextWord = nextPrefixOffset + index * 2u;
  nextPrefix[nextWord] = population.x;
  nextPrefix[nextWord + 1u] = population.y;
`;

export const RADIATION_FLOW_DECLARATIONS_WGSL = /* wgsl */ `
override ZONE_COUNT: u32;
override FIRST_ORIGIN: u32;
override FINITE_SIZE: u32;
${RADIATION_WEIGHT_VALIDITY_WGSL}
${RADIATION_DISTANCE_KEYS_WGSL}
${RADIATION_POPULATION_WGSL}
${getBinarySearchWGSL('sortedDistances')}

fn getPopulationPrefix(rank: u32) -> vec2<f32> {
  let word = populationPrefixOffset + rank * 2u;
  return vec2<f32>(populationPrefix[word], populationPrefix[word + 1u]);
}

fn packRadiationFlow(significand: f32, exponent: i32) -> u32 {
  if (exponent < -149) { return 0u; }
  let fraction = bitcast<u32>(significand) & 0x7fffffu;
  if (exponent >= -125) { return (u32(exponent + 126) << 23u) | fraction; }
  // Round explicitly to retain subnormal flow words on devices that flush arithmetic to zero.
  let integerSignificand = fraction | 0x800000u;
  let shift = u32(-125 - exponent);
  let result = integerSignificand >> shift;
  let halfway = 1u << (shift - 1u);
  let remainder = integerSignificand & ((1u << shift) - 1u);
  return result + u32(remainder > halfway || (remainder == halfway && (result & 1u) != 0u));
}
`;

export const RADIATION_FLOW_BODY_WGSL = /* wgsl */ `
  let rowStart = index - index % ZONE_COUNT;
  let origin = FIRST_ORIGIN + index / ZONE_COUNT;
  let destination = sortedDestinations[sortedDestinationsOffset + index];
  let outputIndex = flowsOffset + origin * ZONE_COUNT + destination;
  if (origin == destination) {
    flows[outputIndex] = 0u;
    return;
  }
  let outflowBits = outflows[outflowsOffset + origin];
  if (invalidGlobal[invalidGlobalOffset] != 0u || !isRadiationWeightValid(outflowBits)) {
    flows[outputIndex] = 0x7fc00000u;
    return;
  }
  let originPopulation = getRadiationPopulation(populations[populationsOffset + origin]);
  let destinationPopulation = getRadiationPopulation(populations[populationsOffset + destination]);
  let outflow = getRadiationPopulation(outflowBits);
  if (originPopulation.x == 0.0 || destinationPopulation.x == 0.0 || outflow.x == 0.0) {
    flows[outputIndex] = 0u;
    return;
  }
  let key = sortedDistances[sortedDistancesOffset + index];
  var between = vec2<f32>(0.0);
  if (key != RADIATION_UNKNOWN_DISTANCE && index > rowStart) {
    var firstEqual = index;
    if (sortedDistances[sortedDistancesOffset + index - 1u] == key) {
      firstEqual = lowerBoundSortedDistances(rowStart, index, key);
    }
    // Inclusive prefix at the last strictly nearer destination. A tie shares one prefix.
    if (firstEqual > rowStart) { between = getPopulationPrefix(firstEqual - 1u); }
  }
  let first = addRadiationPopulations(originPopulation, between);
  let second = addRadiationPopulations(first, destinationPopulation);
  var significand = outflow.x * (originPopulation.x * destinationPopulation.x) / (first.x * second.x);
  var exponent = outflow.y + originPopulation.y + destinationPopulation.y - first.y - second.y;
  if (FINITE_SIZE != 0u) {
    // The origin was sorted last and contributes zero to its prefix. No total-minus-origin.
    let outside = getPopulationPrefix(rowStart + ZONE_COUNT - 1u);
    let total = addRadiationPopulations(originPopulation, outside);
    significand *= total.x / outside.x;
    exponent += total.y - outside.y;
  }
  let normalized = frexp(significand);
  let flowExponent = i32(exponent) + normalized.exp;
  // Each destination's expected flow is mathematically bounded by its origin's outflow.
  // Clamp a rounded overshoot before packing, including at the top of the float32 range.
  if (flowExponent > i32(outflow.y) ||
      (flowExponent == i32(outflow.y) && normalized.fract >= outflow.x)) {
    flows[outputIndex] = outflowBits;
  } else {
    flows[outputIndex] = packRadiationFlow(normalized.fract, flowExponent);
  }
`;
