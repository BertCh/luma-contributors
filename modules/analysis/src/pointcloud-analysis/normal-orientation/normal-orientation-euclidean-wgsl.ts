// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {FOREST_EXACT_SQUARED_DISTANCE_WGSL} from '../../analysis-core/kernels/exact-planar-squared-distance-wgsl';
import {NORMAL_ORIENTATION_MAXIMUM_ABSOLUTE_COORDINATE} from './normal-orientation-parameters';

export const NORMAL_ORIENTATION_EUCLIDEAN_DECLARATIONS = /* wgsl */ `
const RADIUS_WORD: u32 = 4u;
`;

export const NORMAL_ORIENTATION_READ_POSITION_WGSL = /* wgsl */ `
fn readPositionWords(row: u32) -> vec3u {
  let start = positionsOffset + 3u * row;
  return vec3u(positions[start], positions[start + 1u], positions[start + 2u]);
}`;

export const NORMAL_ORIENTATION_POSITION_RANGE_WGSL = /* wgsl */ `
fn isUsablePosition(positionWords: vec3u) -> bool {
  let magnitude = positionWords & vec3u(LOW_BITS);
  let maximum = bitcast<u32>(f32(${NORMAL_ORIENTATION_MAXIMUM_ABSOLUTE_COORDINATE.toExponential()}));
  return all(magnitude <= vec3u(maximum));
}`;

// Row-major upper triangle, with unused lower/diagonal slots left at NONE. The slot order is
// lexicographic in (smaller endpoint, larger endpoint), including when a distance ties.
export const NORMAL_ORIENTATION_READ_EUCLIDEAN_ENDPOINTS_WGSL = /* wgsl */ `
fn readEdgeEndpoints(slot: u32) -> vec2u {
  return vec2u(slot / POINT_COUNT, slot % POINT_COUNT);
}`;

export const NORMAL_ORIENTATION_EXACT_DISTANCE_WGSL = /* wgsl */ `
${FOREST_EXACT_SQUARED_DISTANCE_WGSL}

fn getSquaredDistance3D(first: vec3u, second: vec3u) -> ForestSquaredDistance {
  // In units of 2^-300, the sum is below 2^426 and fits the shared 448-bit accumulator.
  var squared: ForestSquaredDistance;
  addForestSquaredAxis(&squared, first.x, second.x);
  addForestSquaredAxis(&squared, first.y, second.y);
  addForestSquaredAxis(&squared, first.z, second.z);
  return squared;
}

fn getRoundedDistanceKey(squared: ptr<function, ForestSquaredDistance>) -> u32 {
  var highestWord = 13u;
  while ((*squared)[highestWord] == 0u) {
    if (highestWord == 0u) { return 0u; }
    highestWord--;
  }
  let highestBit = 32u * highestWord + firstLeadingBit((*squared)[highestWord]);
  // Bit 174 is the smallest normal float32 value in units of 2^-300. Subnormals
  // share its spacing (2^-149, bit 151); normals keep the leading bit and 23 more.
  let exponentBit = max(174u, highestBit);
  let discarded = exponentBit - 23u;
  let firstKeptWord = discarded / 32u;
  let shift = discarded % 32u;
  var significand = (*squared)[firstKeptWord] >> shift;
  if (shift != 0u) {
    significand |= (*squared)[firstKeptWord + 1u] << (32u - shift);
  }
  let halfwayWord = (discarded - 1u) / 32u;
  let halfwayMask = 1u << ((discarded - 1u) % 32u);
  if (((*squared)[halfwayWord] & halfwayMask) != 0u) {
    var sticky = ((*squared)[halfwayWord] & (halfwayMask - 1u)) != 0u;
    for (var word = 0u; word < halfwayWord && !sticky; word++) {
      sticky = (*squared)[word] != 0u;
    }
    significand += u32(sticky || (significand & 1u) != 0u);
  }
  // Addition folds the implicit leading bit and any rounding carry into the exponent.
  return ((exponentBit - 174u) << 23u) + significand;
}
`;

export function getNormalOrientationBuildEuclideanEdgesBody(edgeGuard = ''): string {
  return /* wgsl */ `
edgeWords[edgeWordsOffset + index] = NONE;
${edgeGuard}
let endpoints = readEdgeEndpoints(index);
if (endpoints.x >= endpoints.y) { return; }
let radiusWord = state[stateOffset + RADIUS_WORD];
if (radiusWord == NONE) { return; }
if (all(readAxis(endpoints.x) == vec3f(0.0)) || all(readAxis(endpoints.y) == vec3f(0.0))) { return; }
var squared = getSquaredDistance3D(readPositionWords(endpoints.x), readPositionWords(endpoints.y));
if (radiusWord != 0x7f800000u) {
  var squaredRadius: ForestSquaredDistance;
  addForestSquaredAxis(&squaredRadius, radiusWord, 0u);
  if (compareForestSquaredDistances(&squared, &squaredRadius) > 0i) { return; }
}
let distanceKey = getRoundedDistanceKey(&squared);
let flip = isNormalInputDotNegative(readNormalWords(endpoints.x), readNormalWords(endpoints.y));
edgeWords[edgeWordsOffset + index] = distanceKey | select(0u, FLIP, flip);`;
}
