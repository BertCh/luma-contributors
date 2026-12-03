// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {
  DECODE_ORDERED_KEY_WGSL,
  GET_ORDERED_KEY_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {DRAPE_SETTINGS_WGSL} from './photo-terrain-drape-kernels';
import {FULL_WEIGHT_OVERLAP_CELLS, MINIMUM_OVERLAP_CELLS} from './photo-terrain-drape-parameters';

/** @internal */
export const DRAPE_OVERLAP_WGSL = /* wgsl */ `
${DRAPE_SETTINGS_WGSL}${GET_ORDERED_KEY_WGSL}
override PAIR_INDEX: u32;
`;

/** @internal Pack ordered log-ratio keys, with excluded cells sorting last. */
export const DRAPE_OVERLAP_BODY = /* wgsl */ `
  let first = firstSamplesOffset + 8u * index;
  let second = secondSamplesOffset + 8u * index;
  var keys = vec3u(0xffffffffu);
  if (firstSamples[first + 3u] == 1.0 && secondSamples[second + 3u] == 1.0) {
    let firstColor = vec3f(firstSamples[first], firstSamples[first + 1u], firstSamples[first + 2u]);
    let secondColor = vec3f(secondSamples[second], secondSamples[second + 1u], secondSamples[second + 2u]);
    let lower = vec3f(option(9u));
    let upper = vec3f(option(10u));
    if (all(firstColor >= lower) && all(firstColor <= upper) &&
        all(secondColor >= lower) && all(secondColor <= upper)) {
      let difference = log(firstColor) - log(secondColor);
      keys = vec3u(getOrderedKey(difference.r), getOrderedKey(difference.g), getOrderedKey(difference.b));
    }
  }
  let row = PAIR_INDEX * INVOCATION_COUNT + index;
  redKeys[redKeysOffset + row] = keys.r;
  greenKeys[greenKeysOffset + row] = keys.g;
  blueKeys[blueKeysOffset + row] = keys.b;
  pairKeys[pairKeysOffset + row] = PAIR_INDEX;
`;

/** @internal */
export const DRAPE_MEDIAN_WGSL = /* wgsl */ `
${DECODE_ORDERED_KEY_WGSL}${getBinarySearchWGSL('sortedKeys')}
override CELL_COUNT: u32;
override CHANNEL: u32;
`;

/** @internal Sorted pair runs have equal length, with the sentinel following the valid keys. */
export const DRAPE_MEDIAN_BODY = /* wgsl */ `
  let first = index * CELL_COUNT;
  let end = lowerBoundSortedKeys(first, first + CELL_COUNT, 0xffffffffu);
  let count = end - first;
  var center = 0.0;
  var weight = 0.0;
  if (count >= ${MINIMUM_OVERLAP_CELLS}u) {
    let lower = decodeOrderedKey(sortedKeys[sortedKeysOffset + first + (count - 1u) / 2u]);
    let upper = decodeOrderedKey(sortedKeys[sortedKeysOffset + first + count / 2u]);
    center = 0.5 * (lower + upper);
    weight = min(1.0, f32(count) / f32(${FULL_WEIGHT_OVERLAP_CELLS}u));
  }
  edgeCenters[edgeCentersOffset + 4u * index + CHANNEL] = center;
  if (CHANNEL == 0u) { edgeWeights[edgeWeightsOffset + index] = weight; }
`;

/** @internal Each augmented entry contains one value per RGB system. */
export const DRAPE_MATRIX_WGSL = /* wgsl */ `
override MATRIX_WIDTH: u32;
fn readMatrix(entry: u32) -> vec3f {
  let base = matrixOffset + 4u * entry;
  return vec3f(matrix[base], matrix[base + 1u], matrix[base + 2u]);
}
`;

/** @internal */
export const DRAPE_MATRIX_WRITE_WGSL = /* wgsl */ `
fn writeMatrix(entry: u32, value: vec3f) {
  let base = matrixOffset + 4u * entry;
  matrix[base] = value.r;
  matrix[base + 1u] = value.g;
  matrix[base + 2u] = value.b;
}
`;

/** @internal Rigi's per-channel Huber IRLS update for one weighted median constraint. */
export const DRAPE_ADD_EDGE_WGSL = /* wgsl */ `
${DRAPE_MATRIX_WGSL}${DRAPE_MATRIX_WRITE_WGSL}
override PAIR_INDEX: u32;
override FIRST_FIT_ROW: u32;
override SECOND_FIT_ROW: u32;
override REWEIGHT: u32;
const HUBER_KNEE = 0.1;
fn readSolution(entry: u32) -> vec3f {
  let base = solutionOffset + 4u * entry;
  return vec3f(solution[base], solution[base + 1u], solution[base + 2u]);
}
`;

/** @internal */
export const DRAPE_ADD_EDGE_BODY = /* wgsl */ `
  let baseWeight = edgeWeights[edgeWeightsOffset + PAIR_INDEX];
  if (!(baseWeight > 0.0)) { return; }
  let edge = edgeCentersOffset + 4u * PAIR_INDEX;
  let center = vec3f(edgeCenters[edge], edgeCenters[edge + 1u], edgeCenters[edge + 2u]);
  var weight = vec3f(baseWeight);
  if (REWEIGHT != 0u) {
    let residual = abs(readSolution(FIRST_FIT_ROW) - readSolution(SECOND_FIT_ROW) + center);
    weight *= vec3f(HUBER_KNEE) / max(vec3f(HUBER_KNEE), residual);
  }
  let left = FIRST_FIT_ROW * MATRIX_WIDTH;
  let right = SECOND_FIT_ROW * MATRIX_WIDTH;
  let response = MATRIX_WIDTH - 1u;
  writeMatrix(left + FIRST_FIT_ROW, readMatrix(left + FIRST_FIT_ROW) + weight);
  writeMatrix(right + SECOND_FIT_ROW, readMatrix(right + SECOND_FIT_ROW) + weight);
  writeMatrix(left + SECOND_FIT_ROW, -weight);
  writeMatrix(right + FIRST_FIT_ROW, -weight);
  writeMatrix(left + response, readMatrix(left + response) - weight * center);
  writeMatrix(right + response, readMatrix(right + response) + weight * center);
`;

/** @internal Parallel, out-of-place Gauss–Jordan pivot shared by the three systems. */
export const DRAPE_ELIMINATE_BODY = /* wgsl */ `
  let row = index / MATRIX_WIDTH;
  let column = index % MATRIX_WIDTH;
  let pivotBase = PIVOT * MATRIX_WIDTH;
  let diagonal = readMatrix(pivotBase + PIVOT);
  let destination = nextMatrixOffset + 4u * index;
  if (!(all(diagonal > vec3f(0.0))) || !finiteVector(diagonal)) {
    if (index == 0u) { atomicOr(&summary[summaryOffset], 2u); }
    return;
  }
  let pivotEntry = readMatrix(pivotBase + column) / diagonal;
  var result = pivotEntry;
  if (row != PIVOT) {
    let rowEntry = readMatrix(row * MATRIX_WIDTH + PIVOT);
    result = fma(-rowEntry, pivotEntry, readMatrix(index));
  }
  if (column == PIVOT) { result = vec3f(select(0.0, 1.0, row == PIVOT)); }
  nextMatrix[destination] = result.r;
  nextMatrix[destination + 1u] = result.g;
  nextMatrix[destination + 2u] = result.b;
`;

/** @internal */
export const DRAPE_GAINS_BODY = /* wgsl */ `
  if ((summary[summaryOffset] & 2u) != 0u || !(weightSum[weightSumOffset] > 0.0)) { return; }
  let base = solutionOffset + 4u * FIT_ROW;
  let result = vec3f(solution[base], solution[base + 1u], solution[base + 2u]);
  // Clamp each combined correction as in Rigi, before splitting brightness and chromaticity.
  let corrections = clamp(result, vec3f(-0.69314718056), vec3f(0.69314718056));
  let exposure = (corrections.r + corrections.g + corrections.b) / 3.0;
  exposureGain[exposureGainOffset + OUTPUT_PHOTO] = exp(exposure);
  let chromaticity = exp(corrections - vec3f(exposure));
  let destination = whiteBalanceGainOffset + 3u * OUTPUT_PHOTO;
  whiteBalanceGain[destination] = chromaticity.r;
  whiteBalanceGain[destination + 1u] = chromaticity.g;
  whiteBalanceGain[destination + 2u] = chromaticity.b;
`;
