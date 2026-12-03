// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GET_NAN_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {getCategoricalPermutationWGSL} from './categorical-permutation-wgsl';

export function getLocalCategoryConfigurationWGSL(
  rowCount: number,
  categoryCount: number,
  permutationCount: number
) {
  const pairCount = (categoryCount * (categoryCount + 1)) / 2;
  // wgsl_reflect can infer f32 when folding a u32 constant expression.
  const stride = 2 * pairCount + 3;
  const edgeCapacity = Math.max(1, (rowCount * (rowCount - 1)) / 2);
  const missingPositions = Array.from({length: rowCount}, () => 'MISSING').join(', ');
  return {
    declarations: /* wgsl */ `
${getCategoricalPermutationWGSL(rowCount, categoryCount)}
${GET_NAN_WGSL}
const PAIR_COUNT: u32 = ${pairCount}u;
const STRIDE: u32 = ${stride}u;

fn getJoinCounts(
  labels: ptr<function, array<u32, ${rowCount}>>,
  edges: ptr<function, array<u32, ${edgeCapacity}>>,
  edgeCount: u32
) -> array<u32, ${pairCount}> {
  var counts: array<u32, ${pairCount}>;
  for (var edge = 0u; edge < edgeCount; edge++) {
    let endpoints = (*edges)[edge];
    let left = (*labels)[endpoints / ROWS];
    let right = (*labels)[endpoints % ROWS];
    let second = max(left, right);
    let pair = second * (second + 1u) / 2u + min(left, right);
    counts[pair]++;
  }
  return counts;
}
fn getChiSquare(
  counts: ptr<function, array<u32, ${pairCount}>>,
  expected: ptr<function, array<f32, ${pairCount}>>
) -> f32 {
  var score = 0.0;
  for (var pair = 0u; pair < PAIR_COUNT; pair++) {
    let mean = (*expected)[pair];
    if (mean > 0.0) {
      let difference = f32((*counts)[pair]) - mean;
      score += difference * difference / mean;
    }
  }
  return score;
}`,
    body: /* wgsl */ `
  let start = stateOffset + index * STRIDE;
  let missing = bitcast<u32>(getNaN());
  for (var pair = 0u; pair < PAIR_COUNT; pair++) {
    state[start + pair] = 0u;
    state[start + PAIR_COUNT + pair] = missing;
  }
  state[start + 2u * PAIR_COUNT] = missing;
  state[start + 2u * PAIR_COUNT + 1u] = missing;
  state[start + 2u * PAIR_COUNT + 2u] = 0u;

  let focal = categories[categoriesOffset + index];
  if (inputState[inputStateOffset] != 0u || focal >= CATEGORIES) { return; }

  // The closed window comprises the focal row and its eligible outgoing neighbors.
  var rows: array<u32, ${rowCount}>;
  var positions = array<u32, ${rowCount}>(${missingPositions});
  var observedLabels: array<u32, ${rowCount}>;
  var categorySizes: array<u32, ${categoryCount}>;
  rows[0] = index;
  positions[index] = 0u;
  observedLabels[0] = focal;
  categorySizes[focal] = 1u;
  var windowCount = 1u;
  let firstSlot = offsets[offsetsOffset + index];
  let lastSlot = offsets[offsetsOffset + index + 1u];
  for (var slot = firstSlot; slot < lastSlot; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    let label = categories[categoriesOffset + neighbor];
    let bits = bitcast<u32>(weights[weightsOffset + slot]);
    if (neighbor != index && label < CATEGORIES && bits > 0u && bits < 0x7f800000u) {
      rows[windowCount] = neighbor;
      positions[neighbor] = windowCount;
      observedLabels[windowCount] = label;
      categorySizes[label]++;
      windowCount++;
    }
  }
  if (windowCount < 2u) { return; }
  var adjacency: array<u32, ${rowCount}>;
  for (var left = 0u; left < windowCount; left++) {
    let row = rows[left];
    let first = offsets[offsetsOffset + row];
    let last = offsets[offsetsOffset + row + 1u];
    for (var slot = first; slot < last; slot++) {
      let right = positions[neighbors[neighborsOffset + slot]];
      let bits = bitcast<u32>(weights[weightsOffset + slot]);
      if (right != MISSING && right != left && bits > 0u && bits < 0x7f800000u) {
        adjacency[min(left, right)] |= 1u << max(left, right);
      }
    }
  }
  var edges: array<u32, ${edgeCapacity}>;
  var edgeCount = 0u;
  for (var left = 0u; left < windowCount; left++) {
    for (var right = left + 1u; right < windowCount; right++) {
      if (((adjacency[left] >> right) & 1u) != 0u) {
        edges[edgeCount] = left * ROWS + right;
        edgeCount++;
      }
    }
  }
  if (edgeCount == 0u) { return; }

  var expected: array<f32, ${pairCount}>;
  for (var second = 0u; second < CATEGORIES; second++) {
    let secondSize = categorySizes[second];
    for (var first = 0u; first <= second; first++) {
      let firstSize = categorySizes[first];
      let arrangements = select(
        2u * firstSize * secondSize,
        secondSize * (max(1u, secondSize) - 1u),
        first == second
      );
      let pair = second * (second + 1u) / 2u + first;
      expected[pair] = f32(edgeCount * arrangements) / f32(windowCount * (windowCount - 1u));
    }
  }

  var observed = getJoinCounts(&observedLabels, &edges, edgeCount);
  let chiSquare = getChiSquare(&observed, &expected);
  // Equal discrepancies can sum the same terms in a different category order.
  // Allow float32 roundoff across the at most 36 nonnegative terms in that comparison.
  let chiThreshold = chiSquare - 4.0e-6 * max(1.0, chiSquare);
  var greater: array<u32, ${pairCount}>;
  var lesser: array<u32, ${pairCount}>;
  var chiGreater = 0u;
  for (var replicate = 1u; replicate <= ${permutationCount}u; replicate++) {
    var permuted = observedLabels;
    shuffleCategories(&permuted, windowCount, 0x80000200u + index, replicate);
    var counts = getJoinCounts(&permuted, &edges, edgeCount);
    chiGreater += select(0u, 1u, getChiSquare(&counts, &expected) >= chiThreshold);
    for (var pair = 0u; pair < PAIR_COUNT; pair++) {
      greater[pair] += select(0u, 1u, counts[pair] >= observed[pair]);
      lesser[pair] += select(0u, 1u, counts[pair] <= observed[pair]);
    }
  }

  let denominator = f32(${permutationCount + 1}u);
  for (var pair = 0u; pair < PAIR_COUNT; pair++) {
    state[start + pair] = observed[pair];
    if (expected[pair] > 0.0) {
      let probability = min(1.0, 2.0 * f32(1u + min(greater[pair], lesser[pair])) / denominator);
      state[start + PAIR_COUNT + pair] = bitcast<u32>(probability);
    }
  }
  state[start + 2u * PAIR_COUNT] = bitcast<u32>(chiSquare);
  state[start + 2u * PAIR_COUNT + 1u] = bitcast<u32>(f32(1u + chiGreater) / denominator);
  state[start + 2u * PAIR_COUNT + 2u] = 1u;`
  };
}
