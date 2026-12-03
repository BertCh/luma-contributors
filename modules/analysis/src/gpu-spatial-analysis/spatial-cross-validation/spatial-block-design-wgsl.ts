// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {PHILOX_PURPOSES, PHILOX_WGSL} from '../../analysis-core/kernels/philox-random';
import {SMALLEST_SYMMETRIC_EIGEN_2_WGSL} from '../../analysis-core/kernels/symmetric-eigen-wgsl';
import {
  GET_NAN_WGSL,
  GET_ORDERED_KEY_WGSL,
  IS_FINITE_BITS_WGSL
} from '../../analysis-core/kernels/wgsl-common';

export function getBalancedBlockDesignWGSL(
  rowCount: number,
  foldCount: number,
  stratumCount: number,
  seed: number,
  quantiles: boolean,
  hasMask: boolean
): {declarations: string; body: string} {
  const declarations = /* wgsl */ `
${IS_FINITE_BITS_WGSL}
${GET_NAN_WGSL}
${PHILOX_WGSL}
const ROW_COUNT = ${rowCount}u;
const FOLD_COUNT = ${foldCount}u;
const STRATUM_COUNT = ${stratumCount}u;
const MISSING = 0xffffffffu;
${
  quantiles
    ? /* wgsl */ `
${GET_ORDERED_KEY_WGSL}
fn responseKey(value: f32) -> u32 {
  return select(getOrderedKey(value), 0x80000000u, (bitcast<u32>(value) & 0x7fffffffu) == 0u);
}`
    : ''
}

fn hasResponse(row: u32) -> bool {
  return isFiniteBits(positions[positionsOffset + 2u * row]) &&
    isFiniteBits(positions[positionsOffset + 2u * row + 1u]) &&
    blocks[blocksOffset + row] != MISSING &&
    ${quantiles ? 'isFiniteBits(response[responseOffset + row])' : 'response[responseOffset + row] < STRATUM_COUNT'}
    ${hasMask ? '&& mask[maskOffset + row] != 0u' : ''};
}`;
  const quantileEdges = quantiles
    ? /* wgsl */ `
var sortedResponse: array<u32, ROW_COUNT>;
var usableCount = 0u;
for (var row = 0u; row < ROW_COUNT; row++) {
  if (!hasResponse(row)) { continue; }
  let value = responseKey(response[responseOffset + row]);
  var insertion = usableCount;
  while (insertion > 0u) {
    if (sortedResponse[insertion - 1u] <= value) { break; }
    sortedResponse[insertion] = sortedResponse[insertion - 1u];
    insertion--;
  }
  sortedResponse[insertion] = value;
  usableCount++;
}
var edges: array<u32, STRATUM_COUNT - 1u>;
if (usableCount > 0u) {
  for (var boundary = 1u; boundary < STRATUM_COUNT; boundary++) {
    let rank = (boundary * usableCount + STRATUM_COUNT - 1u) / STRATUM_COUNT;
    edges[boundary - 1u] = sortedResponse[rank - 1u];
  }
}`
    : '';
  const getStratum = quantiles
    ? /* wgsl */ `
  let value = responseKey(response[responseOffset + row]);
  var stratum = 0u;
  while (stratum + 1u < STRATUM_COUNT) {
    if (value <= edges[stratum]) { break; }
    stratum++;
  }`
    : '  let stratum = response[responseOffset + row];';
  const body = /* wgsl */ `
state[stateOffset] = 0.0;
state[stateOffset + 1u] = 0.0;
state[stateOffset + 2u] = getNaN();
state[stateOffset + 3u] = getNaN();
${quantileEdges}
var representatives: array<u32, ROW_COUNT>;
var blockSizes: array<u32, ROW_COUNT>;
var blockKeys: array<u32, ROW_COUNT>;
var blockHistogram: array<u32, ROW_COUNT * STRATUM_COUNT>;
var stratumTotals: array<u32, STRATUM_COUNT>;
var blockCount = 0u;
for (var row = 0u; row < ROW_COUNT; row++) {
  folds[foldsOffset + row] = MISSING;
  representatives[row] = MISSING;
  if (!hasResponse(row)) { continue; }
  let block = blocks[blocksOffset + row];
  var representative = row;
  for (var previous = 0u; previous < row; previous++) {
    if (representatives[previous] != MISSING && blocks[blocksOffset + previous] == block) {
      representative = representatives[previous];
      break;
    }
  }
  if (representative == row) {
    blockCount++;
    blockKeys[row] = philox4x32(vec4<u32>(block, 0u, 0u, 0u),
      vec2<u32>(${seed}u, ${PHILOX_PURPOSES.spatialCrossValidationBlockOrder.id}u)).x;
  }
${getStratum}
  representatives[row] = representative;
  blockSizes[representative]++;
  blockHistogram[representative * STRATUM_COUNT + stratum]++;
  stratumTotals[stratum]++;
}
state[stateOffset + 1u] = f32(blockCount);
if (blockCount < FOLD_COUNT) { state[stateOffset] = 2.0; return; }

var blockFolds: array<u32, ROW_COUNT>;
var foldLoads: array<u32, FOLD_COUNT>;
var foldHistogram: array<u32, FOLD_COUNT * STRATUM_COUNT>;
for (var assigned = 0u; assigned < blockCount; assigned++) {
  var selected = MISSING;
  var selectedSize = 0u;
  var selectedKey = 0u;
  var selectedBlock = 0u;
  for (var row = 0u; row < ROW_COUNT; row++) {
    let size = blockSizes[row];
    if (size == 0u) { continue; }
    let key = blockKeys[row];
    let block = blocks[blocksOffset + row];
    if (size > selectedSize || (size == selectedSize &&
      (key < selectedKey || (key == selectedKey && block < selectedBlock)))) {
      selected = row;
      selectedSize = size;
      selectedKey = key;
      selectedBlock = block;
    }
  }
  blockSizes[selected] = 0u;
  var destination = assigned;
  if (assigned >= FOLD_COUNT) {
    var best = MISSING;
    var bestLoad = MISSING;
    for (var fold = 0u; fold < FOLD_COUNT; fold++) {
      var cost = 0u;
      for (var stratum = 0u; stratum < STRATUM_COUNT; stratum++) {
        cost += blockHistogram[selected * STRATUM_COUNT + stratum] *
          foldHistogram[fold * STRATUM_COUNT + stratum];
      }
      if (cost < best || (cost == best && foldLoads[fold] < bestLoad)) {
        destination = fold;
        best = cost;
        bestLoad = foldLoads[fold];
      }
    }
  }
  blockFolds[selected] = destination;
  foldLoads[destination] += selectedSize;
  for (var stratum = 0u; stratum < STRATUM_COUNT; stratum++) {
    foldHistogram[destination * STRATUM_COUNT + stratum] +=
      blockHistogram[selected * STRATUM_COUNT + stratum];
  }
}
var squaredImbalance = 0u;
for (var fold = 0u; fold < FOLD_COUNT; fold++) {
  for (var stratum = 0u; stratum < STRATUM_COUNT; stratum++) {
    let difference = i32(FOLD_COUNT * foldHistogram[fold * STRATUM_COUNT + stratum]) -
      i32(stratumTotals[stratum]);
    squaredImbalance += u32(difference * difference);
  }
}
state[stateOffset + 2u] = f32(squaredImbalance);
for (var row = 0u; row < ROW_COUNT; row++) {
  let representative = representatives[row];
  if (representative != MISSING) { folds[foldsOffset + row] = blockFolds[representative]; }
}`;
  return {declarations, body};
}

export function getHierarchicalBlockDesignWGSL(
  rowCount: number,
  foldCount: number,
  cutSizes: readonly number[]
): {declarations: string; body: string} {
  const declarations = /* wgsl */ `
${IS_FINITE_BITS_WGSL}
${SMALLEST_SYMMETRIC_EIGEN_2_WGSL}
const ROW_COUNT = ${rowCount}u;
const FOLD_COUNT = ${foldCount}u;
const CANDIDATE_COUNT = ${cutSizes.length}u;
const CUT_SIZES = array<u32, CANDIDATE_COUNT>(${cutSizes.map(size => `${size}u`).join(', ')});
const MISSING = 0xffffffffu;

fn readPosition(row: u32) -> vec2<f32> {
  return vec2<f32>(positions[positionsOffset + 2u * row], positions[positionsOffset + 2u * row + 1u]);
}

fn scalePosition(position: vec2<f32>, exponent: i32) -> vec2<f32> {
  return vec2<f32>(ldexp(position.x, exponent), ldexp(position.y, exponent));
}`;
  const body = /* wgsl */ `
var origins: array<vec2<f32>, ROW_COUNT>;
var residuals: array<vec2<f32>, ROW_COUNT>;
var owners: array<u32, ROW_COUNT>;
var sizes: array<u32, ROW_COUNT>;
var largestPosition = 0.0;
for (var row = 0u; row < ROW_COUNT; row++) {
  let position = readPosition(row);
  if (!isFiniteBits(position.x) || !isFiniteBits(position.y)) {
    for (var entry = 0u; entry < ROW_COUNT * CANDIDATE_COUNT; entry++) {
      candidates[candidatesOffset + entry] = MISSING;
    }
    return;
  }
  largestPosition = max(largestPosition, max(abs(position.x), abs(position.y)));
}
// Scale the stored coordinates without translating them. Each live cluster then keeps its
// representative coordinate and a residual centroid, so a remote first row cannot erase
// separations among nearby rows.
let positionExponent = min(126, -frexp(largestPosition).exp);
var minimumPosition = scalePosition(readPosition(0u), positionExponent);
var maximumPosition = minimumPosition;
for (var row = 0u; row < ROW_COUNT; row++) {
  origins[row] = scalePosition(readPosition(row), positionExponent);
  minimumPosition = min(minimumPosition, origins[row]);
  maximumPosition = max(maximumPosition, origins[row]);
  owners[row] = row;
  sizes[row] = 1u;
}
let spread = maximumPosition - minimumPosition;
let scatterExponent = min(126, -frexp(max(spread.x, spread.y)).exp);
var scatter = vec3<f32>(0.0);
// Pair differences form ROW_COUNT times the centered scatter matrix and have the same axes.
for (var firstRow = 0u; firstRow < ROW_COUNT; firstRow++) {
  for (var secondRow = firstRow + 1u; secondRow < ROW_COUNT; secondRow++) {
    let difference = scalePosition(origins[secondRow] - origins[firstRow], scatterExponent);
    scatter += vec3<f32>(difference.x * difference.x, difference.x * difference.y,
      difference.y * difference.y);
  }
}
let axis = getSmallestSymmetricEigen2(-scatter.x, -scatter.y, -scatter.z).vector;

var candidate = CANDIDATE_COUNT - 1u;
for (var liveCount = ROW_COUNT; liveCount >= FOLD_COUNT; liveCount--) {
  if (liveCount == CUT_SIZES[candidate]) {
    var ordered: array<u32, ROW_COUNT>;
    var orderedCount = 0u;
    for (var cluster = 0u; cluster < ROW_COUNT; cluster++) {
      if (sizes[cluster] == 0u) { continue; }
      var insertion = orderedCount;
      while (insertion > 0u) {
        let previous = ordered[insertion - 1u];
        let difference = (origins[cluster] - origins[previous]) +
          (residuals[cluster] - residuals[previous]);
        if (dot(axis, difference) >= 0.0) { break; }
        ordered[insertion] = previous;
        insertion--;
      }
      ordered[insertion] = cluster;
      orderedCount++;
    }
    var clusterFolds: array<u32, ROW_COUNT>;
    if (liveCount == FOLD_COUNT) {
      for (var ordinal = 0u; ordinal < liveCount; ordinal++) {
        clusterFolds[ordered[ordinal]] = ordinal;
      }
    } else {
      var reservedCount = 0u;
      for (var ordinal = 0u; ordinal < liveCount; ordinal++) {
        let cluster = ordered[ordinal];
        if (sizes[cluster] * FOLD_COUNT >= ROW_COUNT) {
          clusterFolds[cluster] = reservedCount;
          reservedCount++;
        }
      }
      var smallerRank = 0u;
      for (var ordinal = 0u; ordinal < liveCount; ordinal++) {
        let cluster = ordered[ordinal];
        if (sizes[cluster] * FOLD_COUNT < ROW_COUNT) {
          clusterFolds[cluster] = reservedCount + smallerRank % (FOLD_COUNT - reservedCount);
          smallerRank++;
        }
      }
    }
    for (var row = 0u; row < ROW_COUNT; row++) {
      candidates[candidatesOffset + candidate * ROW_COUNT + row] = clusterFolds[owners[row]];
    }
    if (candidate > 0u) { candidate--; }
  }
  if (liveCount == FOLD_COUNT) { break; }

  var best = 3.402823e38;
  var first = MISSING;
  var second = MISSING;
  var bestDifference = vec2<f32>(0.0);
  for (var left = 0u; left < ROW_COUNT; left++) {
    if (sizes[left] == 0u) { continue; }
    for (var right = left + 1u; right < ROW_COUNT; right++) {
      if (sizes[right] == 0u) { continue; }
      let difference = (origins[right] - origins[left]) + (residuals[right] - residuals[left]);
      let weight = f32(sizes[left] * sizes[right]) / f32(sizes[left] + sizes[right]);
      let component = max(abs(difference.x), abs(difference.y));
      // Compare the square root of the Ward cost to preserve small nonzero offsets.
      var cost = 0.0;
      if (component > 0.0) {
        let normalized = difference / component;
        cost = component * sqrt(weight * dot(normalized, normalized));
      }
      if (cost < best) {
        best = cost;
        first = left;
        second = right;
        bestDifference = difference;
      }
    }
  }
  let combinedSize = sizes[first] + sizes[second];
  residuals[first] += bestDifference * (f32(sizes[second]) / f32(combinedSize));
  sizes[first] = combinedSize;
  sizes[second] = 0u;
  for (var row = 0u; row < ROW_COUNT; row++) {
    if (owners[row] == second) { owners[row] = first; }
  }
}`;
  return {declarations, body};
}
