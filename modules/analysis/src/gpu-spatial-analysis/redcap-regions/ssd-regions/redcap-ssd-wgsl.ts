// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {IS_FINITE_VALUE_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import type {GPURedcapSSDConstraint, GPURedcapSSDLinkage} from './redcap-ssd-parameters';

// Forest header, then endpoint pairs in merge order, then the row-major squared distance matrix.
export const REDCAP_FOREST_HEADER_LENGTH = 5;
export const REDCAP_NO_CUT = 0xffffffff;

function getSingletonLabels(rowCount: number): string {
  const indices = Array.from({length: rowCount}, (_, row) => `${row}u`).join(', ');
  return `array<u32, ${rowCount}>(${indices})`;
}

export function getRedcapForestWGSL(
  rowCount: number,
  columnCount: number,
  slotCapacity: number,
  linkage: GPURedcapSSDLinkage,
  constraint: GPURedcapSSDConstraint,
  lossComparison: string
) {
  const cellCount = rowCount ** 2;
  const pairStart = REDCAP_FOREST_HEADER_LENGTH + 2 * (rowCount - 1);
  // Ward's direct centroid difference uses offsets from representative rows. This avoids
  // subtracting two rounded means near a large common input offset.
  const ward = /* wgsl */ `
    var squaredDifference = 0.0;
    for (var column = 0u; column < COLUMNS; column++) {
      let difference = readScaledValue(first, column, scale) - readScaledValue(second, column, scale)
        + (meanOffsets[first * COLUMNS + column] - meanOffsets[second * COLUMNS + column]);
      squaredDifference += difference * difference;
    }
    let cost = squaredDifference * f32(sizes[first] * sizes[second])
      / f32(sizes[first] + sizes[second]);`;
  const update = {
    single: 'linkCosts[cell] = min(linkCosts[cell], distance);',
    average: 'linkCosts[cell] += distance;',
    complete: 'linkCosts[cell] = max(linkCosts[cell], distance);',
    ward: ''
  }[linkage];
  // Guo (2008), §3.3.3: the first-order complete merge edge is the longest crossing edge.
  const bridgeComparison = constraint === 'first-order' && linkage === 'complete' ? '>' : '<';
  return {
    declarations: /* wgsl */ `
const ROWS: u32 = ${rowCount}u;
const COLUMNS: u32 = ${columnCount}u;
const SLOT_CAPACITY: u32 = ${slotCapacity}u;
const EDGE_START: u32 = ${REDCAP_FOREST_HEADER_LENGTH}u;
const PAIR_START: u32 = ${pairStart}u;
const MISSING: u32 = 0xffffffffu;
// Squaring 2^-61 then dividing by the maximum region size of 16 yields 2^-126.
const MINIMUM_SCALED_DELTA_BITS: u32 = 0x21000000u;
${IS_FINITE_VALUE_WGSL}
fn readScaledValue(row: u32, column: u32, scale: f32) -> f32 {
  let value = values[valuesOffset + row * COLUMNS + column];
  let bits = bitcast<u32>(value);
  let magnitude = bits & 0x7fffffffu;
  if (magnitude < 0x00800000u && scale >= 8.507059173023462e37) {
    let normal = f32(magnitude) * 1.1920928955078125e-7;
    return select(normal, -normal, (bits & 0x80000000u) != 0u);
  }
  return value * scale;
}
struct PairDistance {
  squared: f32,
  unresolved: bool,
}
fn getPairDistance(left: u32, right: u32, scale: f32) -> PairDistance {
  var squared = 0.0;
  var unresolved = false;
  for (var column = 0u; column < COLUMNS; column++) {
    let difference = readScaledValue(left, column, scale) - readScaledValue(right, column, scale);
    if ((bitcast<u32>(difference) & 0x7fffffffu) < MINIMUM_SCALED_DELTA_BITS) {
      // Read original bits to distinguish underflow from an exact zero, including signed zeros.
      let leftBits = bitcast<u32>(values[valuesOffset + left * COLUMNS + column]);
      let rightBits = bitcast<u32>(values[valuesOffset + right * COLUMNS + column]);
      unresolved = unresolved || (leftBits != rightBits && ((leftBits | rightBits) & 0x7fffffffu) != 0u);
    }
    squared += difference * difference;
  }
  return PairDistance(squared, unresolved);
}`,
    body: /* wgsl */ `
  var invalidCount = 0u;
  var maximumBits = 0u;
  for (var word = 0u; word < ROWS * COLUMNS; word++) {
    let value = values[valuesOffset + word];
    if (!isFiniteValue(value)) {
      invalidCount++;
    } else {
      maximumBits = max(maximumBits, bitcast<u32>(value) & 0x7fffffffu);
    }
  }
  var incomplete = offsets[offsetsOffset] != 0u ${lossComparison};
  var adjacency: array<u32, ${rowCount}>;
  if (!incomplete) {
    for (var row = 0u; row < ROWS; row++) {
      let firstSlot = offsets[offsetsOffset + row];
      let lastSlot = offsets[offsetsOffset + row + 1u];
      if (firstSlot > lastSlot || lastSlot > SLOT_CAPACITY || lastSlot - firstSlot >= ROWS) {
        incomplete = true;
        break;
      }
      var previous = MISSING;
      for (var slot = firstSlot; slot < lastSlot; slot++) {
        let neighbor = neighbors[neighborsOffset + slot];
        if (neighbor >= ROWS || neighbor == row || (previous != MISSING && neighbor <= previous)) {
          incomplete = true;
          break;
        }
        previous = neighbor;
        adjacency[row] |= 1u << neighbor;
      }
    }
  }
  if (!incomplete) {
    for (var row = 0u; row < ROWS; row++) {
      for (var neighbor = row + 1u; neighbor < ROWS; neighbor++) {
        let forward = (adjacency[row] >> neighbor) & 1u;
        let reverse = (adjacency[neighbor] >> row) & 1u;
        incomplete = incomplete || forward != reverse;
      }
    }
  }

  // Uniform power-of-two scaling keeps squared distances and sums in range. Scales are
  // normal float32 values, including when the maximum attribute is near the float32 endpoints.
  let exponent = i32(maximumBits >> 23u) - 127;
  let shift = select(clamp(exponent, -126, 126), 0, exponent >= -40 && exponent <= 40);
  let scale = bitcast<f32>(u32(127 - shift) << 23u);
  forest[forestOffset] = 0u;
  forest[forestOffset + 1u] = invalidCount;
  forest[forestOffset + 2u] = select(0u, 1u, incomplete);
  forest[forestOffset + 3u] = u32(127 + shift) << 23u;
  forest[forestOffset + 4u] = 0u;
  if (incomplete || invalidCount != 0u) { return; }

  var labels = ${getSingletonLabels(rowCount)};
  var unresolvedCount = 0u;
  for (var row = 0u; row < ROWS; row++) {
    for (var neighbor = row + 1u; neighbor < ROWS; neighbor++) {
      let distance = getPairDistance(row, neighbor, scale);
      forest[forestOffset + PAIR_START + row * ROWS + neighbor] = bitcast<u32>(distance.squared);
      unresolvedCount += select(0u, 1u, distance.unresolved);
    }
  }
  forest[forestOffset + 4u] = unresolvedCount;
  if (unresolvedCount != 0u) { return; }
  var edgeCount = 0u;
  for (var mergeIndex = 0u; mergeIndex + 1u < ROWS; mergeIndex++) {
    var bridges: array<u32, ${cellCount}>;
    ${linkage !== 'ward' ? `var linkCosts: array<f32, ${cellCount}>;` : ''}
    ${linkage === 'average' ? `var linkCounts: array<u32, ${cellCount}>;` : ''}
    // Reset only the cells used by current representatives, with a runtime-bounded loop.
    for (var first = 0u; first < ROWS; first++) {
      if (labels[first] != first) { continue; }
      for (var second = first + 1u; second < ROWS; second++) {
        if (labels[second] != second) { continue; }
        let cell = first * ROWS + second;
        bridges[cell] = MISSING;
        ${linkage !== 'ward' ? `linkCosts[cell] = ${linkage === 'single' ? '0x1.fffffep+127f' : '0.0'};` : ''}
        ${linkage === 'average' ? 'linkCounts[cell] = 0u;' : ''}
      }
    }
    for (var left = 0u; left < ROWS; left++) {
      for (var right = left + 1u; right < ROWS; right++) {
        let first = min(labels[left], labels[right]);
        let second = max(labels[left], labels[right]);
        if (first == second) { continue; }
        let cell = first * ROWS + second;
        let pair = left * ROWS + right;
        let squared = forest[forestOffset + PAIR_START + pair];
        let linked = ((adjacency[left] >> right) & 1u) != 0u;
        if (linked) {
          let previous = bridges[cell];
          if (previous == MISSING) {
            bridges[cell] = pair;
          } else if (squared ${bridgeComparison} forest[forestOffset + PAIR_START + previous]) {
            bridges[cell] = pair;
          }
        }
        ${
          linkage !== 'ward'
            ? `
        if (${constraint === 'first-order' ? 'linked' : 'true'}) {
          let distance = ${linkage === 'average' ? 'sqrt(bitcast<f32>(squared))' : 'bitcast<f32>(squared)'};
          ${update}
          ${linkage === 'average' ? 'linkCounts[cell]++;' : ''}
        }`
            : ''
        }
      }
    }
    ${
      linkage === 'ward'
        ? `
    var sizes: array<u32, ${rowCount}>;
    var meanOffsets: array<f32, ${rowCount * columnCount}>;
    for (var row = 0u; row < ROWS; row++) {
      let representative = labels[row];
      sizes[representative]++;
      for (var column = 0u; column < COLUMNS; column++) {
        meanOffsets[representative * COLUMNS + column] +=
          readScaledValue(row, column, scale) - readScaledValue(representative, column, scale);
      }
    }
    for (var row = 0u; row < ROWS; row++) {
      if (sizes[row] == 0u) { continue; }
      for (var column = 0u; column < COLUMNS; column++) {
        meanOffsets[row * COLUMNS + column] /= f32(sizes[row]);
      }
    }`
        : ''
    }
    var bestCost = 0.0;
    var bestBridge = MISSING;
    var bestFirst = MISSING;
    var bestSecond = MISSING;
    for (var first = 0u; first < ROWS; first++) {
      if (labels[first] != first) { continue; }
      for (var second = first + 1u; second < ROWS; second++) {
        if (labels[second] != second) { continue; }
        let cell = first * ROWS + second;
        if (bridges[cell] == MISSING) { continue; }
        ${linkage === 'ward' ? ward : `let cost = ${linkage === 'average' ? 'linkCosts[cell] / f32(linkCounts[cell])' : 'linkCosts[cell]'};`}
        if (bestBridge == MISSING || cost < bestCost) {
          bestCost = cost;
          bestBridge = bridges[cell];
          bestFirst = first;
          bestSecond = second;
        }
      }
    }
    if (bestBridge == MISSING) { break; }
    forest[forestOffset + EDGE_START + 2u * edgeCount] = bestBridge / ROWS;
    forest[forestOffset + EDGE_START + 2u * edgeCount + 1u] = bestBridge % ROWS;
    edgeCount++;
    for (var row = 0u; row < ROWS; row++) {
      if (labels[row] == bestSecond) { labels[row] = bestFirst; }
    }
  }
  forest[forestOffset] = edgeCount;`
  };
}

export function getRedcapCutDeclarations(rowCount: number): string {
  return /* wgsl */ `
const ROWS: u32 = ${rowCount}u;
const EDGE_START: u32 = ${REDCAP_FOREST_HEADER_LENGTH}u;
const PAIR_START: u32 = ${REDCAP_FOREST_HEADER_LENGTH + 2 * (rowCount - 1)}u;
const MISSING: u32 = 0xffffffffu;
fn getCutLabels(cut: u32) -> array<u32, ${rowCount}> {
  var labels = ${getSingletonLabels(rowCount)};
  for (var edge = 0u; edge < forest[forestOffset]; edge++) {
    if ((cut & (1u << edge)) != 0u) { continue; }
    let first = labels[forest[forestOffset + EDGE_START + 2u * edge]];
    let second = labels[forest[forestOffset + EDGE_START + 2u * edge + 1u]];
    let lower = min(first, second);
    let upper = max(first, second);
    for (var row = 0u; row < ROWS; row++) {
      if (labels[row] == upper) { labels[row] = lower; }
    }
  }
  return labels;
}`;
}

export const getRedcapCutBodyWGSL = (rowCount: number) => /* wgsl */ `
  candidates[candidatesOffset + index] = MISSING;
  if (forest[forestOffset + 1u] != 0u || forest[forestOffset + 2u] != 0u
      || forest[forestOffset + 4u] != 0u) { return; }
  let edgeCount = forest[forestOffset];
  let regionCount = parameters[parametersOffset];
  let minimumRegionSize = parameters[parametersOffset + 1u];
  if (index >= (1u << edgeCount) || regionCount == 0u || regionCount > ROWS
      || minimumRegionSize == 0u || minimumRegionSize > ROWS / regionCount
      || ROWS - edgeCount + countOneBits(index) != regionCount) { return; }
  var labels = getCutLabels(index);
  // Pairwise squared-distance identity for SSD uses only nonnegative terms and
  // avoids subtracting a squared sum from a sum of squares.
  var sizes: array<u32, ${rowCount}>;
  for (var row = 0u; row < ROWS; row++) { sizes[labels[row]]++; }
  for (var row = 0u; row < ROWS; row++) {
    if (sizes[row] != 0u && sizes[row] < minimumRegionSize) { return; }
  }
  var objective = 0.0;
  for (var left = 0u; left < ROWS; left++) {
    for (var right = left + 1u; right < ROWS; right++) {
      if (labels[left] == labels[right]) {
        let squared = bitcast<f32>(forest[forestOffset + PAIR_START + left * ROWS + right]);
        objective += squared / f32(sizes[labels[left]]);
      }
    }
  }
  candidates[candidatesOffset + index] = bitcast<u32>(objective);`;
