// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {PHILOX_WGSL} from '../../analysis-core/kernels/philox-random';
import {IS_FINITE_FLOAT_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {RADIOSITY_PHILOX_PURPOSE} from './view-factor-radiosity-parameters';

export const VIEW_FACTOR_GRID_WGSL = /* wgsl */ `
override WIDTH: u32;
override HEIGHT: u32;
override ELEMENTS_PER_CELL: u32;
${IS_FINITE_FLOAT_WGSL}

struct Facet {
  cell: vec2i,
  face: u32,
  normalSign: i32,
  bottomRaw: u32,
  rise: f32,
}

fn cellIndex(cell: vec2i) -> u32 {
  return u32(cell.y) * WIDTH + u32(cell.x);
}

fn insideGrid(cell: vec2i) -> bool {
  return all(cell >= vec2i(0)) && cell.x < i32(WIDTH) && cell.y < i32(HEIGHT);
}

fn heightWordAt(cell: vec2i) -> u32 {
  return elevations[elevationsOffset + cellIndex(cell)];
}

fn isFiniteHeight(word: u32) -> bool {
  return (word & 0x7fffffffu) < 0x7f800000u;
}

// Scales a small raw float32 word by 2^126 without subnormal arithmetic operands.
fn normalizeSmallHeight(word: u32) -> f32 {
  let exponent = (word >> 23u) & 0xffu;
  let significand = (word & 0x7fffffu) | select(0u, 0x800000u, exponent != 0u);
  let magnitude = ldexp(f32(significand), i32(max(exponent, 1u)) - 24);
  return select(magnitude, -magnitude, (word & 0x80000000u) != 0u);
}

fn heightDifference(firstWord: u32, secondWord: u32, scale: f32) -> f32 {
  if (firstWord == secondWord) { return 0.0; }
  // Below 2^-102, adjacent raw floats can be separated by a subnormal distance.
  // With |scale| >= 1, normalize the subtraction and use the remaining normal scale.
  if ((max(firstWord & 0x7fffffffu, secondWord & 0x7fffffffu) < 0x0c800000u) &&
      abs(scale) >= 1.0) {
    let difference = normalizeSmallHeight(firstWord) - normalizeSmallHeight(secondWord);
    return difference * ldexp(scale, -126);
  }
  let first = bitcast<f32>(firstWord);
  let second = bitcast<f32>(secondWord);
  let difference = first - second;
  if (isFiniteFloat(difference)) { return difference * scale; }
  // A raw subtraction can overflow across zero. The preparation pass has
  // already bounded both products, which cannot cancel across zero.
  return first * scale - second * scale;
}

fn getFacet(element: u32, scale: f32) -> Facet {
  let sourceCell = element / ELEMENTS_PER_CELL;
  let face = element % ELEMENTS_PER_CELL;
  let cell = vec2i(i32(sourceCell % WIDTH), i32(sourceCell / WIDTH));
  let firstHeight = heightWordAt(cell);
  var facet = Facet(cell, face, 0, firstHeight, 0.0);
  if (!isFiniteHeight(firstHeight)) { return facet; }
  if (face == 0u) {
    facet.normalSign = 1;
    return facet;
  }
  let neighbor = cell + select(vec2i(0, 1), vec2i(1, 0), face == 1u);
  if (!insideGrid(neighbor)) { return facet; }
  let secondHeight = heightWordAt(neighbor);
  if (!isFiniteHeight(secondHeight)) { return facet; }
  let difference = heightDifference(firstHeight, secondHeight, scale);
  if (difference == 0.0) { return facet; }

  // The starting DDA cell is the lower column. The emitting face is on its near edge.
  facet.normalSign = select(-1, 1, difference > 0.0);
  facet.cell = select(cell, neighbor, facet.normalSign > 0);
  facet.bottomRaw = select(firstHeight, secondHeight, difference > 0.0);
  facet.rise = abs(difference);
  return facet;
}
`;

export const VIEW_FACTOR_SORT_WGSL = /* wgsl */ `
override ELEMENT_COUNT: u32;
override SAMPLES_PER_ELEMENT: u32;
const OUTCOME_COUNT: u32 = 4u;

fn sortKey(element: u32, outcome: u32) -> u32 {
  return element * (ELEMENT_COUNT + OUTCOME_COUNT) + outcome;
}
`;

export const TRACE_VIEW_FACTOR_WGSL = /* wgsl */ `
${VIEW_FACTOR_GRID_WGSL}
${VIEW_FACTOR_SORT_WGSL}
${PHILOX_WGSL}
override MAXIMUM_RAY_CELLS: u32;
const RAY_PURPOSE: u32 = ${RADIOSITY_PHILOX_PURPOSE}u;
// Under the cell-size and sampling bounds, at least one axis crosses the full
// 4096-cell traversal budget in less than 1e20 distance units.
const NO_AXIS_CROSSING_DISTANCE: f32 = 1e30;

fn boundaryDistance(fraction: f32, velocity: f32) -> f32 {
  if (abs(velocity) < 1.0 / NO_AXIS_CROSSING_DISTANCE) { return NO_AXIS_CROSSING_DISTANCE; }
  return select(-fraction, 1.0 - fraction, velocity > 0.0) / velocity;
}

fn traceFacetRay(facet: Facet, sampleIndex: u32, element: u32, scale: f32) -> u32 {
  let sky = ELEMENT_COUNT;
  let belowHorizon = ELEMENT_COUNT + 1u;
  let unresolved = ELEMENT_COUNT + 2u;
  let inactiveSlot = ELEMENT_COUNT + 3u;
  if (facet.normalSign == 0) { return inactiveSlot; }

  let seed = parameters[parametersOffset];
  let random = philox4x32(vec4u(element, sampleIndex, 0u, 0u), vec2u(seed, RAY_PURPOSE));
  let position = vec2f(philoxOpenUnitFloat(random.x), philoxOpenUnitFloat(random.y));
  let diskRadiusSquared = philoxOpenUnitFloat(random.z);
  let azimuth = 6.283185307179586 * philoxOpenUnitFloat(random.w);
  let diskRadius = sqrt(diskRadiusSquared);
  let tangent = diskRadius * vec2f(cos(azimuth), sin(azimuth));
  let normal = sqrt(1.0 - diskRadiusSquared) * f32(facet.normalSign);

  var origin = position;
  var rise = 0.0;
  var direction = vec3f(tangent, normal);
  if (facet.face == 1u) {
    origin = vec2f(select(0.0, 1.0, facet.normalSign < 0), position.x);
    rise = position.y * facet.rise;
    direction = vec3f(normal, tangent.x, tangent.y);
  } else if (facet.face == 2u) {
    origin = vec2f(position.x, select(0.0, 1.0, facet.normalSign < 0));
    rise = position.y * facet.rise;
    direction = vec3f(tangent.x, normal, tangent.y);
  }

  let velocity = direction.xy / cellSizes();
  let step = select(vec2i(-1), vec2i(1), velocity > vec2f(0.0));
  var nextBoundary = vec2f(boundaryDistance(origin.x, velocity.x),
    boundaryDistance(origin.y, velocity.y));
  let boundarySpacing = vec2f(boundaryDistance(0.5, velocity.x),
    boundaryDistance(0.5, velocity.y)) * 2.0;
  var cell = facet.cell;
  var cellHeight = facet.bottomRaw;

  // contract-allow: single-invocation ray DDA bounded by GPU_VIEW_FACTOR_MAXIMUM_RAY_CELLS
  for (var visited = 0u; visited < MAXIMUM_RAY_CELLS; visited++) {
    let advanceColumn = nextBoundary.x <= nextBoundary.y;
    let distance = min(nextBoundary.x, nextBoundary.y);
    let boundaryHeight = rise + direction.z * distance;
    // Compare relative heights so a common vertical datum offset cancels exactly.
    // A descending ray can strike the upward-facing top before crossing the next edge.
    if (direction.z < 0.0 && boundaryHeight <= heightDifference(cellHeight, facet.bottomRaw, scale)) {
      return cellIndex(cell) * ELEMENTS_PER_CELL;
    }
    let nextCell = cell + select(vec2i(0, step.y), vec2i(step.x, 0), advanceColumn);
    if (!insideGrid(nextCell)) { return select(sky, belowHorizon, direction.z < 0.0); }

    let nextHeight = heightWordAt(nextCell);
    if (!isFiniteHeight(nextHeight)) { return unresolved; }
    if (heightDifference(nextHeight, cellHeight, scale) > 0.0 &&
        boundaryHeight <= heightDifference(nextHeight, facet.bottomRaw, scale)) {
      if (ELEMENTS_PER_CELL == 1u) { return unresolved; }
      let edgeOwner = min(cellIndex(cell), cellIndex(nextCell));
      return edgeOwner * ELEMENTS_PER_CELL + select(2u, 1u, advanceColumn);
    }
    cell = nextCell;
    cellHeight = nextHeight;
    if (advanceColumn) {
      nextBoundary.x += boundarySpacing.x;
    } else {
      nextBoundary.y += boundarySpacing.y;
    }
  }
  return unresolved;
}
`;

export const COUNT_VIEW_FACTOR_HITS_BODY = /* wgsl */ `
  if (index == ELEMENT_COUNT) {
    requiredRows[requiredRowsOffset + index] = 0u;
    return;
  }
  let base = index * SAMPLES_PER_ELEMENT;
  let first = base;
  let skyStart = lowerBoundSortedKeys(first, base + SAMPLES_PER_ELEMENT, sortKey(index, ELEMENT_COUNT));
  let skyEnd = lowerBoundSortedKeys(skyStart, base + SAMPLES_PER_ELEMENT, sortKey(index, ELEMENT_COUNT + 1u));
  let belowHorizonEnd = lowerBoundSortedKeys(skyEnd, base + SAMPLES_PER_ELEMENT, sortKey(index, ELEMENT_COUNT + 2u));
  let unresolvedEnd = lowerBoundSortedKeys(belowHorizonEnd, base + SAMPLES_PER_ELEMENT, sortKey(index, ELEMENT_COUNT + 3u));
  var count = 0u;
  var previous = 0xffffffffu;
  // contract-allow: single-invocation sorted sample fold bounded by GPU_VIEW_FACTOR_MAXIMUM_SAMPLES_PER_ELEMENT
  for (var cursor = first; cursor < skyStart; cursor++) {
    let key = sortedKeys[sortedKeysOffset + cursor];
    count += u32(key != previous);
    previous = key;
  }
  requiredRows[requiredRowsOffset + index] = count;
  unresolvedRows[unresolvedRowsOffset + index] = unresolvedEnd - belowHorizonEnd;
  let inactiveSlot = unresolvedEnd == base;
  skyFraction[skyFractionOffset + index] = select(f32(skyEnd - skyStart) / f32(SAMPLES_PER_ELEMENT),
    getNaN(), inactiveSlot);
  belowHorizonEscapeFraction[belowHorizonEscapeFractionOffset + index] =
    select(f32(belowHorizonEnd - skyEnd) / f32(SAMPLES_PER_ELEMENT), getNaN(), inactiveSlot);
  escapedSamples[escapedSamplesOffset + index] =
    select(belowHorizonEnd - skyStart, 0xffffffffu, inactiveSlot);
`;

export function getEmitViewFactorHitsWGSL(hasCapacity: boolean): string {
  return /* wgsl */ `
  let firstRequired = requiredOffsets[requiredOffsetsOffset + index];
  let lastRequired = requiredOffsets[requiredOffsetsOffset + index + 1u];
  let first = min(firstRequired, CAPACITY);
  let last = min(lastRequired, CAPACITY);
  let escaped = escapedSamples[escapedSamplesOffset + index];
  let usableFacet = escaped != 0xffffffffu;
  validity[validityOffset + index] = u32(usableFacet && lastRequired - firstRequired == last - first &&
    unresolvedRows[unresolvedRowsOffset + index] == 0u);
  if (!usableFacet) {
    rowSum[rowSumOffset + index] = getNaN();
    return;
  }
  var keptSamples = escaped;
  ${
    hasCapacity
      ? `
  var cursor = index * SAMPLES_PER_ELEMENT;
  let end = cursor + SAMPLES_PER_ELEMENT;
  let rowKey = sortKey(index, 0u);
  // contract-allow: single-invocation CSR row publication bounded by GPU_VIEW_FACTOR_MAXIMUM_SAMPLES_PER_ELEMENT
  for (var slot = first; slot < last; slot++) {
    let key = sortedKeys[sortedKeysOffset + cursor];
    let after = upperBoundSortedKeys(cursor, end, key);
    let hitSamples = after - cursor;
    targets[targetsOffset + slot] = key - rowKey;
    weights[weightsOffset + slot] = f32(hitSamples) / f32(SAMPLES_PER_ELEMENT);
    keptSamples += hitSamples;
    cursor = after;
  }
  `
      : ''
  }
  rowSum[rowSumOffset + index] = f32(keptSamples) / f32(SAMPLES_PER_ELEMENT);
  `;
}

export const RECIPROCITY_SEARCH_WGSL = getBinarySearchWGSL('targets');

export const RECIPROCITY_BODY = /* wgsl */ `
  let first = offsets[offsetsOffset + index];
  let last = offsets[offsetsOffset + index + 1u];
  let sourceArea = area[areaOffset + index];
  var maximumError = 0.0;
  // contract-allow: single-invocation reciprocity fold bounded by GPU_VIEW_FACTOR_MAXIMUM_SAMPLES_PER_ELEMENT
  for (var slot = first; slot < last; slot++) {
    let targetElement = targets[targetsOffset + slot];
    let reverseStart = offsets[offsetsOffset + targetElement];
    let reverseEnd = offsets[offsetsOffset + targetElement + 1u];
    let reverseSlot = lowerBoundTargets(reverseStart, reverseEnd, index);
    var reverse = 0.0;
    if (reverseSlot < reverseEnd && targets[targetsOffset + reverseSlot] == index) {
      reverse = weights[weightsOffset + reverseSlot];
    }
    let difference = abs(sourceArea * weights[weightsOffset + slot] - area[areaOffset + targetElement] * reverse);
    maximumError = max(maximumError, difference);
  }
  reciprocityError[reciprocityErrorOffset + index] = maximumError;
`;
