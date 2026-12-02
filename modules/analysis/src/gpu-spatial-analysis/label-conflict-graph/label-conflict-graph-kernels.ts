// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {
  GPU_LABEL_CONFLICT_GRAPH_CELL_COORDINATE_LIMIT,
  GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_CELLS_PER_AXIS,
  GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_PARAMETER_MAGNITUDE,
  GPU_LABEL_CONFLICT_GRAPH_MINIMUM_CELL_SIZE
} from './label-conflict-graph-parameters';

export const CELL_ENTRIES_PER_BOX = GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_CELLS_PER_AXIS ** 2;

export const MISSING_WGSL = 'const MISSING: u32 = 0xffffffffu;';
// Valid packed cells use 30 bits. Keep both row states outside that range.
const BOX_INDEX_STATES_WGSL = /* wgsl */ `
const GRID_FALLBACK: u32 = 0x40000000u;
const INVALID_BOX: u32 = 0x80000000u;
`;

export const GRID_PARAMETER_WGSL = /* wgsl */ `
const MINIMUM_CELL_SIZE_BITS: u32 =
  bitcast<u32>(${GPU_LABEL_CONFLICT_GRAPH_MINIMUM_CELL_SIZE.toExponential()}f);
const MAXIMUM_PARAMETER_BITS: u32 =
  bitcast<u32>(${GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_PARAMETER_MAGNITUDE.toExponential()}f);

fn parametersAreUsable() -> bool {
  let cellSize = parameters[parametersOffset];
  let originX = parameters[parametersOffset + 1u] & 0x7fffffffu;
  let originY = parameters[parametersOffset + 2u] & 0x7fffffffu;
  return cellSize >= MINIMUM_CELL_SIZE_BITS && cellSize <= MAXIMUM_PARAMETER_BITS &&
    originX <= MAXIMUM_PARAMETER_BITS && originY <= MAXIMUM_PARAMETER_BITS;
}
`;

const CELL_WGSL = /* wgsl */ `
const CELL_AXIS_BITS: u32 = 15u;
const CELL_AXIS_MASK: u32 = 0x7fffu;
const CELL_HASH_MASK: u32 = 0x3fffffffu;
const CELLS_PER_AXIS: u32 = ${GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_CELLS_PER_AXIS}u;
const ENTRIES_PER_BOX: u32 = ${CELL_ENTRIES_PER_BOX}u;

fn packCell(cell: vec2u) -> u32 {
  return cell.x | (cell.y << CELL_AXIS_BITS);
}

fn unpackCell(packed: u32) -> vec2u {
  return vec2u(packed & CELL_AXIS_MASK, packed >> CELL_AXIS_BITS);
}

fn getEntryDelta(slot: u32) -> vec2u {
  return vec2u(slot % CELLS_PER_AXIS, slot / CELLS_PER_AXIS);
}

fn hashCell(cell: vec2u) -> u32 {
  // Odd multiplication modulo 2^30 permutes the packed cells. Different in-range cells
  // have different keys for the entire supported coordinate domain.
  return (packCell(cell) * 37u) & CELL_HASH_MASK;
}
`;

const BOX_WORDS_WGSL = /* wgsl */ `
fn getBoxWord(row: u32, component: u32) -> u32 {
  return boxes[boxesOffset + 4u * row + component];
}

fn coordinateKey(word: u32) -> u32 {
  // Both signed zeros are the same endpoint. The remaining IEEE words retain their order
  // through integer comparison, including the finite subnormal coordinates.
  let normalized = select(word, 0u, (word & 0x7fffffffu) == 0u);
  return select(normalized ^ 0x80000000u, ~normalized, (normalized & 0x80000000u) != 0u);
}
`;

const OVERLAP_WGSL = /* wgsl */ `
${BOX_WORDS_WGSL}
fn getEndpointKey(row: u32, component: u32) -> u32 {
  return coordinateKey(getBoxWord(row, component));
}

fn isConflict(left: u32, right: u32) -> bool {
  if (featureIds[featureIdsOffset + left] == featureIds[featureIdsOffset + right]) {
    return false;
  }
  return getEndpointKey(left, 0u) < getEndpointKey(right, 2u) &&
    getEndpointKey(left, 1u) < getEndpointKey(right, 3u) &&
    getEndpointKey(right, 0u) < getEndpointKey(left, 2u) &&
    getEndpointKey(right, 1u) < getEndpointKey(left, 3u);
}
`;

export const PREPARE_DECLARATIONS_WGSL = /* wgsl */ `
${MISSING_WGSL}
${BOX_INDEX_STATES_WGSL}
${GRID_PARAMETER_WGSL}
${CELL_WGSL}
${BOX_WORDS_WGSL}
const CELL_COORDINATE_LIMIT: i32 = ${GPU_LABEL_CONFLICT_GRAPH_CELL_COORDINATE_LIMIT}i;
// Two distinct nonzero float32 coordinates of magnitude at least 2^-60 differ
// by at least 2^-84. The upper bound keeps subtraction away from overflow.
const SAFE_MINIMUM_GRID_WORD: u32 = 0x21800000u;
const SAFE_MAXIMUM_GRID_WORD: u32 = 0x71800000u;
// At a quotient magnitude of at most 32768, 1/16 cell exceeds the sum of
// the WGSL subtraction rounding, 2.5 ULP division, and padding rounding errors.
const CELL_ERROR_MARGIN: f32 = 0.0625;

fn isSafeGridOperand(word: u32) -> bool {
  let magnitude = word & 0x7fffffffu;
  return magnitude == 0u ||
    (magnitude >= SAFE_MINIMUM_GRID_WORD && magnitude <= SAFE_MAXIMUM_GRID_WORD);
}

fn getConservativeCell(word: u32, originWord: u32, cellSize: f32, padding: f32) -> i32 {
  if (!isSafeGridOperand(word) || !isSafeGridOperand(originWord)) {
    return CELL_COORDINATE_LIMIT;
  }
  let delta = bitcast<f32>(word) - bitcast<f32>(originWord);
  if (abs(delta) > (2.0 * f32(CELL_COORDINATE_LIMIT)) * cellSize) {
    return CELL_COORDINATE_LIMIT;
  }
  // Near the origin the sign determines the exact cell. Skipping division keeps
  // a potentially subnormal quotient out of cell assignment.
  if (abs(delta) <= 0.5 * cellSize) {
    return select(0, -1, delta < 0.0);
  }
  return i32(floor(delta / cellSize + padding));
}

fn isFiniteCoordinate(word: u32) -> bool {
  return (word & 0x7fffffffu) < 0x7f800000u;
}

fn getBoxCells(row: u32) -> vec4u {
  let minimumXWord = getBoxWord(row, 0u);
  let minimumYWord = getBoxWord(row, 1u);
  let maximumXWord = getBoxWord(row, 2u);
  let maximumYWord = getBoxWord(row, 3u);
  if (!parametersAreUsable() || featureIds[featureIdsOffset + row] == MISSING ||
      !isFiniteCoordinate(minimumXWord) || !isFiniteCoordinate(minimumYWord) ||
      !isFiniteCoordinate(maximumXWord) || !isFiniteCoordinate(maximumYWord) ||
      coordinateKey(minimumXWord) >= coordinateKey(maximumXWord) ||
      coordinateKey(minimumYWord) >= coordinateKey(maximumYWord)) {
    return vec4u(INVALID_BOX, 0u, 0u, 0u);
  }
  let originX = parameters[parametersOffset + 1u];
  let originY = parameters[parametersOffset + 2u];
  let cellSize = bitcast<f32>(parameters[parametersOffset]);
  let cells = vec4i(
    getConservativeCell(minimumXWord, originX, cellSize, -CELL_ERROR_MARGIN),
    getConservativeCell(minimumYWord, originY, cellSize, -CELL_ERROR_MARGIN),
    getConservativeCell(maximumXWord, originX, cellSize, CELL_ERROR_MARGIN),
    getConservativeCell(maximumYWord, originY, cellSize, CELL_ERROR_MARGIN)
  );
  if (!all(cells >= vec4i(-CELL_COORDINATE_LIMIT)) ||
      !all(cells < vec4i(CELL_COORDINATE_LIMIT))) {
    return vec4u(GRID_FALLBACK, 0u, 0u, 0u);
  }
  let biasedCells = vec4u(cells + vec4i(CELL_COORDINATE_LIMIT));
  if (any(biasedCells.zw - biasedCells.xy >= vec2u(CELLS_PER_AXIS))) {
    return vec4u(GRID_FALLBACK, 0u, 0u, 0u);
  }
  return biasedCells;
}
`;

export const PREPARE_BODY_WGSL = /* wgsl */ `
let cells = getBoxCells(index);
let hashed = cells.x < GRID_FALLBACK;
boxIndexStates[boxIndexStatesOffset + index] = select(cells.x, packCell(cells.xy), hashed);
if (cells.x == INVALID_BOX) {
  atomicAdd(&invalidCount[invalidCountOffset], 1u);
}
for (var slot = 0u; slot < ENTRIES_PER_BOX; slot++) {
  let entry = index * ENTRIES_PER_BOX + slot;
  let cell = cells.xy + getEntryDelta(slot);
  let occupied = hashed && all(cell <= cells.zw);
  cellKeys[cellKeysOffset + entry] = select(MISSING, hashCell(cell), occupied);
  cellEntries[cellEntriesOffset + entry] = entry;
}
`;

export const VISIT_COUNT_DECLARATIONS_WGSL = /* wgsl */ `
${MISSING_WGSL}
${BOX_INDEX_STATES_WGSL}
${getBinarySearchWGSL('sortedCellKeys')}
override ENTRY_COUNT: u32;
override ROW_COUNT: u32;
`;

export const VISIT_COUNT_WGSL = /* wgsl */ `
var count = 0u;
if (index < ENTRY_COUNT) {
  let key = sortedCellKeys[sortedCellKeysOffset + index];
  if (key != MISSING) {
    count = upperBoundSortedCellKeys(index + 1u, ENTRY_COUNT, key) - index - 1u;
  }
} else if (index < ENTRY_COUNT + ROW_COUNT) {
  // Reserve one visit per other candidate only for rows using exact fallback.
  let state = boxIndexStates[boxIndexStatesOffset + index - ENTRY_COUNT];
  count = select(0u, ROW_COUNT - 1u, state == GRID_FALLBACK);
}
visitCounts[visitCountsOffset + index] = count;
`;

export const VISIT_DECLARATIONS_WGSL = /* wgsl */ `
${MISSING_WGSL}
${BOX_INDEX_STATES_WGSL}
${CELL_WGSL}
${getBinarySearchWGSL('visitOffsets')}
${OVERLAP_WGSL}
override ENTRY_COUNT: u32;
override ROW_COUNT: u32;

fn getVisit(index: u32) -> vec3u {
  let entryEnd = ENTRY_COUNT + ROW_COUNT;
  if (index >= visitOffsets[visitOffsetsOffset + entryEnd]) {
    return vec3u(ROW_COUNT, 0u, 0u);
  }
  let entry = upperBoundVisitOffsets(0u, entryEnd + 1u, index) - 1u;
  let visitOffset = index - visitOffsets[visitOffsetsOffset + entry];
  if (entry >= ENTRY_COUNT) {
    let fallbackRow = entry - ENTRY_COUNT;
    let otherRow = visitOffset + select(0u, 1u, visitOffset >= fallbackRow);
    let otherState = boxIndexStates[boxIndexStatesOffset + otherRow];
    if (otherState == INVALID_BOX || (otherState == GRID_FALLBACK && otherRow < fallbackRow)) {
      return vec3u(ROW_COUNT, 0u, 0u);
    }
    return vec3u(min(fallbackRow, otherRow), max(fallbackRow, otherRow), GRID_FALLBACK);
  }
  let leftEntry = sortedCellEntries[sortedCellEntriesOffset + entry];
  let rightEntry = sortedCellEntries[sortedCellEntriesOffset + entry + visitOffset + 1u];
  return vec3u(leftEntry / ENTRIES_PER_BOX, rightEntry / ENTRIES_PER_BOX,
    leftEntry % ENTRIES_PER_BOX);
}

fn isCanonicalConflict(visit: vec3u) -> bool {
  if (visit.z == GRID_FALLBACK) {
    return isConflict(visit.x, visit.y);
  }
  let leftMinimum = unpackCell(boxIndexStates[boxIndexStatesOffset + visit.x]);
  let rightMinimum = unpackCell(boxIndexStates[boxIndexStatesOffset + visit.y]);
  // Test the pair in only the lower-left cell of its shared coverage rectangle.
  let cell = leftMinimum + getEntryDelta(visit.z);
  return all(cell == max(leftMinimum, rightMinimum)) && isConflict(visit.x, visit.y);
}
`;

export const COUNT_PAIRS_WGSL = /* wgsl */ `
let visit = getVisit(index);
if (visit.x >= ROW_COUNT) { return; }
if (isCanonicalConflict(visit)) {
  atomicAdd(&pairCounts[pairCountsOffset + visit.x], 1u);
}
`;

export const GET_RETAINED_ROWS_WGSL = /* wgsl */ `
let retained = min(pairOffsets[pairOffsetsOffset + ROW_COUNT], PAIR_CAPACITY);
retention[retentionOffset] = MISSING;
retention[retentionOffset + 1u] = MISSING;
retention[retentionOffset + 2u] = 0u;
if (retained != 0u) {
  let lastLeft = upperBoundPairOffsets(0u, ROW_COUNT + 1u, retained - 1u) - 1u;
  retention[retentionOffset] = lastLeft;
  if (retained < pairOffsets[pairOffsetsOffset + lastLeft + 1u]) {
    retention[retentionOffset + 2u] = retained - pairOffsets[pairOffsetsOffset + lastLeft];
  }
}
`;

export const GET_PARTIAL_ROW_DECLARATIONS_WGSL = BOX_INDEX_STATES_WGSL + OVERLAP_WGSL;

export const GET_PARTIAL_ROW_WGSL = /* wgsl */ `
if (index == ROW_COUNT) {
  partialFlags[partialFlagsOffset + index] = 0u;
  return;
}
let lastLeft = retention[retentionOffset];
let partialCount = retention[retentionOffset + 2u];
let usableRight = boxIndexStates[boxIndexStatesOffset + index] != INVALID_BOX;
var conflict = false;
if (partialCount != 0u && index > lastLeft && usableRight) {
  conflict = isConflict(lastLeft, index);
}
partialFlags[partialFlagsOffset + index] = select(0u, 1u, conflict);
cursors[cursorsOffset + index] = pairOffsets[pairOffsetsOffset + index];
`;

export const GET_LAST_RIGHT_WGSL = /* wgsl */ `
let partialCount = retention[retentionOffset + 2u];
if (partialCount != 0u) {
  retention[retentionOffset + 1u] =
    upperBoundPartialOffsets(0u, ROW_COUNT + 1u, partialCount - 1u) - 1u;
}
`;

export const WRITE_EDGES_WGSL = /* wgsl */ `
let visit = getVisit(index);
if (visit.x >= ROW_COUNT) { return; }
let lastLeft = retention[retentionOffset];
let lastRight = retention[retentionOffset + 1u];
if (lastLeft == MISSING || visit.x > lastLeft ||
    (visit.x == lastLeft && visit.y > lastRight) || !isCanonicalConflict(visit)) {
  return;
}
let destination = atomicAdd(&cursors[cursorsOffset + visit.x], 1u);
directedKeys[directedKeysOffset + 2u * destination] = (visit.x << ROW_BITS) | visit.y;
directedKeys[directedKeysOffset + 2u * destination + 1u] = (visit.y << ROW_BITS) | visit.x;
`;

export const PUBLISH_OFFSETS_WGSL = /* wgsl */ `
let edgeCount = 2u * count[countOffset];
let offset = lowerBoundSortedDirectedKeys(0u, edgeCount, index << ROW_BITS);
let end = lowerBoundSortedDirectedKeys(offset, edgeCount, (index + 1u) << ROW_BITS);
if (index == 0u) { offsets[offsetsOffset] = 0u; }
offsets[offsetsOffset + index + 1u] = end;
degrees[degreesOffset + index] = end - offset;
`;

export const PUBLISH_EDGES_WGSL = /* wgsl */ `
let pairCount = count[countOffset];
if (index >= 2u * pairCount) { return; }
let key = sortedDirectedKeys[sortedDirectedKeysOffset + index];
let sourceRow = key >> ROW_BITS;
let neighborRow = key & ((1u << ROW_BITS) - 1u);
neighbors[neighborsOffset + index] = neighborRow;
if (sourceRow < neighborRow) {
  let pairStart = pairOffsets[pairOffsetsOffset + sourceRow];
  let pairEnd = min(pairOffsets[pairOffsetsOffset + sourceRow + 1u], pairCount);
  // Within this CSR row all backward neighbors precede every forward neighbor.
  let forwardStart = offsets[offsetsOffset + sourceRow + 1u] - (pairEnd - pairStart);
  let destination = pairStart + index - forwardStart;
  leftRows[leftRowsOffset + destination] = sourceRow;
  rightRows[rightRowsOffset + destination] = neighborRow;
}
`;
