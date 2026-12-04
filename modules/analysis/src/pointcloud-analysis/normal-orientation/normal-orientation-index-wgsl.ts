// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export function getNormalOrientationIndexDeclarations(capacity: number): string {
  return /* wgsl */ `
const INDEX_CAPACITY: u32 = ${capacity}u;
const INDEX_AXIS: u32 = 5u;
const INDEX_CANDIDATE_OVERFLOW: u32 = 6u;
`;
}

// Invert the shared ordered key in integer storage, preserving subnormal coordinate words.
export const NORMAL_ORIENTATION_AXIS_DECODE_WGSL = /* wgsl */ `
fn getOrientationAxisWord(key: u32) -> u32 {
  return select(~key, key ^ FLIP, (key & FLIP) != 0u);
}
`;

export const NORMAL_ORIENTATION_INDEX_WINDOWS_BODY = /* wgsl */ `
let sourceRow = sortedRows[sortedRowsOffset + index];
indexRows[indexRowsOffset + POINT_COUNT + sourceRow] = index;
let first = index + 1u;
indexRows[indexRowsOffset + index] = first;
let radiusWord = atomicLoad(&state[stateOffset + RADIUS_WORD]);
if (radiusWord == NONE || sortedKeys[sortedKeysOffset + index] == NONE) { return; }
let axis = atomicLoad(&state[stateOffset + INDEX_AXIS]);
let coordinate = readPositionWords(sourceRow)[axis];
var squaredRadius: ForestSquaredDistance;
if (radiusWord != 0x7f800000u) {
  addForestSquaredAxis(&squaredRadius, radiusWord, 0u);
}
// Look one row past capacity. All later valid keys are at least as far along this axis.
// Squared axis separation is a lower bound for squared XYZ separation, including at zero.
var lower = first;
var upper = min(POINT_COUNT, first + INDEX_CAPACITY + 1u);
while (lower < upper) {
  let middle = lower + (upper - lower) / 2u;
  let key = sortedKeys[sortedKeysOffset + middle];
  var within = key != NONE;
  if (within && radiusWord != 0x7f800000u) {
    var squared: ForestSquaredDistance;
    addForestSquaredAxis(&squared, coordinate, getOrientationAxisWord(key));
    within = compareForestSquaredDistances(&squared, &squaredRadius) <= 0i;
  }
  if (within) { lower = middle + 1u; }
  else { upper = middle; }
}
indexRows[indexRowsOffset + index] = lower;
if (lower - first > INDEX_CAPACITY) {
  atomicOr(&state[stateOffset + INDEX_CANDIDATE_OVERFLOW], 1u);
}
`;

export const NORMAL_ORIENTATION_READ_INDEXED_ENDPOINTS_WGSL = /* wgsl */ `
fn readEdgeEndpoints(slot: u32) -> vec2u {
  let firstRank = slot / INDEX_CAPACITY;
  let secondRank = firstRank + 1u + slot % INDEX_CAPACITY;
  let first = sortedRows[sortedRowsOffset + firstRank];
  let second = sortedRows[sortedRowsOffset + secondRank];
  return vec2u(min(first, second), max(first, second));
}
`;

export const NORMAL_ORIENTATION_READ_INDEXED_SLOT_WGSL = /* wgsl */ `
fn getIndexedEdgeSlot(endpointKey: u32) -> u32 {
  let firstRank = indexRows[indexRowsOffset + POINT_COUNT + endpointKey / POINT_COUNT];
  let secondRank = indexRows[indexRowsOffset + POINT_COUNT + endpointKey % POINT_COUNT];
  let earlier = min(firstRank, secondRank);
  let later = max(firstRank, secondRank);
  return earlier * INDEX_CAPACITY + (later - earlier - 1u);
}
`;

export const NORMAL_ORIENTATION_GUARD_INDEXED_EDGE_WGSL = /* wgsl */ `
let firstRank = index / INDEX_CAPACITY;
let secondRank = firstRank + 1u + index % INDEX_CAPACITY;
if (secondRank >= indexRows[indexRowsOffset + firstRank]) { return; }
`;
