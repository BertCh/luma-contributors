// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';

export const PARETO_FLOAT32_WORDS_WGSL = /* wgsl */ `
fn getParetoFloatWord(key: u32) -> u32 {
  return select(~key, key ^ 0x80000000u, (key & 0x80000000u) != 0u);
}

fn getParetoSignificand(word: u32) -> u32 {
  let normal = (word & 0x7f800000u) != 0u;
  return (word & 0x7fffffu) | select(0u, 0x800000u, normal);
}
`;

export const DOMINANCE_TILE_WIDTH = 8;
export const PARETO_WORKGROUP_SIZE = DOMINANCE_TILE_WIDTH ** 2;

export const PARETO_STATE_WGSL = /* wgsl */ `
const VALID_COUNT: u32 = 0u;
const UNRESOLVED_COUNT: u32 = 1u;
const ITERATION_COUNT: u32 = 2u;
const FRONTIER_COUNT: u32 = 3u;
`;

// The same strict dominance rule consumes workgroup tiles in the counting pass
// and reads the original ordered keys directly in the peel pass.
function getDominanceWGSL(firstKey: string, secondKey: string): string {
  return /* wgsl */ `
fn dominates(first: u32, second: u32) -> bool {
  var strictlyBetter = false;
  for (var objective = 0u; objective < OBJECTIVE_COUNT; objective++) {
    let firstValue = ${firstKey};
    let secondValue = ${secondKey};
    if (firstValue > secondValue) { return false; }
    strictlyBetter = strictlyBetter || firstValue < secondValue;
  }
  return strictlyBetter;
}`;
}

export const INITIALIZE_PARETO_ROWS_WGSL = /* wgsl */ `
${PARETO_STATE_WGSL}
`;

export function getInitializeParetoRowsBody(hasMask: boolean): string {
  return /* wgsl */ `
var eligible = ${hasMask ? 'mask[maskOffset + index] != 0u' : 'true'};
let base = index * OBJECTIVE_COUNT;
for (var objective = 0u; objective < OBJECTIVE_COUNT; objective++) {
  let value = objectives[objectivesOffset + base + objective];
  let directionBits = parameters[parametersOffset + objective];
  eligible = eligible && (value & 0x7fffffffu) < 0x7f800000u &&
    (directionBits == 0x3f800000u || directionBits == 0xbf800000u);
  let directedBits = value ^ (directionBits & 0x80000000u);
  // Collapse both signed zeros to the same key. Integer order retains subnormals.
  let orderedBits = select(directedBits, 0u, (directedBits & 0x7fffffffu) == 0u);
  orderKeys[orderKeysOffset + base + objective] = 
    select(orderedBits ^ 0x80000000u, ~orderedBits, (orderedBits >> 31u) != 0u);
}
validity[validityOffset + index] = u32(eligible);
rank[rankOffset + index] = MISSING;
dominanceCount[dominanceCountOffset + index] = 0u;
if (eligible) { atomicAdd(&state[stateOffset + VALID_COUNT], 1u); }
`;
}

export function getDominanceTileDeclarations(objectiveCount: number, rowCount: number): string {
  const tileElementCount = DOMINANCE_TILE_WIDTH * objectiveCount;
  return /* wgsl */ `
const TILE_WIDTH: u32 = ${DOMINANCE_TILE_WIDTH}u;
const TILE_COUNT: u32 = ${Math.ceil(rowCount / DOMINANCE_TILE_WIDTH)}u;
const TILE_ELEMENT_COUNT: u32 = ${tileElementCount}u;
var<workgroup> firstTile: array<u32, ${tileElementCount}>;
var<workgroup> secondTile: array<u32, ${tileElementCount}>;
var<workgroup> tileCounts: array<atomic<u32>, ${DOMINANCE_TILE_WIDTH}>;
${getDominanceWGSL(
  'firstTile[first * OBJECTIVE_COUNT + objective]',
  'secondTile[second * OBJECTIVE_COUNT + objective]'
)}
`;
}

export const COUNT_PARETO_DOMINANCE_WGSL = /* wgsl */ `
if (workgroupIndex >= TILE_COUNT * TILE_COUNT) { return; }
let firstStart = (workgroupIndex / TILE_COUNT) * TILE_WIDTH;
let secondStart = (workgroupIndex % TILE_COUNT) * TILE_WIDTH;
for (var element = localInvocationIndex; element < TILE_ELEMENT_COUNT; element += ${PARETO_WORKGROUP_SIZE}u) {
  let row = element / OBJECTIVE_COUNT;
  let objective = element % OBJECTIVE_COUNT;
  if (firstStart + row < ROW_COUNT) {
    firstTile[element] = orderKeys[orderKeysOffset + (firstStart + row) * OBJECTIVE_COUNT + objective];
  }
  if (secondStart + row < ROW_COUNT) {
    secondTile[element] = orderKeys[orderKeysOffset + (secondStart + row) * OBJECTIVE_COUNT + objective];
  }
}
if (localInvocationIndex < TILE_WIDTH) { atomicStore(&tileCounts[localInvocationIndex], 0u); }
workgroupBarrier();
let first = localInvocationIndex / TILE_WIDTH;
let second = localInvocationIndex % TILE_WIDTH;
if (firstStart + first < ROW_COUNT && secondStart + second < ROW_COUNT) {
  if (validity[validityOffset + firstStart + first] != 0u &&
      validity[validityOffset + secondStart + second] != 0u && dominates(first, second)) {
    atomicAdd(&tileCounts[second], 1u);
  }
}
workgroupBarrier();
if (localInvocationIndex < TILE_WIDTH && secondStart + localInvocationIndex < ROW_COUNT) {
  let count = atomicLoad(&tileCounts[localInvocationIndex]);
  if (count != 0u) {
    atomicAdd(&dominanceCount[dominanceCountOffset + secondStart + localInvocationIndex], count);
  }
}
`;

export const MARK_PARETO_FRONT_WGSL = /* wgsl */ `
if (validity[validityOffset + index] != 0u && rank[rankOffset + index] == MISSING &&
    pending[pendingOffset + index] == 0u) {
  rank[rankOffset + index] = atomicLoad(&state[stateOffset + ITERATION_COUNT]);
  let slot = atomicAdd(&state[stateOffset + FRONTIER_COUNT], 1u);
  frontier[frontierOffset + slot] = index;
}
`;

export const REMOVE_PARETO_FRONT_DECLARATIONS = getDominanceWGSL(
  'orderKeys[orderKeysOffset + first * OBJECTIVE_COUNT + objective]',
  'orderKeys[orderKeysOffset + second * OBJECTIVE_COUNT + objective]'
);

export const REMOVE_PARETO_FRONT_WGSL = /* wgsl */ `
let slot = index / ROW_COUNT;
let row = index % ROW_COUNT;
// The active dispatch rounds up to whole workgroups.
if (slot >= state[stateOffset + FRONTIER_COUNT] ||
    validity[validityOffset + row] == 0u || rank[rankOffset + row] != MISSING) { return; }
let dominator = frontier[frontierOffset + slot];
if (dominates(dominator, row)) {
  atomicSub(&pending[pendingOffset + row], 1u);
}
`;

const PARETO_CROWDING_STORAGE_WGSL = /* wgsl */ `
// Distances are nonnegative, so the scratch word can use its sign bit to track underflow.
const CROWDING_UNDERFLOW: u32 = 0x80000000u;
const CROWDING_DISTANCE_MASK: u32 = 0x7fffffffu;
`;

export const PARETO_CROWDING_DECLARATIONS = /* wgsl */ `
${PARETO_CROWDING_STORAGE_WGSL}
const INFINITE_DISTANCE: u32 = 0x7f800000u;
${PARETO_FLOAT32_WORDS_WGSL}
// Rescale all four values by the same power of two. Decoding the integer significand
// first keeps very small input values usable on adapters that flush f32 subnormals.
fn getCrowdingValue(bits: u32, largestExponent: u32) -> f32 {
  let exponent = (bits >> 23u) & 0xffu;
  let significand = getParetoSignificand(bits);
  let scaled = ldexp(f32(significand), i32(max(exponent, 1u)) - i32(max(largestExponent, 1u)) - 23);
  return select(scaled, -scaled, (bits & 0x80000000u) != 0u);
}

fn getFrontWord(position: u32) -> u32 {
  let row = frontRows[frontRowsOffset + position];
  return getParetoFloatWord(orderKeys[orderKeysOffset + row * OBJECTIVE_COUNT + OBJECTIVE_INDEX]);
}

fn isCrowdingZeroOrSubnormal(value: f32) -> bool {
  return (bitcast<u32>(value) & CROWDING_DISTANCE_MASK) < 0x00800000u;
}
`;

export const ACCUMULATE_PARETO_CROWDING_WGSL = /* wgsl */ `
let frontRank = frontKeys[frontKeysOffset + index];
if (frontRank == MISSING) { return; }
let row = frontRows[frontRowsOffset + index];
let distanceBits = crowding[crowdingOffset + row];
if (distanceBits == INFINITE_DISTANCE) { return; }
let first = bounds[boundsOffset + 2u * frontRank];
let last = bounds[boundsOffset + 2u * frontRank + 1u];
let minimum = getFrontWord(first);
let maximum = getFrontWord(last);
if (last - first < 2u) {
  crowding[crowdingOffset + row] = INFINITE_DISTANCE;
} else if (minimum != maximum) {
  if (index == first || index == last) {
    crowding[crowdingOffset + row] = INFINITE_DISTANCE;
  } else {
    let magnitude = max(minimum & CROWDING_DISTANCE_MASK, maximum & CROWDING_DISTANCE_MASK);
    let exponent = magnitude >> 23u;
    let span = getCrowdingValue(maximum, exponent) - getCrowdingValue(minimum, exponent);
    let previousWord = getFrontWord(index - 1u);
    let nextWord = getFrontWord(index + 1u);
    let previousValue = getCrowdingValue(previousWord, exponent);
    let nextValue = getCrowdingValue(nextWord, exponent);
    let contribution = (nextValue - previousValue) / span;
    let mayUnderflow = previousWord != nextWord && (
      isCrowdingZeroOrSubnormal(contribution) ||
      (previousWord != 0u && isCrowdingZeroOrSubnormal(previousValue)) ||
      (nextWord != 0u && isCrowdingZeroOrSubnormal(nextValue))
    );
    let sum = bitcast<f32>(distanceBits & CROWDING_DISTANCE_MASK) + contribution;
    let flags = (distanceBits & CROWDING_UNDERFLOW) | select(0u, CROWDING_UNDERFLOW, mayUnderflow);
    crowding[crowdingOffset + row] = (bitcast<u32>(sum) & CROWDING_DISTANCE_MASK) | flags;
  }
}
`;

export const PUBLISH_PARETO_CROWDING_DECLARATIONS = /* wgsl */ `
${GET_NAN_WGSL}
${PARETO_CROWDING_STORAGE_WGSL}
// Allow for up to 16 tiny gaps and a 24-bit significand before reporting underflow.
const CROWDING_UNDERFLOW_REPORT_LIMIT: u32 = 0x0f000000u; // 2^-97
`;

export const PUBLISH_PARETO_CROWDING_WGSL = /* wgsl */ `
let word = crowding[crowdingOffset + index];
let distanceBits = word & CROWDING_DISTANCE_MASK;
let underflow = (word & CROWDING_UNDERFLOW) != 0u && distanceBits < CROWDING_UNDERFLOW_REPORT_LIMIT;
crowdingDistance[crowdingDistanceOffset + index] = select(
  bitcast<f32>(distanceBits), getNaN(), underflow || rank[rankOffset + index] == MISSING
);
`;
