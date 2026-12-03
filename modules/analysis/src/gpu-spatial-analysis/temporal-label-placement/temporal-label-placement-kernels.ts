// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_LABEL_COUNT,
  GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_PRIORITY_TIER,
  TEMPORAL_LABEL_OPACITY_UNITS,
  TEMPORAL_LABEL_PARAMETER_OFFSET
} from './temporal-label-placement-parameters';

const TRANSITION_GROUP_SIZE =
  GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_LABEL_COUNT *
  (GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_PRIORITY_TIER + 1);

/** Control offsets, packed row flags, and the ordered transition keys and codes. */
export const TEMPORAL_LABEL_CONSTANTS_WGSL = /* wgsl */ `
const CAN_RESOLVE = 0u;
const FRAME_OVERFLOW = 1u;
const TEMPORAL_ROUNDS = 2u;
const ROUND_ARMED = 3u;
const USE_SHORTLIST = 4u;
const USE_PROTECTED = 5u;

const ROW_VISIBLE = 1u;
const ROW_INVALID = 2u;
const FOOTPRINT_PRECISION_LOSS = 2u;
const GEOMETRY_SHIFT = 8u;
const NO_TRANSITION = 0u;
const APPEARANCE = 1u;
const DISAPPEARANCE = 2u;
const DEFERRED = 3u;
const DEPARTURE_KEYS = ${TRANSITION_GROUP_SIZE}u;
const UNCHANGED_KEYS = 2u * DEPARTURE_KEYS;
const SLOT_KEY_COUNT = ${GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_LABEL_COUNT}u;
const MAXIMUM_PRIORITY_TIER = ${GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_PRIORITY_TIER}u;
const OPACITY_UNITS = ${TEMPORAL_LABEL_OPACITY_UNITS}u;
const GHOST_BIT = 8u;
const DRAW_SLOT_MASK = 7u;
const DRAW_POSITION_SHIFT = 4u;
`;

export const TEMPORAL_PARAMETER_WGSL = /* wgsl */ `
fn getOpacityIncrease() -> f32 { return parameters[parametersOffset + ${TEMPORAL_LABEL_PARAMETER_OFFSET.opacityIncrease}u]; }
fn getOpacityDecrease() -> f32 { return parameters[parametersOffset + ${TEMPORAL_LABEL_PARAMETER_OFFSET.opacityDecrease}u]; }
fn getShowThreshold() -> f32 { return parameters[parametersOffset + ${TEMPORAL_LABEL_PARAMETER_OFFSET.showThreshold}u]; }
fn getHideThreshold() -> f32 { return parameters[parametersOffset + ${TEMPORAL_LABEL_PARAMETER_OFFSET.hideThreshold}u]; }
fn getAppearanceBudget() -> f32 { return parameters[parametersOffset + ${TEMPORAL_LABEL_PARAMETER_OFFSET.maximumAppearances}u]; }
fn getDisappearanceBudget() -> f32 { return parameters[parametersOffset + ${TEMPORAL_LABEL_PARAMETER_OFFSET.maximumDisappearances}u]; }

fn fractionKey(value: f32) -> u32 {
  let bits = bitcast<u32>(value);
  return select(bits, 0u, (bits & 0x7fffffffu) == 0u);
}

fn isFraction(value: f32) -> bool {
  // Valid fractions have positive float32 ordering, with either sign of zero allowed.
  return fractionKey(value) <= 0x3f800000u;
}

fn isTransitionBudget(value: f32) -> bool {
  let bits = fractionKey(value);
  return bits <= bitcast<u32>(f32(SLOT_KEY_COUNT)) &&
    bits == bitcast<u32>(f32(u32(value)));
}

fn temporalParametersAreUsable(lattice: Lattice) -> bool {
  return parametersAreUsable(lattice) && getRefinementStep() == 0.0 &&
    isFraction(getOpacityIncrease()) && isFraction(getOpacityDecrease()) &&
    isFraction(getShowThreshold()) && isFraction(getHideThreshold()) &&
    fractionKey(getHideThreshold()) <= fractionKey(getShowThreshold()) &&
    isTransitionBudget(getAppearanceBudget()) && isTransitionBudget(getDisappearanceBudget());
}
`;

/** Candidate records contain historical and fresh slot-plus-one, rank, and visibility/live bits. */
export function getTemporalPriorityWGSL(protectIncumbents: boolean, ghosts: boolean): string {
  if (ghosts) {
    return /* wgsl */ `fn outranks(first: u32, second: u32) -> bool { return first < second; }`;
  }
  return /* wgsl */ `
fn outranks(first: u32, second: u32) -> bool {
  let firstRank = candidateInfo[candidateInfoOffset + 4u * first + 2u];
  let secondRank = candidateInfo[candidateInfoOffset + 4u * second + 2u];
  ${
    protectIncumbents
      ? `
  if ((firstRank & 1u) != (secondRank & 1u)) { return (firstRank & 1u) != 0u; }
  `
      : ''
  }
  return firstRank > secondRank || (firstRank == secondRank && first < second);
}
`;
}

export const CHOOSE_TEMPORAL_POSITION_WGSL = /* wgsl */ `
fn chooseTemporalPosition(row: u32, packed: u32, lattice: Lattice) -> u32 {
  let live = packed & 0xffu;
  let word = candidateInfoOffset + 4u * row;
  let historical = candidateInfo[word];
  let fresh = candidateInfo[word + 1u];
  var slot = firstTrailingBit(live);
  if (fresh != 0u && (live & candidateBit(fresh - 1u)) != 0u) {
    slot = fresh - 1u;
  }
  if ((candidateInfo[word + 2u] & 1u) != 0u &&
      historical != 0u && (live & candidateBit(historical - 1u)) != 0u) {
    slot = historical - 1u;
  }
  return select(slot, packed, waitsForHigherPriority(row, loadBox(row * CANDIDATE_COUNT + slot), lattice));
}
`;

export const TRANSITION_KEYS_WGSL = /* wgsl */ `
let rank = candidateInfo[candidateInfoOffset + 4u * index + 2u];
let admitted = (rank & 1u) != 0u;
let tier = rank / 2u;
let packed = states[statesOffset + index];
var key = UNCHANGED_KEYS + index;
if (control[controlOffset + CAN_RESOLVE] != 0u && !admitted && packed < CANDIDATE_COUNT) {
  key = (MAXIMUM_PRIORITY_TIER - tier) * SLOT_KEY_COUNT + index;
}
`;

export const UPDATE_HISTORY_WGSL = /* wgsl */ `
let historyWord = historyOffset + 4u * index;
let oldOpacity = min(history[historyWord + 2u], OPACITY_UNITS);
if (control[controlOffset + CAN_RESOLVE] == 0u) {
  opacityOutput[opacityOutputOffset + index] = f32(oldOpacity) / f32(OPACITY_UNITS);
  drawCandidates[drawCandidatesOffset + index] = 0u;
  return;
}
let candidateWord = candidateInfoOffset + 4u * index;
let previousSlot = candidateInfo[candidateWord];
let chosen = states[statesOffset + index];
let decision = transitionCodes[transitionCodesOffset + index];
var admitted = history[historyWord + 1u] != 0u;
if (decision == APPEARANCE) { admitted = true; }
if (decision == DISAPPEARANCE) { admitted = false; }
let step = u32(floor(select(getOpacityDecrease(), getOpacityIncrease(), admitted) * f32(OPACITY_UNITS)));
let opacity = select(oldOpacity - min(oldOpacity, step), min(oldOpacity + step, OPACITY_UNITS), admitted);
var position = history[historyWord];
var draw = 0u;
if (admitted && chosen < CANDIDATE_COUNT) {
  position = POSITIONS[chosen] + 1u;
  draw = (position << DRAW_POSITION_SHIFT) | chosen;
} else if (previousSlot != 0u) {
  draw = (position << DRAW_POSITION_SHIFT) | GHOST_BIT | (previousSlot - 1u);
}
if (!admitted && opacity == 0u) { position = 0u; }
history[historyWord] = position;
history[historyWord + 1u] = select(0u, 1u, admitted);
history[historyWord + 2u] = opacity;
history[historyWord + 3u] = candidateInfo[candidateWord + 3u] & ROW_VISIBLE;
opacityOutput[opacityOutputOffset + index] = f32(opacity) / f32(OPACITY_UNITS);
drawCandidates[drawCandidatesOffset + index] = select(0u, draw, opacity != 0u);
`;

/** Remove ghosts blocked by obstacles or committed primary placements before ghost priority rounds. */
export const GHOST_ELIGIBILITY_WGSL = /* wgsl */ `
fn ghostHasClearPrimary(row: u32, box: vec4f, lattice: Lattice) -> bool {
  let bounds = getCellBounds(lattice, box.xy);
  for (var gridRow = bounds.y; gridRow <= bounds.w; gridRow++) {
    for (var column = bounds.x; column <= bounds.z; column++) {
      let cell = cellOffsetsOffset + gridRow * GRID_SIZE + column;
      let start = cellOffsets[cell];
      let end = min(cellOffsets[cell + 1u], start + MAXIMUM_CELL_OCCUPANCY);
      for (var cursor = start; cursor < end; cursor++) {
        let other = objectIds[objectIdsOffset + cursor];
        if (other >= OBSTACLE_START) {
          if (boxesOverlap(box, loadBox(other))) { return false; }
          continue;
        }
        let otherRow = other / CANDIDATE_COUNT;
        if (otherRow == row) { continue; }
        let draw = drawCandidates[drawCandidatesOffset + otherRow];
        if (draw == 0u || (draw & GHOST_BIT) != 0u ||
            (draw & DRAW_SLOT_MASK) != other % CANDIDATE_COUNT) { continue; }
        if (boxesOverlap(box, loadBox(other))) { return false; }
      }
    }
  }
  return true;
}
`;

export const PUBLISH_DRAW_WGSL = /* wgsl */ `
let draw = drawCandidates[drawCandidatesOffset + index];
var chosen = NOT_PLACED;
var box = vec4f(getNaN());
let slot = draw & DRAW_SLOT_MASK;
if (draw != 0u && ((draw & GHOST_BIT) == 0u || ghostStates[ghostStatesOffset + index] == slot)) {
  chosen = (draw >> DRAW_POSITION_SHIFT) - 1u;
  box = loadBox(index * CANDIDATE_COUNT + slot);
}
chosenOutput[chosenOutputOffset + index] = chosen;
storeOutputBox(index, box);
validityOutput[validityOutputOffset + index] = select(0u, 1u, chosen != NOT_PLACED);
`;
