// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getExactFloat32ProductWGSL} from '../../analysis-core/kernels/exact-float32-product-wgsl';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {EXACT_ROUTE_COST_ROUND_WGSL} from '../vehicle-relocation/exact-route-cost-rounding-wgsl';
import {
  GPU_NETWORK_STOP_TOUR_MAXIMUM_TWO_OPT_STOP_COUNT,
  STOP_TOUR_RECORD_WORD_COUNT,
  STOP_TOUR_REDUCTION_FAN_IN,
  STOP_TOUR_STATE_WORD_COUNT,
  STOP_TOUR_SUM_WORD_COUNT
} from './stop-tour-parameters';

export const STOP_TOUR_LAYOUT_WGSL = /* wgsl */ `
const NONE: u32 = 0xffffffffu;
const INFINITY_BITS: u32 = 0x7f800000u;
const READY_WORD: u32 = 0u;
const ITERATION_WORD: u32 = 1u;
const CONVERGED_WORD: u32 = 2u;
const BEST_WORD: u32 = 3u;
const ORDER_WORD: u32 = ${STOP_TOUR_STATE_WORD_COUNT}u;
const SUM_WORDS: u32 = ${STOP_TOUR_SUM_WORD_COUNT}u;
const SCORE_WORDS: u32 = ${STOP_TOUR_RECORD_WORD_COUNT}u;
`;

export const STOP_TOUR_SCORE_WGSL = /* wgsl */ `
${STOP_TOUR_LAYOUT_WGSL}
alias TourSum = array<u32, ${STOP_TOUR_SUM_WORD_COUNT}>;
struct TourScore {
  sum: TourSum,
  key: u32,
}

fn missingTourScore() -> TourScore {
  var empty: TourSum;
  return TourScore(empty, NONE);
}

fn betterTourScore(candidate: TourScore, best: TourScore) -> bool {
  if (candidate.key == NONE) { return false; }
  if (best.key == NONE) { return true; }
  // contract-allow: compares the fixed nine-word exact cost from most to least significant.
  for (var remaining = SUM_WORDS; remaining > 0u; remaining--) {
    let word = remaining - 1u;
    if (candidate.sum[word] != best.sum[word]) {
      return candidate.sum[word] < best.sum[word];
    }
  }
  return candidate.key < best.key;
}
`;

export const STOP_TOUR_RECORDS_WGSL = /* wgsl */ `
fn loadTourScore(scoreIndex: u32) -> TourScore {
  let base = recordsOffset + scoreIndex * SCORE_WORDS;
  var score: TourScore;
  // contract-allow: loads the fixed nine-word cost of one candidate.
  for (var word = 0u; word < SUM_WORDS; word++) {
    score.sum[word] = records[base + word];
  }
  score.key = records[base + SUM_WORDS];
  return score;
}

fn storeTourScore(scoreIndex: u32, score: TourScore) {
  let base = recordsOffset + scoreIndex * SCORE_WORDS;
  // contract-allow: stores the fixed nine-word cost of one candidate.
  for (var word = 0u; word < SUM_WORDS; word++) {
    records[base + word] = score.sum[word];
  }
  records[base + SUM_WORDS] = score.key;
}
`;

export const STOP_TOUR_STORE_BEST_WGSL = /* wgsl */ `
fn storeBestTourScore(score: TourScore) {
  // contract-allow: stores a fixed nine-word cost and one key.
  for (var word = 0u; word < SUM_WORDS; word++) {
    state[stateOffset + BEST_WORD + word] = score.sum[word];
  }
  state[stateOffset + BEST_WORD + SUM_WORDS] = score.key;
}
`;

export function getStopTourArcWGSL(stopCount: number, transpose: boolean): string {
  return /* wgsl */ `
const STOP_COUNT: u32 = ${stopCount}u;
const END_STOP: u32 = ${stopCount - 1}u;
${UINT64_WGSL}
${getExactFloat32ProductWGSL(STOP_TOUR_SUM_WORD_COUNT)}

fn getArcBits(sourceRow: u32, destinationRow: u32) -> u32 {
  let bits = arcCosts[arcCostsOffset + ${
    transpose
      ? 'destinationRow * STOP_COUNT + sourceRow'
      : 'sourceRow * STOP_COUNT + destinationRow'
  }];
  let magnitude = bits & 0x7fffffffu;
  if (magnitude == 0u) { return 0u; }
  return select(bits, INFINITY_BITS, bits >= INFINITY_BITS);
}

fn addArcCost(sum: ptr<function, TourSum>, bits: u32) {
  if (bits == 0u) { return; }
  // Reuse the shared shifted-magnitude add with a single significand in units of 2^-149.
  addExactShiftedMagnitude(sum, vec3u(getExactFloat32Significand(bits), 0u, 0u),
    getExactFloat32Shift(bits), false);
}
`;
}

export const STOP_TOUR_SCORE_ROUTE_WGSL = /* wgsl */ `
fn getReversedStop(position: u32, firstPosition: u32, lastPosition: u32) -> u32 {
  if (position >= firstPosition && position <= lastPosition) {
    return state[stateOffset + ORDER_WORD + firstPosition + lastPosition - position];
  }
  return state[stateOffset + ORDER_WORD + position];
}

fn scoreTour(firstPosition: u32, lastPosition: u32, moveKey: u32) -> TourScore {
  var sum: TourSum;
  var previousStop = 0u;
  // contract-allow: visits at most ${GPU_NETWORK_STOP_TOUR_MAXIMUM_TWO_OPT_STOP_COUNT - 1} directed legs of one reversal.
  for (var position = 1u; position < STOP_COUNT; position++) {
    let nextStop = getReversedStop(position, firstPosition, lastPosition);
    let arc = getArcBits(previousStop, nextStop);
    if (arc == INFINITY_BITS) { return missingTourScore(); }
    addArcCost(&sum, arc);
    previousStop = nextStop;
  }
  return TourScore(sum, moveKey);
}
`;

export const STOP_TOUR_EXACT_LAYER_WGSL = /* wgsl */ `
override SUBSET_SIZE: u32;
const SUBSET_STRIDE = END_STOP;
const INTERIOR_COUNT: u32 = u32(STOP_COUNT - 2u);

fn getSubsetIndex(remaining: u32, currentStop: u32) -> u32 {
  return remaining * SUBSET_STRIDE + currentStop;
}
`;

export const STOP_TOUR_EXACT_LAYER_BODY = /* wgsl */ `
  if (state[stateOffset + READY_WORD] == 0u) { return; }
  let remaining = index / SUBSET_STRIDE;
  let currentStop = index % SUBSET_STRIDE;
  if (countOneBits(remaining) != SUBSET_SIZE) { return; }
  if (currentStop > 0u) {
    if (((1u << (currentStop - 1u)) & remaining) != 0u) { return; }
  }
  var best = missingTourScore();
  if (remaining == 0u) {
    let arc = getArcBits(currentStop, END_STOP);
    if (arc != INFINITY_BITS) {
      var sum: TourSum;
      addArcCost(&sum, arc);
      best = TourScore(sum, END_STOP);
    }
  } else {
    // contract-allow: at most ten interior stops contribute predecessor-layer candidates.
    for (var nextStop = 1u; nextStop <= INTERIOR_COUNT; nextStop++) {
      let stopBit = 1u << (nextStop - 1u);
      if ((remaining & stopBit) == 0u) { continue; }
      let arc = getArcBits(currentStop, nextStop);
      if (arc == INFINITY_BITS) { continue; }
      let suffix = loadTourScore(getSubsetIndex(remaining ^ stopBit, nextStop));
      if (suffix.key == NONE) { continue; }
      var sum = suffix.sum;
      addArcCost(&sum, arc);
      let candidate = TourScore(sum, nextStop);
      if (betterTourScore(candidate, best)) { best = candidate; }
    }
  }
  storeTourScore(index, best);
`;

export const STOP_TOUR_REDUCE_BODY = /* wgsl */ `
  var best = missingTourScore();
  let firstScore = index * ${STOP_TOUR_REDUCTION_FAN_IN}u;
  // contract-allow: fixed fan-in of at most 16 exact composite scores per reduction step.
  for (var offset = 0u; offset < ${STOP_TOUR_REDUCTION_FAN_IN}u; offset++) {
    let scoreIndex = firstScore + offset;
    if (scoreIndex >= INPUT_COUNT) { break; }
    let candidate = loadTourScore(INPUT_BASE + scoreIndex);
    if (betterTourScore(candidate, best)) { best = candidate; }
  }
  storeTourScore(OUTPUT_BASE + index, best);
`;

export const STOP_TOUR_ROUND_COST_WGSL = /* wgsl */ `
${EXACT_ROUTE_COST_ROUND_WGSL}
fn roundTourCost() -> u32 {
  var magnitude: array<u32, SUM_WORDS>;
  // contract-allow: loads the nine words of the exact route cost.
  for (var word = 0u; word < SUM_WORDS; word++) {
    magnitude[word] = state[stateOffset + BEST_WORD + word];
  }
  return roundExactRouteCostMagnitude(&magnitude);
}
`;
