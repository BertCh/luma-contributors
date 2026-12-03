// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {FACILITY_EXACT_SUM_WGSL, FACILITY_SUM_WORD_COUNT} from './sparse-facility-exact-sum';
import {REACHABLE_COST_WGSL} from './sparse-facility-kernels';
import {SPARSE_FACILITY_WORKGROUP_SIZE as WORKGROUP_SIZE} from './sparse-facility-location-parameters';

export const FACILITY_SCORE_WORD_COUNT = 2 * FACILITY_SUM_WORD_COUNT;
export const FACILITY_SWAP_RECORD_WORD_COUNT = FACILITY_SCORE_WORD_COUNT + 1;

export function getFacilityWinnerBlockCounts(recordCount: number): number[] {
  const counts = [Math.ceil(recordCount / WORKGROUP_SIZE)];
  while (counts[counts.length - 1] > 1) {
    counts.push(Math.ceil(counts[counts.length - 1] / WORKGROUP_SIZE));
  }
  return counts;
}

/**
 * Compare exact served-weight changes first, then exact weighted-distance improvements.
 * Finite distances and weights are bounded by 2^39 and the row count by 2^20.
 */
export function getFacilityScoreWGSL(pMedian: boolean): string {
  return /* wgsl */ `
${REACHABLE_COST_WGSL}
${FACILITY_EXACT_SUM_WGSL}
const WORKGROUP_SIZE: u32 = ${WORKGROUP_SIZE}u;
struct FacilityScore { reach: FacilitySum, cost: FacilitySum }

fn addFacilityScore(first: FacilityScore, second: FacilityScore) -> FacilityScore {
  return FacilityScore(addFacilitySum(first.reach, second.reach), addFacilitySum(first.cost, second.cost));
}
fn compareFacilityScore(first: FacilityScore, second: FacilityScore) -> i32 {
  let reach = compareFacilitySum(first.reach, second.reach);
  if (reach != 0) { return reach; }
  return compareFacilitySum(first.cost, second.cost);
}
// Score increases when a row becomes served or its weighted distance falls.
fn accumulateFacilityChange(score: FacilityScore, before: f32, after: f32, weight: f32) -> FacilityScore {
  var result = score;
  if (bitcast<u32>(before) == bitcast<u32>(after) || (bitcast<u32>(weight) & 0x7fffffffu) == 0u) { return result; }
  let servedBefore = isReachable(before);
  let servedAfter = isReachable(after);
  if (servedBefore != servedAfter) {
    let contribution = encodeFacilityMagnitude(weight);
    if (servedAfter) {
      result.reach = addFacilitySum(result.reach, contribution);
    } else {
      result.reach = subtractFacilitySum(result.reach, contribution);
    }
  }
  ${
    pMedian
      ? `if (servedBefore) {
    result.cost = addFacilitySum(result.cost, encodeFacilityProduct(before, weight));
  }
  if (servedAfter) {
    result.cost = subtractFacilitySum(result.cost, encodeFacilityProduct(after, weight));
  }`
      : ''
  }
  return result;
}
`;
}

export const FACILITY_SCORE_SUM_TREE_WGSL = `
var<workgroup> facilityPartials: array<FacilityScore, ${WORKGROUP_SIZE}>;
fn sumFacilityWorkgroup(lane: u32, score: FacilityScore) {
  facilityPartials[lane] = score;
  workgroupBarrier();
  for (var stride = WORKGROUP_SIZE / 2u; stride != 0u; stride /= 2u) {
    if (lane < stride) {
      facilityPartials[lane] = addFacilityScore(facilityPartials[lane], facilityPartials[lane + stride]);
    }
    workgroupBarrier();
  }
}
`;

export function getLoadFacilityScoreWGSL(binding: string, functionName: string): string {
  return `fn ${functionName}(base: u32) -> FacilityScore {
  var score: FacilityScore;
  for (var word = 0u; word < SUM_WORD_COUNT; word++) {
    score.reach[word] = ${binding}[${binding}Offset + base + word];
    score.cost[word] = ${binding}[${binding}Offset + base + SUM_WORD_COUNT + word];
  }
  return score;
}`;
}

export function getStoreFacilityScoreWGSL(binding: string, functionName: string): string {
  return `fn ${functionName}(base: u32, score: FacilityScore) {
  for (var word = 0u; word < SUM_WORD_COUNT; word++) {
    ${binding}[${binding}Offset + base + word] = score.reach[word];
    ${binding}[${binding}Offset + base + SUM_WORD_COUNT + word] = score.cost[word];
  }
}`;
}

export const FACILITY_WINNER_TREE_WGSL = /* wgsl */ `
struct FacilityMove { score: FacilityScore, pair: u32 }
var<workgroup> facilityMoves: array<FacilityMove, ${WORKGROUP_SIZE}>;
fn selectFacilityMove(lane: u32, proposal: FacilityMove) {
  facilityMoves[lane] = proposal;
  workgroupBarrier();
  for (var stride = WORKGROUP_SIZE / 2u; stride != 0u; stride /= 2u) {
    if (lane < stride) {
      let first = facilityMoves[lane];
      let second = facilityMoves[lane + stride];
      if (second.pair != NONE) {
        let order = compareFacilityScore(second.score, first.score);
        if (first.pair == NONE || order > 0 || (order == 0 && second.pair < first.pair)) {
          facilityMoves[lane] = second;
        }
      }
    }
    workgroupBarrier();
  }
}
`;
