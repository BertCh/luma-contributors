// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPU_NETWORK_FLOW_WORD} from '../gpu-network-flow';

/** One invocation owns one facility's bounded fractional knapsack and its row of amounts. */
export const SITE_RELAXATION_BODY = /* wgsl */ `
let facility = index;
let solutionStart = siteSolutionsOffset + facility * (DEMAND_COUNT + 1u);
var savings: array<u32, DEMAND_COUNT>;
for (var row = 0u; row < DEMAND_COUNT; row++) {
  let cost = costs[costsOffset + row * FACILITY_COUNT + facility];
  let price = prices[pricesOffset + row];
  savings[row] = 0u;
  if (cost < price && demand[demandOffset + row] != 0u) { savings[row] = price - cost; }
  siteSolutions[solutionStart + 1u + row] = 0u;
}
var remaining = min(capacities[capacitiesOffset + facility], state[stateOffset + TOTAL_DEMAND]);
var penalty = 0u;
for (var rank = 0u; rank < DEMAND_COUNT && remaining != 0u; rank++) {
  var winner = 0u;
  var saving = 0u;
  for (var row = 0u; row < DEMAND_COUNT; row++) {
    if (savings[row] > saving) {
      winner = row;
      saving = savings[row];
    }
  }
  if (saving == 0u) { break; }
  let amount = min(remaining, demand[demandOffset + winner]);
  siteSolutions[solutionStart + 1u + winner] = amount;
  savings[winner] = 0u;
  penalty += amount * saving;
  remaining -= amount;
}
siteSolutions[solutionStart] = penalty;
`;

export function getDualRoundBody(fixed: boolean): string {
  return /* wgsl */ `
let dispatchStart = transportDispatchOffset +
  state[stateOffset + ITERATION_COUNT] * TRANSPORT_DISPATCH_WORDS_PER_ROUND;
// Acceptance runs once for each dual round that ran. Pack and flow need only run if it found no proof.
transportDispatch[dispatchStart + 6u] = 1u;
let totalDemand = state[stateOffset + TOTAL_DEMAND];
var mask = state[stateOffset + CURRENT_MASK];
${
  fixed
    ? ''
    : /* wgsl */ `
mask = 0u;
for (var slot = 0u; slot < SELECT_COUNT; slot++) {
  var winner = MISSING;
  var bestSaving = 0u;
  var bestCapacity = 0u;
  for (var facility = 0u; facility < FACILITY_COUNT; facility++) {
    if ((mask & (1u << facility)) != 0u) { continue; }
    let saving = siteSolutions[siteSolutionsOffset + facility * (DEMAND_COUNT + 1u)];
    let capacity = min(totalDemand, capacities[capacitiesOffset + facility]);
    if (winner == MISSING || saving > bestSaving || (saving == bestSaving && capacity > bestCapacity)) {
      winner = facility;
      bestSaving = saving;
      bestCapacity = capacity;
    }
  }
  mask |= 1u << winner;
}`
}
state[stateOffset + CURRENT_MASK] = mask;

// Relax sum_j x_ij = d_i with price_i * (d_i - sum_j x_ij).
// Each facility contributes a nonpositive cost, stored as its unsigned saving.
// The original objective is nonnegative, so a negative dual value can safely be clipped to zero.
// Saturating each subtraction avoids summing all facility savings into an overflowing word.
var bound = 0u;
for (var row = 0u; row < DEMAND_COUNT; row++) {
  bound += prices[pricesOffset + row] * demand[demandOffset + row];
}
for (var facility = 0u; facility < FACILITY_COUNT; facility++) {
  if ((mask & (1u << facility)) == 0u) { continue; }
  bound -= min(bound, siteSolutions[siteSolutionsOffset + facility * (DEMAND_COUNT + 1u)]);
}
state[stateOffset + BEST_LOWER_BOUND] = max(state[stateOffset + BEST_LOWER_BOUND], bound);
state[stateOffset + ITERATION_COUNT]++;
if (state[stateOffset + BEST_OBJECTIVE] == state[stateOffset + BEST_LOWER_BOUND]) {
  state[stateOffset + CONVERGED] = 1u;
  return;
}

var deficits: array<i32, DEMAND_COUNT>;
var largestDeficit = 0u;
for (var row = 0u; row < DEMAND_COUNT; row++) {
  var relaxedAmount = 0u;
  for (var facility = 0u; facility < FACILITY_COUNT; facility++) {
    if ((mask & (1u << facility)) != 0u) {
      relaxedAmount += siteSolutions[siteSolutionsOffset + facility * (DEMAND_COUNT + 1u) + 1u + row];
    }
  }
  let deficit = i32(demand[demandOffset + row]) - i32(relaxedAmount);
  deficits[row] = deficit;
  largestDeficit = max(largestDeficit, u32(abs(deficit)));
}
if (largestDeficit == 0u) {
  // Every demand equality holds. The multiplier term vanishes, so this feasible
  // relaxed allocation has objective equal to the dual bound.
  state[stateOffset + BEST_OBJECTIVE] = bound;
  state[stateOffset + BEST_MASK] = mask;
  for (var pair = 0u; pair < PAIR_COUNT; pair++) {
    let row = pair / FACILITY_COUNT;
    let facility = pair % FACILITY_COUNT;
    var amount = 0u;
    if ((mask & (1u << facility)) != 0u) {
      amount = siteSolutions[siteSolutionsOffset + facility * (DEMAND_COUNT + 1u) + 1u + row];
    }
    bestAllocation[bestAllocationOffset + pair] = amount;
  }
  state[stateOffset + CONVERGED] = 1u;
  return;
}
transportDispatch[dispatchStart] = TRANSPORT_PACK_DISPATCH_X;
transportDispatch[dispatchStart + 3u] = 1u;
${
  fixed
    ? ''
    : /* wgsl */ `
// Project a diminishing, infinity-norm-normalized subgradient step onto integer prices.
// Rounding affects the next trial price only. The dual value above is exact at that price.
let step = max(1u, state[stateOffset + INITIAL_STEP] / state[stateOffset + ITERATION_COUNT]);
for (var row = 0u; row < DEMAND_COUNT; row++) {
  let deficit = deficits[row];
  if (deficit == 0) { continue; }
  let change = max(1u, u32(abs(deficit)) * step / largestDeficit);
  let price = i32(prices[pricesOffset + row]);
  prices[pricesOffset + row] = u32(clamp(price + select(-i32(change), i32(change), deficit > 0), 0, i32(MAXIMUM_PRICE)));
}`
}
`;
}

/** Dense transportation arcs use source, demand rows, facility rows, sink in that order. */
export const PACK_TRANSPORT_BODY = /* wgsl */ `
let sink = DEMAND_COUNT + FACILITY_COUNT + 1u;
let totalDemand = state[stateOffset + TOTAL_DEMAND];
let mask = state[stateOffset + CURRENT_MASK];
var fromVertex = 0u;
var toVertex = 0u;
var capacity = 0u;
var cost = 0u;
if (index < DEMAND_COUNT) {
  toVertex = 1u + index;
  capacity = demand[demandOffset + index];
} else if (index < DEMAND_COUNT + PAIR_COUNT) {
  let pair = index - DEMAND_COUNT;
  let row = pair / FACILITY_COUNT;
  let facility = pair % FACILITY_COUNT;
  let pairCost = costs[costsOffset + pair];
  fromVertex = 1u + row;
  toVertex = DEMAND_COUNT + 1u + facility;
  if ((mask & (1u << facility)) != 0u && pairCost != MISSING) {
    cost = pairCost;
    capacity = demand[demandOffset + row];
  }
} else {
  let facility = index - DEMAND_COUNT - PAIR_COUNT;
  fromVertex = DEMAND_COUNT + 1u + facility;
  toVertex = sink;
  if ((mask & (1u << facility)) != 0u) {
    capacity = min(totalDemand, capacities[capacitiesOffset + facility]);
  }
}
edgePairs[edgePairsOffset + 2u * index] = fromVertex;
edgePairs[edgePairsOffset + 2u * index + 1u] = toVertex;
edgeCapacities[edgeCapacitiesOffset + index] = capacity;
edgeCosts[edgeCostsOffset + index] = cost;
if (index == 0u) {
  flowParameters[flowParametersOffset] = 0u;
  flowParameters[flowParametersOffset + 1u] = sink;
  flowParameters[flowParametersOffset + 2u] = totalDemand;
}
`;

export function getAcceptTransportBody(fixed: boolean, lastRound: boolean, disarm: string): string {
  const {valid, complete, unserved} = GPU_NETWORK_FLOW_WORD;
  return /* wgsl */ `
if (state[stateOffset + CONVERGED] != 0u) {
  ${disarm}
  return;
}
if (flowSummary[flowSummaryOffset + ${valid}u] == 0u || exactCost[exactCostOffset + 1u] != 0u) {
  state[stateOffset + VALID] = 0u;
  ${disarm}
  return;
}
let served = flowSummary[flowSummaryOffset + ${unserved}u] == 0u;
if (served) {
  let objective = exactCost[exactCostOffset];
  if (objective < state[stateOffset + BEST_OBJECTIVE]) {
    state[stateOffset + BEST_OBJECTIVE] = objective;
    state[stateOffset + BEST_MASK] = state[stateOffset + CURRENT_MASK];
    for (var pair = 0u; pair < PAIR_COUNT; pair++) {
      bestAllocation[bestAllocationOffset + pair] = flowAmounts[flowAmountsOffset + DEMAND_COUNT + pair];
    }
  }
}
${
  fixed
    ? /* wgsl */ `
if (flowSummary[flowSummaryOffset + ${complete}u] != 0u) {
  // For a fixed set, complete min-cost flow proves the exact optimum or infeasibility.
  if (served) { state[stateOffset + BEST_LOWER_BOUND] = state[stateOffset + BEST_OBJECTIVE]; }
  state[stateOffset + CONVERGED] = 1u;
}
`
    : /* wgsl */ `
if (state[stateOffset + BEST_OBJECTIVE] == state[stateOffset + BEST_LOWER_BOUND]) {
  state[stateOffset + CONVERGED] = 1u;
}
`
}
${lastRound ? disarm : `if (state[stateOffset + CONVERGED] != 0u) { ${disarm} }`}
`;
}

export const PUBLISH_BODY = /* wgsl */ `
let valid = state[stateOffset + VALID] != 0u;
let haveAllocation = valid && state[stateOffset + BEST_OBJECTIVE] != MISSING;
if (index < PAIR_COUNT) {
  allocation[allocationOffset + index] = 0u;
  if (haveAllocation) { allocation[allocationOffset + index] = bestAllocation[bestAllocationOffset + index]; }
}
if (index < FACILITY_COUNT) {
  selectedFacilities[selectedFacilitiesOffset + index] = select(0u, (state[stateOffset + BEST_MASK] >> index) & 1u, haveAllocation);
}
if (index == 0u) {
  objective[objectiveOffset] = MISSING;
  lowerBound[lowerBoundOffset] = MISSING;
  optimalityGap[optimalityGapOffset] = MISSING;
  if (valid) { lowerBound[lowerBoundOffset] = state[stateOffset + BEST_LOWER_BOUND]; }
  if (haveAllocation) {
    let bestObjective = state[stateOffset + BEST_OBJECTIVE];
    objective[objectiveOffset] = bestObjective;
    optimalityGap[optimalityGapOffset] = bestObjective - state[stateOffset + BEST_LOWER_BOUND];
  }
}
`;

export const PUBLISH_STATUS_BODY = /* wgsl */ `
let valid = state[stateOffset + VALID] != 0u;
let incomplete = state[stateOffset + INPUT_INCOMPLETE] != 0u;
let proved = valid && state[stateOffset + CONVERGED] != 0u;
complete[completeOffset] = u32(proved);
invalidCount[invalidCountOffset] = u32(!valid && !incomplete);
iterationCount[iterationCountOffset] = state[stateOffset + ITERATION_COUNT];
converged[convergedOffset] = u32(proved);
iterationLimitReached[iterationLimitReachedOffset] = u32(valid && !proved);
approximation[approximationOffset] = u32(valid && !proved && state[stateOffset + BEST_OBJECTIVE] != MISSING);
inputIncomplete[inputIncompleteOffset] = u32(incomplete);
`;

export function getUnsplitSeedBody(fixed: boolean): string {
  return /* wgsl */ `
if (state[stateOffset + VALID] == 0u) { return; }
var loads: array<u32, FACILITY_COUNT>;
var mask = 0u;
var objective = 0u;
for (var row = 0u; row < DEMAND_COUNT; row++) {
  let amount = demand[demandOffset + row];
  if (amount == 0u) { continue; }
  let facility = unsplitAssignments[unsplitAssignmentsOffset + row];
  if (facility >= FACILITY_COUNT) { return; }
  let bit = 1u << facility;
  ${fixed ? 'if ((state[stateOffset + CURRENT_MASK] & bit) == 0u) { return; }' : ''}
  let cost = costs[costsOffset + row * FACILITY_COUNT + facility];
  if (!acceptsUnsplitDemand(cost, loads[facility], amount, capacities[capacitiesOffset + facility])) { return; }
  loads[facility] += amount;
  mask |= bit;
  objective += amount * cost;
}
if (countOneBits(mask) > SELECT_COUNT) { return; }
state[stateOffset + UNSPLIT_OBJECTIVE] = objective;
state[stateOffset + BEST_OBJECTIVE] = objective;
${
  fixed
    ? /* wgsl */ `mask = state[stateOffset + CURRENT_MASK];`
    : /* wgsl */ `
// Opening unused facilities preserves feasibility. Publish exactly SELECT_COUNT flags.
for (var facility = 0u; facility < FACILITY_COUNT && countOneBits(mask) < SELECT_COUNT; facility++) {
  mask |= 1u << facility;
}
`
}
state[stateOffset + UNSPLIT_MASK] = mask;
state[stateOffset + BEST_MASK] = mask;
for (var pair = 0u; pair < PAIR_COUNT; pair++) {
  let row = pair / FACILITY_COUNT;
  let facility = pair % FACILITY_COUNT;
  let amount = demand[demandOffset + row];
  bestAllocation[bestAllocationOffset + pair] =
    select(0u, amount, unsplitAssignments[unsplitAssignmentsOffset + row] == facility);
}
`;
}

export const PUBLISH_UNSPLIT_BODY = /* wgsl */ `
unsplitObjective[unsplitObjectiveOffset] = MISSING;
unsplitGap[unsplitGapOffset] = MISSING;
let objective = state[stateOffset + UNSPLIT_OBJECTIVE];
if (state[stateOffset + VALID] != 0u && objective != MISSING) {
  unsplitObjective[unsplitObjectiveOffset] = objective;
  unsplitGap[unsplitGapOffset] = objective - state[stateOffset + BEST_LOWER_BOUND];
}
`;
