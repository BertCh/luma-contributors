// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const DEFAULT_MAXIMUM_UNSPLIT_ITERATIONS = 4096;
/** Caps the depth-first loop in one reference-tier GPU invocation. */
export const MAXIMUM_UNSPLIT_ITERATIONS = 16384;

const UNSPLIT_SEARCH_HEADER = [
  'SEARCH_OBJECTIVE',
  'SEARCH_MASK',
  'SEARCH_COMPLETE',
  'SEARCH_ITERATION_COUNT'
] as const;

export function getUnsplitSearchWordCount(demandCount: number): number {
  return UNSPLIT_SEARCH_HEADER.length + demandCount;
}

/** Shared by supplied-assignment validation and search. The total encoded demand bounds the sum. */
export const UNSPLIT_FEASIBILITY_WGSL = /* wgsl */ `
fn acceptsUnsplitDemand(cost: u32, load: u32, amount: u32, capacity: u32) -> bool {
  return cost != MISSING && load + amount <= capacity;
}
`;

export function getUnsplitSearchDeclarations(maximumIterations: number): string {
  const fields = [
    ...UNSPLIT_SEARCH_HEADER.map((field, index) => [field, index] as const),
    ['SEARCH_ASSIGNMENTS', UNSPLIT_SEARCH_HEADER.length],
    ['MAXIMUM_UNSPLIT_ITERATIONS', maximumIterations]
  ] as const;
  return fields.map(([field, value]) => `const ${field}: u32 = ${value}u;`).join('\n');
}

/** Successor of a nonzero subset in ascending mask order at constant cardinality. */
export const NEXT_FACILITY_MASK_WGSL = /* wgsl */ `
fn nextFacilityMask(mask: u32) -> u32 {
  let lowest = 1u << firstTrailingBit(mask);
  let raised = mask + lowest;
  // The addition carries the lowest run of ones into the next zero bit.
  // Repack the remaining ones into the low bits.
  return raised | (((raised ^ mask) >> 2u) / lowest);
}
`;

export function getUnsplitSearchBody(fixed: boolean, hasSeed: boolean): string {
  return /* wgsl */ `
searchResult[searchResultOffset + SEARCH_OBJECTIVE] = MISSING;
searchResult[searchResultOffset + SEARCH_MASK] = 0u;
searchResult[searchResultOffset + SEARCH_COMPLETE] = 0u;
searchResult[searchResultOffset + SEARCH_ITERATION_COUNT] = 0u;
for (var row = 0u; row < DEMAND_COUNT; row++) {
  searchResult[searchResultOffset + SEARCH_ASSIGNMENTS + row] = MISSING;
}
if (state[stateOffset + VALID] == 0u) { return; }

var liveRows: array<u32, DEMAND_COUNT>;
var liveCount = 0u;
var bestObjective = state[stateOffset + UNSPLIT_OBJECTIVE];
var bestMask = state[stateOffset + UNSPLIT_MASK];
for (var row = 0u; row < DEMAND_COUNT; row++) {
  if (demand[demandOffset + row] == 0u) { continue; }
  liveRows[liveCount] = row;
  liveCount++;
  ${
    hasSeed
      ? /* wgsl */ `
  if (bestObjective != MISSING) {
    searchResult[searchResultOffset + SEARCH_ASSIGNMENTS + row] =
      unsplitAssignments[unsplitAssignmentsOffset + row];
  }
  `
      : ''
  }
}

let lowerBound = state[stateOffset + BEST_LOWER_BOUND];
let preferredMask = ${
    fixed
      ? 'state[stateOffset + CURRENT_MASK]'
      : /* wgsl */ `
  select(state[stateOffset + CURRENT_MASK], state[stateOffset + BEST_MASK],
    state[stateOffset + BEST_OBJECTIVE] != MISSING)`
  };
var mask = preferredMask;
${
  fixed
    ? ''
    : /* wgsl */ `
var nextMask = (1u << SELECT_COUNT) - 1u;
let maskLimit = 1u << FACILITY_COUNT;
`
}
var loads: array<u32, FACILITY_COUNT>;
var remainingFacilities: array<u32, DEMAND_COUNT>;
var pathFacilities: array<u32, DEMAND_COUNT>;
var prefixObjectives: array<u32, DEMAND_COUNT>;
// Loads and prefixObjectives[depth] describe the assigned rows strictly before depth.
var depth = 0u;
remainingFacilities[0] = mask;
prefixObjectives[0] = 0u;
var proved = bestObjective != MISSING && bestObjective == lowerBound;
var iterations = 0u;
while (iterations < MAXIMUM_UNSPLIT_ITERATIONS && !proved) {
  iterations++;
  if (liveCount == 0u) {
    bestObjective = 0u;
    bestMask = mask;
    proved = true;
    break;
  }
  let remaining = remainingFacilities[depth];
  if (remaining == 0u) {
    if (depth != 0u) {
      depth--;
      loads[pathFacilities[depth]] -= demand[demandOffset + liveRows[depth]];
      continue;
    }
    ${
      fixed
        ? /* wgsl */ `
    proved = true;
    break;
    `
        : /* wgsl */ `
    if (nextMask == preferredMask) { nextMask = nextFacilityMask(nextMask); }
    if (nextMask >= maskLimit) {
      proved = true;
      break;
    }
    mask = nextMask;
    nextMask = nextFacilityMask(nextMask);
    remainingFacilities[0] = mask;
    continue;
    `
    }
  }

  let facility = firstTrailingBit(remaining);
  remainingFacilities[depth] = remaining & (remaining - 1u);
  let row = liveRows[depth];
  let amount = demand[demandOffset + row];
  let cost = costs[costsOffset + row * FACILITY_COUNT + facility];
  if (!acceptsUnsplitDemand(cost, loads[facility], amount, capacities[capacitiesOffset + facility])) {
    continue;
  }
  let objective = prefixObjectives[depth] + amount * cost;
  // Every remaining arc cost is nonnegative. Strict improvements preserve the first witness on ties.
  if (objective >= bestObjective) { continue; }
  pathFacilities[depth] = facility;
  if (depth + 1u == liveCount) {
    bestObjective = objective;
    bestMask = mask;
    for (var level = 0u; level < liveCount; level++) {
      searchResult[searchResultOffset + SEARCH_ASSIGNMENTS + liveRows[level]] = pathFacilities[level];
    }
    proved = objective == lowerBound;
    continue;
  }
  loads[facility] += amount;
  depth++;
  remainingFacilities[depth] = mask;
  prefixObjectives[depth] = objective;
}

searchResult[searchResultOffset + SEARCH_OBJECTIVE] = bestObjective;
searchResult[searchResultOffset + SEARCH_MASK] = bestMask;
searchResult[searchResultOffset + SEARCH_COMPLETE] = u32(proved);
searchResult[searchResultOffset + SEARCH_ITERATION_COUNT] = iterations;
`;
}

export const PUBLISH_UNSPLIT_SEARCH_BODY = /* wgsl */ `
if (index < DEMAND_COUNT) {
  assignments[assignmentsOffset + index] =
    searchResult[searchResultOffset + SEARCH_ASSIGNMENTS + index];
}
if (index < FACILITY_COUNT) {
  selectedFacilities[selectedFacilitiesOffset + index] =
    (searchResult[searchResultOffset + SEARCH_MASK] >> index) & 1u;
}
if (index == 0u) {
  let objective = searchResult[searchResultOffset + SEARCH_OBJECTIVE];
  unsplitObjective[unsplitObjectiveOffset] = objective;
  unsplitGap[unsplitGapOffset] = MISSING;
  if (objective != MISSING) {
    unsplitGap[unsplitGapOffset] = objective - state[stateOffset + BEST_LOWER_BOUND];
  }
}
`;

export const PUBLISH_UNSPLIT_SEARCH_STATUS_BODY = /* wgsl */ `
let proved = searchResult[searchResultOffset + SEARCH_COMPLETE];
let budgetExit = state[stateOffset + VALID] != 0u && proved == 0u;
complete[completeOffset] = proved;
converged[convergedOffset] = proved;
iterationCount[iterationCountOffset] = searchResult[searchResultOffset + SEARCH_ITERATION_COUNT];
iterationLimitReached[iterationLimitReachedOffset] = u32(budgetExit);
approximation[approximationOffset] =
  u32(budgetExit && searchResult[searchResultOffset + SEARCH_OBJECTIVE] != MISSING);
`;
