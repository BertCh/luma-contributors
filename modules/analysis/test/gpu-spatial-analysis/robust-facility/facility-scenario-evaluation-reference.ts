// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {computeRobustFacilityChoiceReference} from './robust-facility-reference';

// Every two-site subset of the three facilities, ordered by the site each leaves out.
export const FACILITY_SCENARIO_SELECTED_FACILITIES = [
  [1, 2],
  [2, 0],
  [0, 1]
];
export const FACILITY_SCENARIO_CANDIDATE_IDS = [91, 12, 43];
export const FACILITY_SCENARIO_TRAVEL_COSTS = [
  [0, 1, 1, 2],
  [1, 0, 1, 2],
  [1, 1, 0, 2]
];
export const FACILITY_SCENARIO_DEMAND = [
  [0, 6, 7, 1],
  [4, 0, 3, 4],
  [4, 1, 0, 10],
  [4, 1, 0, 8]
];
export const FACILITY_SCENARIO_ALPHA = 0.625;

const MAXIMUM_INPUT = 2 ** 59;
const MAXIMUM_COST = 2 ** 118;
const MINIMUM_NORMAL = 2 ** -126;
const MISSING = 0xffffffff;

function validOperand(value: number): boolean {
  return value === 0 || (value >= MINIMUM_NORMAL && value <= MAXIMUM_INPUT);
}

/**
 * Exhaustive small-instance oracle. For each decision and scenario, enumerates all reachable
 * selected sites at every demand row and sums in float64. Fixtures use exact sums for GPU
 * comparisons here. Float32 reduction boundary fixtures supply independently derived costs to
 * rankFacilityScenarioReference instead.
 */
export function evaluateFacilityScenarioReference(
  selectedFacilities: readonly (readonly number[])[],
  travelCosts: readonly (readonly number[])[],
  demand: readonly (readonly number[])[],
  candidateIds: readonly number[],
  alpha: number,
  certificates: readonly number[] = []
) {
  const costs = selectedFacilities.map(facilities => {
    const validFacilities =
      new Set(facilities).size === facilities.length &&
      facilities.every(
        facility => Number.isInteger(facility) && facility >= 0 && facility < travelCosts.length
      );
    return demand.map(weights => {
      if (!validFacilities) return NaN;
      let total = 0;
      let unreachable = false;
      for (const [demandRow, weight] of weights.entries()) {
        if (!validOperand(weight)) return NaN;
        if (weight === 0) continue;
        const options = facilities.map(facility => travelCosts[facility][demandRow]);
        if (options.some(cost => cost !== Infinity && !validOperand(cost))) return NaN;
        const nearest = Math.min(...options);
        if (!Number.isFinite(nearest)) {
          unreachable = true;
          continue;
        }
        const product = Math.fround(weight * nearest);
        if (product >= MINIMUM_NORMAL) total += product;
      }
      const packed = Math.fround(total);
      if (packed > MAXIMUM_COST) return NaN;
      return unreachable ? Infinity : packed;
    });
  });
  return rankFacilityScenarioReference(costs, candidateIds, alpha, certificates);
}

/** Ranks the feasible subset independently and expands results back to the original decision rows. */
export function rankFacilityScenarioReference(
  costs: readonly (readonly number[])[],
  candidateIds: readonly number[],
  alpha: number,
  certificates: readonly number[] = []
) {
  const inputIncomplete = Number(certificates.some(word => word !== 1));
  const invalidCount = costs.flat().filter(Number.isNaN).length;
  const eligibleRows = costs.flatMap((row, decision) => (row.includes(Infinity) ? [] : [decision]));
  if (inputIncomplete || invalidCount || eligibleRows.length === 0 || !(alpha >= 0 && alpha < 1)) {
    return {
      costs,
      ...computeRobustFacilityChoiceReference(costs, alpha, 0),
      invalidCount,
      inputIncomplete,
      selectedDecisionIds: [MISSING, MISSING, MISSING]
    };
  }

  const scenarioCount = costs[0].length;
  const ranking = computeRobustFacilityChoiceReference(
    eligibleRows.map(row => costs[row]),
    alpha
  );
  const selectedDecisions = ranking.selectedDecisions.map(winner => eligibleRows[winner]);
  const eligibleIndex = costs.map((_, decision) => eligibleRows.indexOf(decision));
  return {
    costs,
    ...ranking,
    regrets: eligibleIndex.flatMap(index =>
      index === -1
        ? Array<number>(scenarioCount).fill(NaN)
        : ranking.regrets.slice(index * scenarioCount, (index + 1) * scenarioCount)
    ),
    maximumRegret: eligibleIndex.map(index => ranking.maximumRegret[index] ?? NaN),
    conditionalValueAtRisk: eligibleIndex.map(
      index => ranking.conditionalValueAtRisk[index] ?? NaN
    ),
    expectedCost: eligibleIndex.map(index => ranking.expectedCost[index] ?? NaN),
    selectedDecisions,
    inputIncomplete,
    selectedDecisionIds: selectedDecisions.map(decision => candidateIds[decision])
  };
}
