// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  evaluateFacilityScenarioReference,
  rankFacilityScenarioReference
} from './facility-scenario-evaluation-reference';

export const MISSING_FACILITY = 0xffffffff;
export const GENERATED_FACILITY_ALPHA = 0.5;
export const GENERATED_FACILITY_TRAVEL_COSTS = [
  [0, 1, 1, 1],
  [1, 0, 1, 1],
  [1, 1, 0, 1],
  [1, 1, 1, 0]
];
export const GENERATED_FACILITY_DEMAND = [
  [9, 5, 1, 0],
  [0, 1, 5, 9]
];

/** Enumerate small cases by descending through every sorted tuple, including the dropped suffix. */
export function enumerateFacilitySetsReference(mask: readonly number[], selectCount: number) {
  const rows: number[][] = [];
  function visit(firstFacility: number, prefix: readonly number[]) {
    if (prefix.length === selectCount) {
      rows.push([...prefix]);
      return;
    }
    for (let facility = firstFacility; facility < mask.length; facility++) {
      if (mask[facility] !== 0) visit(facility + 1, [...prefix, facility]);
    }
  }
  visit(0, []);
  return rows;
}

/**
 * Scores real candidates before padding the matrix with known infeasible rows.
 * Automatic cost expectations use an exact-sum fixture subset. Supply independently pinned
 * cost cells for cases that exercise the float32 reduction order.
 */
export function evaluateGeneratedFacilityScenarioReference(
  mask: readonly number[],
  selectCount: number,
  capacity: number,
  travelCosts: readonly (readonly number[])[],
  demand: readonly (readonly number[])[],
  certificates: readonly [eligibility: number, travel: number, demand: number] = [1, 1, 1],
  pinnedCosts?: readonly (readonly number[])[]
) {
  const allRows = enumerateFacilitySetsReference(mask, selectCount);
  const retained = allRows.slice(0, capacity);
  const liveIds = retained.map(row =>
    row.reduce((identity, facility) => identity + 2 ** facility, 0)
  );
  if (retained.length > 0 && pinnedCosts === undefined) {
    // Bound the integer products and their nonnegative sum by the float32 exact integer limit.
    const maximumOperand = Math.floor(Math.sqrt(2 ** 24 / demand[0].length));
    const outsideExactFixtures = [...travelCosts, ...demand].some(row =>
      row.some(
        value =>
          Number.isFinite(value) &&
          (!Number.isInteger(value) || value < 0 || value > maximumOperand)
      )
    );
    if (outsideExactFixtures) {
      throw new Error('Supply pinnedCosts for demand fixtures outside the exact float32 sum range');
    }
  }
  const liveCosts =
    pinnedCosts ??
    (retained.length
      ? evaluateFacilityScenarioReference(
          retained,
          travelCosts,
          demand,
          liveIds,
          GENERATED_FACILITY_ALPHA
        ).costs
      : []);
  const padding = capacity - retained.length;
  const ids = [...liveIds, ...Array<number>(padding).fill(MISSING_FACILITY)];
  const costs = [...liveCosts, ...Array.from({length: padding}, () => demand.map(() => Infinity))];
  const overflow = Number(allRows.length > capacity);
  const complete = Number(overflow === 0 && certificates[0] === 1);
  return {
    candidates: {
      ids,
      selectedFacilities: [
        ...retained.flat(),
        ...Array<number>(padding * selectCount).fill(MISSING_FACILITY)
      ],
      status: {count: retained.length, requiredCount: allRows.length, overflow, complete}
    },
    ...rankFacilityScenarioReference(costs, ids, GENERATED_FACILITY_ALPHA, [
      complete,
      certificates[1],
      certificates[2]
    ])
  };
}
