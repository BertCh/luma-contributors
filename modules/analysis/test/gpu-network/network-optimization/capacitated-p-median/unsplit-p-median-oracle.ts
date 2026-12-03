// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {TinyPMedianProblem} from './capacitated-p-median-oracle';

const UNREACHABLE = 0xffffffff;

/** Enumerate the full Cartesian product of assignments on tiny fixtures, then score each leaf. */
export function enumerateTinyWholeAssignments(problem: TinyPMedianProblem): number {
  const {demand, capacities} = problem;
  const facilityCount = capacities.length;
  let minimum = Infinity;
  for (let candidate = 0; candidate < facilityCount ** demand.length; candidate++) {
    const assignments = demand.map(
      (amount, row) =>
        amount > 0 ? Math.floor(candidate / facilityCount ** row) % facilityCount : UNREACHABLE
    );
    minimum = Math.min(minimum, scoreTinyWholeAssignment(problem, assignments));
  }
  return minimum;
}

/** Independently check a whole assignment, including which facilities the witness opens. */
export function scoreTinyWholeAssignment(
  {demand, capacities, costs, selectCount, fixedFacilities}: TinyPMedianProblem,
  assignments: number[],
  selectedFacilities = fixedFacilities
): number {
  const facilityCount = capacities.length;
  if (
    assignments.length !== demand.length ||
    (selectedFacilities &&
      (selectedFacilities.length !== facilityCount ||
        selectedFacilities.some(
          (flag, facility) =>
            (flag !== 0 && flag !== 1) || (fixedFacilities && flag !== fixedFacilities[facility])
        ) ||
        selectedFacilities.filter(flag => flag === 1).length !== selectCount))
  ) {
    return Infinity;
  }
  const loads = capacities.map(() => 0);
  const used = new Set<number>();
  let objective = 0;
  for (const [row, amount] of demand.entries()) {
    if (amount === 0) continue;
    const facility = assignments[row];
    if (
      !Number.isInteger(facility) ||
      facility < 0 ||
      facility >= facilityCount ||
      (selectedFacilities && selectedFacilities[facility] !== 1)
    ) {
      return Infinity;
    }
    const cost = costs[row * facilityCount + facility];
    if (cost === UNREACHABLE) return Infinity;
    loads[facility] += amount;
    used.add(facility);
    objective += amount * cost;
  }
  return used.size <= selectCount && loads.every((load, facility) => load <= capacities[facility])
    ? objective
    : Infinity;
}

export const INTEGER_INFEASIBLE: TinyPMedianProblem = {
  demand: [2, 2, 2],
  capacities: [3, 3, 3],
  costs: [0, 1, 2, 0, 1, 2, 0, 1, 2],
  selectCount: 2
};

export const BACKTRACK_PROBLEM: TinyPMedianProblem = {
  demand: [2, 0, 2],
  capacities: [2, 100, 2],
  costs: [0, 0, 2, UNREACHABLE, UNREACHABLE, UNREACHABLE, 0, 0, UNREACHABLE],
  selectCount: 2,
  fixedFacilities: [1, 0, 1]
};

export const POSITIVE_GAP_PROBLEM: TinyPMedianProblem = {
  demand: [3, 1],
  capacities: [2, 3],
  costs: [1, 3, 1, 2],
  selectCount: 2
};

export const OTHER_FACILITY_SET: TinyPMedianProblem = {
  demand: [3, 2, 1],
  capacities: [3, 3, 3],
  costs: [0, 0, 4, 0, UNREACHABLE, 2, UNREACHABLE, 0, 2],
  selectCount: 2
};
