// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

const UNREACHABLE = 0xffffffff;

export type TinyPMedianProblem = {
  demand: number[];
  capacities: number[];
  costs: number[];
  selectCount: number;
  fixedFacilities?: number[];
};

/** Exhaustively enumerate facility sets and feasible row compositions on tiny fixtures only.
 * Integral transportation polytopes have an integer optimum for integer supplies and capacities.
 */
export function enumerateTinyPMedian(
  problem: TinyPMedianProblem,
  mode: 'split' | 'unsplit' = 'split'
): number {
  const {demand, capacities, costs, selectCount, fixedFacilities} = problem;
  const facilityCount = capacities.length;
  let best = Infinity;
  for (let mask = 0; mask < 2 ** facilityCount; mask++) {
    const open = capacities.map((_, facility) => (mask >> facility) & 1);
    if (
      open.reduce((sum, flag) => sum + flag, 0) !== selectCount ||
      fixedFacilities?.some((flag, facility) => flag !== open[facility])
    ) {
      continue;
    }
    const remaining = capacities.map((capacity, facility) => capacity * open[facility]);

    function assign(row: number, facility: number, unassigned: number, costSoFar: number): void {
      if (costSoFar >= best) return;
      if (row === demand.length) {
        best = costSoFar;
      } else if (unassigned === 0) {
        assign(row + 1, 0, demand[row + 1] ?? 0, costSoFar);
      } else if (facility < facilityCount) {
        const unitCost = costs[row * facilityCount + facility];
        const maximum = unitCost === UNREACHABLE ? 0 : Math.min(unassigned, remaining[facility]);
        for (let amount = 0; amount <= maximum; amount++) {
          if (mode === 'unsplit' && amount !== 0 && amount !== demand[row]) continue;
          remaining[facility] -= amount;
          assign(row, facility + 1, unassigned - amount, costSoFar + amount * unitCost);
          remaining[facility] += amount;
        }
      }
    }

    assign(0, 0, demand[0] ?? 0, 0);
  }
  return best;
}

/** Independently price a fixed vector of demand multipliers by enumerating local volumes.
 * Intended only for tiny fixtures. Production solves these subproblems by fractional knapsack.
 */
export function enumerateTinyPMedianDual(problem: TinyPMedianProblem, prices: number[]): number {
  const {costs, capacities, demand, selectCount, fixedFacilities} = problem;
  const facilityCount = capacities.length;
  const siteOptima = capacities.map((capacity, facility) => {
    let best = 0;
    function enumerate(row: number, remaining: number, reducedCost: number): void {
      if (row === demand.length) {
        best = Math.min(best, reducedCost);
      } else {
        const cost = costs[row * facilityCount + facility];
        const maximum = cost === UNREACHABLE ? 0 : Math.min(remaining, demand[row]);
        for (let amount = 0; amount <= maximum; amount++) {
          enumerate(row + 1, remaining - amount, reducedCost + amount * (cost - prices[row]));
        }
      }
    }
    enumerate(0, capacity, 0);
    return best;
  });
  const selected = fixedFacilities
    ? siteOptima.filter((_, facility) => fixedFacilities[facility] === 1)
    : siteOptima.sort((first, second) => first - second).slice(0, selectCount);
  return Math.max(
    0,
    demand.reduce((sum, amount, row) => sum + amount * prices[row], 0) +
      selected.reduce((sum, cost) => sum + cost, 0)
  );
}

export const SPLIT_PROBLEM: TinyPMedianProblem = {
  demand: [3, 1],
  capacities: [2, 50, 2],
  costs: [1, 0, 3, 7, 0, 1],
  selectCount: 2,
  fixedFacilities: [1, 0, 1]
};

export const JOINT_PROBLEM: TinyPMedianProblem = {
  demand: [1, 1],
  capacities: [2, 2, 2],
  costs: [0, 4, 7, 9, 4, 0],
  selectCount: 1
};

export const CAPACITY_BOUND_PROBLEM: TinyPMedianProblem = {
  demand: [2, 2],
  capacities: [2, 2, 2],
  costs: [0, 2, 4, 0, 3, 5],
  selectCount: 2
};

export const REROUTE_PROBLEM: TinyPMedianProblem = {
  demand: [2, 2],
  capacities: [2, 2],
  costs: [0, 2, 0, UNREACHABLE],
  selectCount: 2
};
