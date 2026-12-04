// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Original integer matrix with a hand-proven optimum of 12 for ends 0 and 4. */
export const FIXED_ENDPOINT_COSTS = [
  0, 8, 2, 10, 50, 9, 0, 9, 4, 11, 12, 3, 0, 10, 9, 13, 7, 10, 0, 3, 51, 11, 13, 20, 0
];
// Independent lower bound sums the cheapest outward leg of each non-ending row:
// 2 + 4 + 3 + 3. The fixed-end order below attains all four minima simultaneously.
export const FIXED_ENDPOINT_OPTIMUM = 12;
export const FIXED_ENDPOINT_ORDER = [0, 2, 1, 3, 4];

/** Reversal changes both boundary arcs from 9 to 1, but its internal arc from 1 to 30. */
export const DIRECTED_REVERSAL_COSTS = [0, 9, 1, 99, 99, 0, 1, 1, 99, 30, 0, 9, 99, 99, 99, 0];

/** Reversals [1,2] and [1,3] independently improve the seed's 20 to exactly 10. */
export const TIED_REVERSAL_COSTS = [
  0, 5, 1, 3, 99, 99, 0, 5, 3, 3, 99, 1, 0, 5, 9, 99, 9, 3, 0, 5, 99, 99, 99, 99, 0
];

/** Either fixed-end order costs three. */
export const TIED_INCUMBENT_COSTS = [0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0];

/** Small integer fixture oracle using every permutation, in input row order. */
export function getExhaustiveStopTour(costs: ArrayLike<number>, stopCount: number) {
  let order: number[] = [];
  let cost = Infinity;
  const remaining = Array.from({length: stopCount - 2}, (_, position) => position + 1);
  function visit(prefix: number[], unvisited: number[]) {
    if (unvisited.length === 0) {
      const candidate = [...prefix, stopCount - 1];
      const candidateCost = getStopTourCost(costs, stopCount, candidate);
      if (candidateCost < cost) {
        cost = candidateCost;
        order = candidate;
      }
      return;
    }
    unvisited.forEach((stopRow, position) => {
      visit(
        [...prefix, stopRow],
        unvisited.filter((_, row) => row !== position)
      );
    });
  }
  visit([0], remaining);
  return {order, cost};
}

export function getStopTourCost(
  costs: ArrayLike<number>,
  stopCount: number,
  order: number[]
): number {
  let cost = 0;
  for (let position = 1; position < order.length; position++) {
    const arcCost = costs[order[position - 1] * stopCount + order[position]];
    if (!Number.isFinite(arcCost) || arcCost < 0) return Infinity;
    cost += arcCost;
  }
  return cost;
}

/** The only feasible repair reverses positions 15 and 16, with key 286 in the upper reduction branch. */
export function getLongReversalFixture() {
  const stopCount = 18;
  const order = [...Array.from({length: 15}, (_, row) => row), 16, 15, 17];
  const costs = Array(stopCount * stopCount).fill(Infinity) as number[];
  for (let position = 1; position < stopCount; position++) {
    costs[order[position - 1] * stopCount + order[position]] = position;
  }
  return {costs, order, stopCount, cost: 153};
}

/** The lexicographically earlier order is larger by 2^-149, above a rounding midpoint. */
export function getRoundingFixture() {
  const large = 2 ** 24;
  return [
    0,
    large,
    large,
    Infinity,
    Infinity,
    0,
    1,
    0,
    Infinity,
    1,
    0,
    2 ** -149,
    Infinity,
    Infinity,
    Infinity,
    0
  ];
}
