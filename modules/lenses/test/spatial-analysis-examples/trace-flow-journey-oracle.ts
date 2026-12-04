// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Hand-derived for MovingPandas OutlierCleaner at 4 m/s on the original walks. */
export const MOVINGPANDAS_RETAINED_SOURCE_ROWS = [
  29, 28, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3,
  2, 1, 0
];

export const EXPECTED_EDGE_IDS = [901, 76, 460, 12, 880, 29, 502, 617];
export const EXPECTED_OBSERVED_VOLUMES = [1, 3, 1, 4, 2, 0, 3, 1];
export const EXPECTED_OBSERVED_TRIPS = [1, 3, 2, 1] as const;
export const OBSERVED_TRIPS_WITH_ZERO = [1, 3, 2, 0] as const;
export const EXPECTED_COSTS = [4, 5, 6, 8];
export const EXPECTED_MATCHED_EDGE_IDS = [
  12, 12, 901, 901, 12, 12, 502, 502, 12, 12, 502, 502, 12, 12, 502, 502, 76, 76, 880, 880, 76, 76,
  880, 880, 76, 76, 460, 460, 0xffffffff
];

/** SpInt exponential double constraint on a full 2 × 2 support, solved as one odds ratio. */
export function solveGravityOddsRatio(
  coefficient: number,
  observedTrips: readonly [number, number, number, number] = EXPECTED_OBSERVED_TRIPS
) {
  const [first, second, third, fourth] = observedTrips;
  const firstOrigin = first + second;
  const secondOrigin = third + fourth;
  const firstDestination = first + third;
  const [firstCost, secondCost, thirdCost, fourthCost] = EXPECTED_COSTS;
  // Row and column multipliers cancel in (mean00 * mean11) / (mean01 * mean10).
  const oddsRatio = Math.exp(coefficient * (firstCost + fourthCost - secondCost - thirdCost));
  const cells = (firstMean: number) => [
    firstMean,
    firstOrigin - firstMean,
    firstDestination - firstMean,
    secondOrigin - firstDestination + firstMean
  ];
  let lower = Math.max(0, firstDestination - secondOrigin);
  let upper = Math.min(firstOrigin, firstDestination);
  for (let iteration = 0; iteration < 64; iteration++) {
    const middle = (lower + upper) / 2;
    const [firstMean, secondMean, thirdMean, fourthMean] = cells(middle);
    if (firstMean * fourthMean < oddsRatio * secondMean * thirdMean) lower = middle;
    else upper = middle;
  }
  const fitted = cells((lower + upper) / 2);
  const deviance =
    2 *
    fitted.reduce((sum, mean, row) => {
      const observed = observedTrips[row];
      if (observed === 0) return sum + mean;
      return sum + observed * Math.log(observed / mean) - observed + mean;
    }, 0);
  return {coefficient, fitted, deviance};
}

type OriginalEdge = {id: number; from: number; to: number; cost: number};

/** Enumerate simple paths in the original edge list. The four fixture minima are unique. */
export function routeTraceFlowOnCPU(edges: readonly OriginalEdge[], fitted: readonly number[]) {
  const demand = [
    [3, 4],
    [3, 5],
    [1, 4],
    [1, 5]
  ] as const;
  const volumes = new Map(edges.map(edge => [edge.id, 0]));
  return {
    paths: demand.map(([origin, destination], row) => {
      let best: {cost: number; path: number[]} = {cost: Infinity, path: []};
      const visit = (node: number, cost: number, path: number[], visited: Set<number>) => {
        if (node === destination) {
          if (cost < best.cost) best = {cost, path};
          return;
        }
        for (const edge of edges) {
          if (edge.from !== node || visited.has(edge.to) || edge.cost < 0) continue;
          visit(edge.to, cost + edge.cost, [...path, edge.id], new Set([...visited, edge.to]));
        }
      };
      visit(origin, 0, [], new Set([origin]));
      if (!Number.isFinite(best.cost)) {
        throw new Error(`Missing reference path for ${origin} to ${destination}`);
      }
      for (const edge of best.path) volumes.set(edge, volumes.get(edge)! + fitted[row]);
      return best;
    }),
    volumes
  };
}
