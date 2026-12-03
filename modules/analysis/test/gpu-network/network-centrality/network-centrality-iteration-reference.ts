// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const ITERATION_NODE_COUNT = 11;
export const ITERATION_EDGES = [
  [0, 1, 1],
  [0, 2, 1],
  [0, 3, 7],
  [1, 3, 1],
  [2, 3, 1],
  [3, 4, 1],
  [4, 5, 1],
  [6, 7, 2],
  [8, 9, 1],
  [9, 10, 0],
  [10, 9, 0]
] as const;

export const ITERATION_REPLAYS = [
  {pivot: 0, reset: true},
  {pivot: 6, reset: false},
  {pivot: 8, reset: false},
  {pivot: 0xffffffff, reset: true},
  {pivot: 0, reset: true}
] as const;

export type IterationTestBudget = 4 | 5 | 7;

export function summarizeIterationCosts(costs: readonly number[]) {
  const reached = costs.filter(Number.isFinite);
  const totalCost = reached.reduce((sum, cost) => sum + cost, 0);
  return {
    closeness: totalCost > 0 ? (reached.length - 1) / totalCost : 0,
    harmonicCloseness: reached.reduce((sum, cost) => sum + (cost > 0 ? 1 / cost : 0), 0),
    reachedCount: reached.length
  };
}

/** Closed form for the diamond plus tail, the separate edge, the zero cycle and an unused lane. */
export function getCentralityIterationReference(
  pivot: number,
  maximumIterations: IterationTestBudget
) {
  const costs = new Array<number>(ITERATION_NODE_COUNT).fill(Infinity);
  const sigma = new Array<number>(ITERATION_NODE_COUNT).fill(0);
  const remaining = new Array<number>(ITERATION_NODE_COUNT).fill(0);
  const delta = new Array<number>(ITERATION_NODE_COUNT).fill(0);
  const edgeBetweenness = new Array<number>(ITERATION_EDGES.length).fill(0);
  const predecessors = Array.from({length: ITERATION_NODE_COUNT}, (): number[] => []);
  const limited = pivot === 0 && maximumIterations === 4;
  const zeroWeightCycle = pivot === 8;
  let acknowledgementCounts = [0, 0];
  if (pivot === 0) {
    costs.splice(0, 6, 0, 1, 1, 2, 3, 4);
    predecessors.splice(1, 5, [0], [0], [1, 2], [3], [4]);
    // Both branches split their contribution to nodes 3, 4 and 5 equally. In four rounds
    // sigma has only queued node 5, so no contribution from 5 can propagate back.
    sigma.splice(0, 6, 1, 1, 1, 2, 2, limited ? 0 : 2);
    if (limited) {
      delta.splice(0, 6, 0, 1, 1, 1, 0, 0);
      edgeBetweenness.splice(0, 7, 2, 2, 0, 1, 1, 1, 0);
      acknowledgementCounts = [1, 1, 2, 1];
    } else {
      delta.splice(0, 6, 5, 1.5, 1.5, 2, 1, 0);
      edgeBetweenness.splice(0, 7, 2.5, 2.5, 0, 1.5, 1.5, 2, 1);
      acknowledgementCounts = [1, 0, 2, 0];
    }
  } else if (pivot === 6) {
    costs.splice(6, 2, 0, 2);
    sigma.splice(6, 2, 1, 1);
    delta[6] = 1;
    predecessors[7] = [6];
    edgeBetweenness[7] = 1;
  } else if (zeroWeightCycle) {
    // Root 8 can be visited in sigma. Every reached node has a tight out-edge, so delta
    // starts empty and its initialized remaining counters are never decremented.
    costs.splice(8, 3, 0, 1, 1);
    sigma[8] = 1;
    remaining.splice(8, 3, 1, 1, 1);
    predecessors[9] = [8, 10];
    predecessors[10] = [9];
  }
  const betweenness = delta.map((value, node) => (node === pivot ? 0 : value));
  return {
    costs,
    sigma,
    remaining,
    delta,
    predecessors,
    betweenness,
    edgeBetweenness,
    ...summarizeIterationCosts(costs),
    acknowledgementCounts,
    liveFrontier: limited ? [0] : [],
    converged: Number(!limited && !zeroWeightCycle),
    iterationLimitReached: Number(limited),
    zeroWeightCycle: Number(zeroWeightCycle)
  };
}
