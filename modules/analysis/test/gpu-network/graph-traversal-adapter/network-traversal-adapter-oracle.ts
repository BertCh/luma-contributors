// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const MISSING_DESTINATION = 0xffffffff;

type Edge = {source: number; destination: number; cost: number; slot: number};

/** Directed fixture with no reverse path and competing cheap and short routes from 0 to 2. */
export const WEIGHTED_ADJACENCY = [
  [Infinity, 4, 9, NaN],
  [-1, Infinity, -0, -Infinity],
  [Infinity, Infinity, Infinity, 2],
  [Infinity, Infinity, Infinity, 3]
];

/** A fractional edge followed by a large cost and a unit edge that rounds away. */
export const FRACTIONAL_ADJACENCY = [
  [Infinity, 0.1, Infinity, Infinity],
  [Infinity, Infinity, 16_777_216, Infinity],
  [Infinity, Infinity, Infinity, 1],
  [Infinity, Infinity, Infinity, Infinity]
];

/** Independent adjacency-list oracle with a queue BFS and synchronous whole-edge relaxation. */
export function evaluateDenseTraversal(
  adjacency: Float32Array | Uint32Array,
  nodeCount: number,
  start: number,
  maximumHops: number
) {
  const weighted = adjacency instanceof Float32Array;
  const edges: Edge[] = [];
  const outgoing = Array.from({length: nodeCount}, (_, source) => {
    const row: Edge[] = [];
    for (let destination = 0; destination < nodeCount; destination++) {
      const slot = source * nodeCount + destination;
      const cell = adjacency[slot];
      if (weighted ? !Number.isFinite(cell) || cell < 0 : cell === 0) continue;
      const edge = {source, destination, cost: weighted ? cell : 1, slot};
      edges.push(edge);
      row.push(edge);
    }
    return row;
  });

  let costs = Array<number>(nodeCount).fill(Infinity);
  costs[start] = 0;
  for (let round = 1; round < nodeCount; round++) {
    const nextCosts = costs.slice();
    for (const {source, destination, cost} of edges) {
      const candidate = Math.fround(costs[source] + cost);
      nextCosts[destination] = Math.min(nextCosts[destination], candidate);
    }
    costs = nextCosts;
  }

  const hopDistances = Array<number>(nodeCount).fill(MISSING_DESTINATION);
  const queue = [start];
  hopDistances[start] = 0;
  for (const source of queue) {
    if (hopDistances[source] === maximumHops) continue;
    for (const {destination} of outgoing[source]) {
      if (hopDistances[destination] !== MISSING_DESTINATION) continue;
      hopDistances[destination] = hopDistances[source] + 1;
      queue.push(destination);
    }
  }

  const offsets = Array.from({length: nodeCount + 1}, (_, source) => source * nodeCount);
  const neighbors = Array<number>(nodeCount ** 2).fill(MISSING_DESTINATION);
  const weights = Array<number>(nodeCount ** 2).fill(Infinity);
  const edgeMask = Array<number>(nodeCount ** 2).fill(0);
  for (const {source, destination, cost, slot} of edges) {
    neighbors[slot] = destination;
    weights[slot] = cost;
    if (
      hopDistances[source] !== MISSING_DESTINATION &&
      hopDistances[destination] !== MISSING_DESTINATION
    ) {
      edgeMask[slot] = 1;
    }
  }
  return {costs, hopDistances, edgeMask, offsets, neighbors, weights};
}
