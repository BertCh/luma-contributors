// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const NO_PREDECESSOR = 0xffffffff;

export type RoutingScene = {
  offsets: Uint32Array;
  neighbors: Uint32Array;
  weights: Float32Array;
};

/**
 * Vertex Dijkstra with a linear extract-min, followed by a FIFO traversal of tight edges.
 * This reference has no buckets, frontier rounds or GPU status policy.
 */
export function computeDijkstra(scene: RoutingScene, source: number) {
  const {offsets, neighbors, weights} = scene;
  const nodeCount = offsets.length - 1;
  const costs = new Float32Array(nodeCount).fill(Infinity);
  const settled = new Uint8Array(nodeCount);
  costs[source] = 0;
  for (let visit = 0; visit < nodeCount; visit++) {
    let parent = -1;
    let cheapest = Infinity;
    for (let node = 0; node < nodeCount; node++) {
      if (!settled[node] && costs[node] < cheapest) {
        parent = node;
        cheapest = costs[node];
      }
    }
    if (parent === -1) break;
    settled[parent] = 1;
    for (let slot = offsets[parent]; slot < offsets[parent + 1]; slot++) {
      const neighbor = neighbors[slot];
      const weight = weights[slot];
      if (neighbor >= nodeCount || !Number.isFinite(weight) || weight < 0) continue;
      const candidate = Math.fround(cheapest + weight);
      if (candidate < costs[neighbor]) costs[neighbor] = candidate;
    }
  }

  const hops = new Uint32Array(nodeCount).fill(NO_PREDECESSOR);
  const predecessorEdges = new Uint32Array(nodeCount).fill(NO_PREDECESSOR);
  const queue = [source];
  hops[source] = 0;
  for (let position = 0; position < queue.length; position++) {
    const parent = queue[position];
    for (let slot = offsets[parent]; slot < offsets[parent + 1]; slot++) {
      const neighbor = neighbors[slot];
      const weight = weights[slot];
      if (neighbor >= nodeCount || !Number.isFinite(weight) || weight < 0) continue;
      if (
        !Number.isFinite(costs[neighbor]) ||
        Math.fround(costs[parent] + weight) !== costs[neighbor]
      )
        continue;
      const depth = hops[parent] + 1;
      if (hops[neighbor] === NO_PREDECESSOR) {
        hops[neighbor] = depth;
        queue.push(neighbor);
      }
      if (hops[neighbor] === depth) {
        predecessorEdges[neighbor] = Math.min(predecessorEdges[neighbor], slot);
      }
    }
  }
  return {costs: Array.from(costs), predecessorEdges: Array.from(predecessorEdges)};
}

/** Walk and validate edge identities, connectivity and source rooting for one published path. */
export function reconstructRoute(
  scene: RoutingScene,
  predecessorEdges: readonly number[],
  source: number,
  destination: number
) {
  const reversed = [];
  let node = destination;
  const visited = new Set<number>();
  while (node !== source) {
    if (visited.has(node)) throw new Error('predecessor cycle');
    visited.add(node);
    const slot = predecessorEdges[node];
    if (slot === NO_PREDECESSOR || scene.neighbors[slot] !== node) {
      throw new Error('missing or disconnected incoming edge');
    }
    const parent = scene.offsets.findIndex(offset => offset > slot) - 1;
    if (parent < 0) throw new Error('predecessor outside the live CSR slots');
    reversed.push(slot);
    node = parent;
  }
  return reversed.reverse();
}

export const TIED_ROUTES: RoutingScene = {
  offsets: Uint32Array.of(0, 5, 9, 12, 13, 14, 15, 16, 16, 17, 17),
  neighbors: Uint32Array.of(2, 1, 4, 4, 7, 2, 3, 5, 6, 1, 3, 5, 6, 6, 7, 8, 6),
  weights: Float32Array.of(0, 0, 1, 1, 1, 0, 0, 1, 9, 0, 0, 1, 4, 3, 0, 0, 0)
};

export const REOPEN_LIGHT_BUCKET: RoutingScene = {
  offsets: Uint32Array.of(0, 2, 4, 5, 6, 6, 6),
  neighbors: Uint32Array.of(1, 2, 3, 5, 1, 4),
  weights: Float32Array.of(1.5, 0.5, 5, 0, 0.5, 0)
};

export const TEMPORARY_OUT_OF_RANGE: RoutingScene = {
  offsets: Uint32Array.of(0, 2, 3, 3),
  neighbors: Uint32Array.of(1, 2, 2),
  weights: Float32Array.of(3, 9, 1)
};

export const CLOSED_EDGES: RoutingScene = {
  offsets: Uint32Array.of(0, 3, 3, 4),
  neighbors: Uint32Array.of(1, 2, 2, 2),
  weights: Float32Array.of(1, -2, Infinity, NaN)
};
