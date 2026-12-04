// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {CPUTrafficAssignmentInput} from '../../../src/gpu-network/traffic-assignment/cpu-traffic-assignment-operation';

/**
 * Original synthetic AequilibraE-style diamond. Nodes 1 and 2 are equal branches from 0 to 3.
 * Slots 0–2 are parallel 0→1 arcs; slot 0 is slower, and slot 1 wins the remaining tie.
 * The zero-cost 1↔2 cycle tests rooted tie edges. Node 4 is isolated.
 */
export const DIAMOND: CPUTrafficAssignmentInput = {
  topology: {
    offsets: Uint32Array.of(0, 5, 7, 9, 10, 10),
    neighbors: Uint32Array.of(1, 1, 1, 2, 3, 3, 2, 3, 1, 0),
    weights: Float32Array.of(4, 1, 1, 1, 4, 1, 0, 1, 0, 3)
  },
  originNodes: Uint32Array.of(0, 2, 3),
  origins: Uint32Array.of(0, 1, 0, 0, 1, 2, 0, 2),
  destinations: Uint32Array.of(3, 3, 4, 3, 2, 0, 1, 4),
  flows: Float32Array.of(2.5, 2, 6, 1.25, 3, 4, 0.5, 0)
};

export const DIAMOND_VOLUMES = [0, 4.25, 0, 0, 0, 5.75, 0, 0, 2, 4];

/** Two rounds exhaust the single arc and leave the three-edge route unsearched. */
export const SEARCH_DEADLINE: CPUTrafficAssignmentInput = {
  topology: {
    offsets: Uint32Array.of(0, 1, 1, 2, 3, 4, 4),
    neighbors: Uint32Array.of(1, 3, 4, 5),
    weights: Float32Array.of(1, 1, 1, 1)
  },
  originNodes: Uint32Array.of(0, 2),
  origins: Uint32Array.of(0, 1),
  destinations: Uint32Array.of(1, 5),
  flows: Float32Array.of(2, 5)
};

export const SINGLE_ARC: CPUTrafficAssignmentInput = {
  topology: {
    offsets: Uint32Array.of(0, 1, 1),
    neighbors: Uint32Array.of(1),
    weights: Float32Array.of(1)
  },
  originNodes: Uint32Array.of(0),
  origins: Uint32Array.of(0),
  destinations: Uint32Array.of(1),
  flows: Float32Array.of(5)
};

export const NO_EDGES: CPUTrafficAssignmentInput = {
  topology: {
    offsets: Uint32Array.of(0, 0, 0),
    neighbors: Uint32Array.of(),
    weights: Float32Array.of()
  },
  originNodes: Uint32Array.of(0),
  origins: Uint32Array.of(0, 0),
  destinations: Uint32Array.of(0, 1),
  flows: Float32Array.of(2, 3)
};

/** Exhaustive simple-path labels and a separate tight-edge tie calculation for tiny fixtures. */
export function enumerateTrafficAssignment(
  input: CPUTrafficAssignmentInput,
  maximumPathLength = Infinity
) {
  const {offsets, neighbors, weights} = input.topology;
  const nodeCount = offsets.length - 1;
  const edgeVolumes = Array<number>(neighbors.length).fill(0);
  let totalLoadedDemand = 0;
  let unreachableDemand = 0;
  let unresolvedDemand = 0;
  let unresolvedCount = 0;
  let invalidCount = 0;

  const outgoing = Array.from({length: nodeCount}, (_, tail) => {
    const edges: {slot: number; tail: number; head: number; weight: number}[] = [];
    for (let slot = offsets[tail]; slot < offsets[tail + 1]; slot++) {
      if (neighbors[slot] < nodeCount && Number.isFinite(weights[slot]) && weights[slot] >= 0) {
        edges.push({slot, tail, head: neighbors[slot], weight: weights[slot]});
      }
    }
    return edges;
  });

  for (let row = 0; row < input.flows.length; row++) {
    const source = input.originNodes[input.origins[row]];
    const destination = input.destinations[row];
    const demand = input.flows[row];
    if (
      source === undefined ||
      source >= nodeCount ||
      destination >= nodeCount ||
      !Number.isFinite(demand) ||
      demand < 0
    ) {
      invalidCount++;
      continue;
    }
    if (demand === 0) continue;

    const costs = Array<number>(nodeCount).fill(Infinity);
    function visit(node: number, cost: number, visited: ReadonlySet<number>): void {
      costs[node] = Math.min(cost, costs[node]);
      for (const edge of outgoing[node]) {
        if (!visited.has(edge.head)) {
          visit(edge.head, cost + edge.weight, new Set([...visited, edge.head]));
        }
      }
    }
    visit(source, 0, new Set([source]));
    if (!Number.isFinite(costs[destination])) {
      unreachableDemand += demand;
      continue;
    }

    const tight = outgoing
      .flat()
      .filter(
        edge =>
          Number.isFinite(costs[edge.tail]) && costs[edge.tail] + edge.weight === costs[edge.head]
      );
    const strict = tight.filter(edge => costs[edge.tail] < costs[edge.head]);
    const levels = Array<number>(nodeCount).fill(Infinity);
    levels[source] = 0;
    for (const edge of strict) levels[edge.head] = 0;
    for (let level = 0; level < nodeCount; level++) {
      for (const edge of tight) {
        if (costs[edge.tail] === costs[edge.head] && levels[edge.tail] === level) {
          levels[edge.head] = Math.min(levels[edge.head], level + 1);
        }
      }
    }

    const slots: number[] = [];
    let node = destination;
    while (node !== source) {
      const candidates = (levels[node] === 0 ? strict : tight).filter(
        edge =>
          edge.head === node &&
          (levels[node] === 0 ||
            (costs[edge.tail] === costs[node] && levels[edge.tail] + 1 === levels[node]))
      );
      candidates.sort(
        (left, right) =>
          left.tail - right.tail || left.weight - right.weight || left.slot - right.slot
      );
      const chosen = candidates[0];
      if (!chosen || slots.length >= nodeCount - 1) throw new Error('Fixture has no rooted path');
      slots.push(chosen.slot);
      node = chosen.tail;
    }
    if (slots.length > maximumPathLength) {
      unresolvedCount++;
      unresolvedDemand += demand;
      continue;
    }
    for (const slot of slots) edgeVolumes[slot] += demand;
    totalLoadedDemand += demand;
  }
  const published = {
    edgeVolumes: Float32Array.from(edgeVolumes),
    totalLoadedDemand: Float32Array.of(totalLoadedDemand),
    unreachableDemand: Float32Array.of(unreachableDemand),
    unresolvedDemand: Float32Array.of(unresolvedDemand)
  };
  const numericalOverflow = Object.values(published).some(values =>
    values.some(value => !Number.isFinite(value))
  );
  return {
    ...published,
    status: {
      complete: Uint32Array.of(
        Number(unresolvedCount === 0 && invalidCount === 0 && !numericalOverflow)
      ),
      converged: Uint32Array.of(Number(unresolvedCount === 0)),
      iterationLimitReached: Uint32Array.of(Number(unresolvedCount !== 0)),
      invalidCount: Uint32Array.of(invalidCount),
      unresolvedCount: Uint32Array.of(unresolvedCount),
      numericalOverflow: Uint32Array.of(Number(numericalOverflow))
    }
  };
}
