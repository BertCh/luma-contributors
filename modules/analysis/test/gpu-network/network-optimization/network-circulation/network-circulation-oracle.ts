// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {NetworkCirculationCPUInputs} from '../../../../src/gpu-network/network-optimization/network-circulation/cpu-network-circulation-operation';

export type CirculationScene = NetworkCirculationCPUInputs & {nodeCount: number};

export const DISCONNECTED_CYCLES: CirculationScene = {
  nodeCount: 5,
  edges: Uint32Array.of(1, 2, 1, 2, 2, 1, 3, 3, 0, 4),
  capacities: Uint32Array.of(2, 3, 2, 3, 1),
  costs: Int32Array.of(2, -4, 1, -2, -9)
};

export const NEGATIVE_CYCLE_WITH_TAIL: CirculationScene = {
  nodeCount: 5,
  edges: Uint32Array.of(0, 1, 1, 0, 1, 2, 2, 3, 3, 4),
  capacities: Uint32Array.of(2, 2, 1, 1, 1),
  costs: Int32Array.of(-3, 1, -4, 0, 0)
};

export const REVERSE_COST_REROUTE: CirculationScene = {
  nodeCount: 3,
  edges: Uint32Array.of(0, 1, 1, 0, 1, 2, 2, 0),
  capacities: Uint32Array.of(2, 2, 2, 2),
  costs: Int32Array.of(5, 7, 0, 1),
  lowerBounds: Uint32Array.of(2, 0, 0, 0)
};

export const POSITIVE_LOWER_BOUND_REROUTE: CirculationScene = {
  nodeCount: 2,
  edges: Uint32Array.of(0, 1, 1, 0, 1, 0),
  capacities: Uint32Array.of(3, 3, 3),
  costs: Int32Array.of(0, 7, 1),
  lowerBounds: Uint32Array.of(3, 1, 0)
};

export const POSITIVE_OBJECTIVE_CARRY: CirculationScene = {
  nodeCount: 1,
  edges: Uint32Array.of(0, 0, 0, 0),
  capacities: Uint32Array.of(131_072, 131_072),
  costs: Int32Array.of(16_384, 16_384),
  lowerBounds: Uint32Array.of(131_072, 131_072)
};

export const REVERSE_FEASIBILITY_REROUTE: CirculationScene = {
  nodeCount: 4,
  edges: Uint32Array.of(2, 0, 3, 1, 0, 2, 0, 3, 1, 2),
  capacities: Uint32Array.of(1, 1, 1, 1, 1),
  costs: Int32Array.of(0, 0, 0, 0, 0),
  lowerBounds: Uint32Array.of(1, 1, 0, 0, 0)
};

export const INFEASIBLE: CirculationScene = {
  nodeCount: 2,
  edges: Uint32Array.of(0, 1, 1, 0),
  capacities: Uint32Array.of(2, 1),
  costs: Int32Array.of(0, 0),
  lowerBounds: Uint32Array.of(2, 0)
};

export const ZERO_COST_CYCLE: CirculationScene = {
  nodeCount: 2,
  edges: Uint32Array.of(0, 1, 1, 0),
  capacities: Uint32Array.of(2, 2),
  costs: Int32Array.of(-2, 2)
};

/** Enumerate original-edge amount vectors and test conservation, with no residual graph. */
export function enumerateCirculations(scene: CirculationScene) {
  const {nodeCount, edges, capacities, costs, lowerBounds} = scene;
  const balance = new Int32Array(nodeCount);
  const flow = new Uint32Array(capacities.length);
  let objective: bigint | undefined;
  let solutions: number[][] = [];
  function visitEdge(edge: number, cost: bigint): void {
    if (edge === capacities.length) {
      if (balance.some(amount => amount !== 0)) return;
      if (objective === undefined || cost < objective) {
        objective = cost;
        solutions = [];
      }
      if (cost === objective) solutions.push(Array.from(flow));
      return;
    }
    const tail = edges[2 * edge];
    const head = edges[2 * edge + 1];
    for (let amount = lowerBounds?.[edge] ?? 0; amount <= capacities[edge]; amount++) {
      flow[edge] = amount;
      balance[tail] -= amount;
      balance[head] += amount;
      visitEdge(edge + 1, cost + BigInt(amount) * BigInt(costs[edge]));
      balance[tail] += amount;
      balance[head] -= amount;
    }
  }
  visitEdge(0, 0n);
  return {objective, solutions};
}

export function decodeCirculationCost(words: ArrayLike<number>): bigint {
  return BigInt.asIntN(64, (BigInt(words[1]) << 32n) | BigInt(words[0]));
}
