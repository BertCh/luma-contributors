// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  addNetworkRoutingCosts,
  type CPUNetworkRoutingInput
} from '../../analysis-core/operations/cpu-network-routing';

/** Mirrors the GPU local queue. Extra entries spill to the next round. */
const LOCAL_FRONTIER_CAPACITY = 256;

/** Deterministic host scheduling of analysis routing rounds, including the 256-slot local spill.
 * GPU workgroup order can change partial labels with competing discoveries; this schedule visits
 * chunks and CSR slots in order and never spends a spilled entry in the round that spilled it.
 * Inputs, precision and budgets are validated by the caller. For successive sparse searches
 * on the same network, supply an initially empty reached list and infinite distance labels.
 * Their contents (including the returned distances) are reused on the next call. @internal
 */
export function computeBudgetedNetworkDistances(
  input: CPUNetworkRoutingInput,
  maximumIterations: number,
  localIterations: number,
  workspace?: {distances: Float64Array; reached: number[]}
): {distances: Float64Array; converged: boolean} {
  const {topology, startNodes, startCosts, costPrecision = 'float64'} = input;
  const nodeCount = topology.offsets.length - 1;
  const distances = workspace?.distances ?? new Float64Array(nodeCount).fill(Infinity);
  const reached = workspace?.reached;
  if (reached) {
    for (const target of reached) distances[target] = Infinity;
    reached.length = 0;
  }
  const cutoff = input.costLimit?.[0] ?? Infinity;
  let frontier: number[] = [];
  for (let row = 0; row < startNodes.length; row++) {
    const node = startNodes[row];
    const cost = startCosts?.[row] ?? 0;
    if (
      node < nodeCount &&
      Number.isFinite(cost) &&
      cost >= 0 &&
      !(cost > cutoff) &&
      cost < distances[node]
    ) {
      if (!Number.isFinite(distances[node])) {
        frontier.push(node);
        reached?.push(node);
      }
      distances[node] = cost === 0 ? 0 : cost;
    }
  }
  const sourceCosts: number[] = [];
  let localFrontier: number[] = [];
  let nextLocalFrontier: number[] = [];
  for (let round = 0; round < maximumIterations && frontier.length; round++) {
    const nextFrontier = new Set<number>();
    for (let chunk = 0; chunk < frontier.length; chunk += LOCAL_FRONTIER_CAPACITY) {
      let localCount = Math.min(LOCAL_FRONTIER_CAPACITY, frontier.length - chunk);
      for (let slot = 0; slot < localCount; slot++) localFrontier[slot] = frontier[chunk + slot];
      for (let hop = 0; hop < localIterations && localCount; hop++) {
        let nextLocalCount = 0;
        // Snapshot before relaxing any edge so an improved source cannot spend another hop.
        for (let slot = 0; slot < localCount; slot++)
          sourceCosts[slot] = distances[localFrontier[slot]];
        for (let slot = 0; slot < localCount; slot++) {
          const node = localFrontier[slot];
          const sourceCost = sourceCosts[slot];
          const end = Math.min(topology.offsets[node + 1], topology.neighbors.length);
          for (let edge = topology.offsets[node]; edge < end; edge++) {
            const target = topology.neighbors[edge];
            const weight = topology.weights[edge];
            const candidate = addNetworkRoutingCosts(sourceCost, weight, costPrecision);
            if (
              target < nodeCount &&
              weight >= 0 &&
              Number.isFinite(candidate) &&
              !(candidate > cutoff) &&
              candidate < distances[target]
            ) {
              if (reached && distances[target] === Infinity) reached.push(target);
              distances[target] = candidate;
              if (hop + 1 < localIterations && nextLocalCount < LOCAL_FRONTIER_CAPACITY)
                nextLocalFrontier[nextLocalCount++] = target;
              else nextFrontier.add(target);
            }
          }
        }
        localCount = nextLocalCount;
        const previousFrontier = localFrontier;
        localFrontier = nextLocalFrontier;
        nextLocalFrontier = previousFrontier;
      }
    }
    frontier = Array.from(nextFrontier);
  }
  return {distances, converged: frontier.length === 0};
}
