// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type CoarseningArc = readonly [source: number, destination: number, cost: number];

type QuotientArc = {
  source: number;
  destination: number;
  weight: number;
  minimum: number;
  maximum: number;
};

type Pair = {leader: number; follower: number; priority: number};

export type CoarseningReferenceLevel = {
  offsets: number[];
  neighbors: number[];
  weights: number[];
  fineToCoarse: number[];
  originalToCoarse: number[];
  nodeWeights: number[];
  edgeMinimum: number[];
  edgeMaximum: number[];
  diameterUpperBound: number[];
};

export function undirectedArcs(edges: readonly CoarseningArc[]): CoarseningArc[] {
  return edges.flatMap(([source, destination, cost]) =>
    source === destination
      ? [[source, destination, cost] as const]
      : [[source, destination, cost] as const, [destination, source, cost] as const]
  );
}

export function buildCoarseningTopology(
  nodeCount: number,
  arcs: readonly CoarseningArc[],
  withUnusedSlots = false
) {
  const offsets = [0];
  const neighbors: number[] = [];
  const weights: number[] = [];
  for (let node = 0; node < nodeCount; node++) {
    for (const [source, destination, cost] of arcs) {
      if (source === node) {
        neighbors.push(destination);
        weights.push(cost);
      }
    }
    if (withUnusedSlots && node === 0) {
      neighbors.push(0xffffffff);
      weights.push(NaN);
    }
    offsets.push(neighbors.length);
  }
  if (withUnusedSlots) {
    neighbors.push(0);
    weights.push(NaN);
  }
  return {
    offsets: Uint32Array.from(offsets),
    neighbors: Uint32Array.from(neighbors),
    weights: Float32Array.from(weights)
  };
}

/**
 * Small CPU oracle. Each quotient re-buckets the original arcs and masses by their current
 * membership, independently of the GPU's recursive numeric reduction. Candidate pairs are
 * built from directional maps and ranked in a sorted list. Diameter uses float64 arithmetic.
 */
export function computeCoarseningReference(
  masses: readonly number[],
  originalArcs: readonly CoarseningArc[],
  targetNodeCount: number,
  maximumIterations: number,
  maximumMatchingIterations = 16
) {
  const levels: CoarseningReferenceLevel[] = [];
  let membership = masses.map((_, node) => node);
  let diameter = masses.map(() => 0);
  let arcs: QuotientArc[] = originalArcs.map(([source, destination, cost]) => ({
    source,
    destination,
    weight: cost,
    minimum: cost,
    maximum: cost
  }));
  let iterationCount = 0;
  let stalled = false;
  while (diameter.length > targetNodeCount && iterationCount < maximumIterations) {
    iterationCount++;
    const {pairs, complete} = matchReciprocalPairs(
      arcs,
      diameter.length,
      diameter.length - targetNodeCount,
      maximumMatchingIterations
    );
    if (!complete) break;
    if (pairs.length === 0) {
      stalled = true;
      break;
    }

    const groups = diameter.map((_, node) => [node]);
    for (const {leader, follower} of pairs) {
      groups[leader].push(follower);
      groups[follower] = [];
    }
    const fineToCoarse: number[] = [];
    diameter = groups
      .filter(group => group.length > 0)
      .map((group, coarseNode) => {
        for (const member of group) fineToCoarse[member] = coarseNode;
        const [first, second] = group;
        if (group.length === 1) return diameter[first];
        const bridgeCosts = arcs
          .filter(
            arc =>
              (arc.source === first && arc.destination === second) ||
              (arc.source === second && arc.destination === first)
          )
          .map(arc => arc.maximum);
        return diameter[first] + diameter[second] + Math.max(...bridgeCosts);
      });
    membership = membership.map(node => fineToCoarse[node]);

    const arcBuckets = Array.from({length: diameter.length}, () => new Map<number, number[]>());
    for (const [source, destination, cost] of originalArcs) {
      const coarseSource = membership[source];
      const coarseDestination = membership[destination];
      if (coarseSource !== coarseDestination) {
        const row = arcBuckets[coarseSource];
        const costs = row.get(coarseDestination) ?? [];
        costs.push(cost);
        row.set(coarseDestination, costs);
      }
    }
    arcs = [];
    const offsets = [0];
    for (const [source, row] of arcBuckets.entries()) {
      for (const [destination, costs] of [...row].sort(([first], [second]) => first - second)) {
        arcs.push({
          source,
          destination,
          weight: costs.reduce((sum, cost) => sum + cost, 0),
          minimum: Math.min(...costs),
          maximum: Math.max(...costs)
        });
      }
      offsets.push(arcs.length);
    }
    const nodeWeights = diameter.map(() => 0);
    for (const [node, mass] of masses.entries()) nodeWeights[membership[node]] += mass;
    levels.push({
      offsets,
      neighbors: arcs.map(arc => arc.destination),
      weights: arcs.map(arc => arc.weight),
      fineToCoarse,
      originalToCoarse: membership,
      nodeWeights,
      edgeMinimum: arcs.map(arc => arc.minimum),
      edgeMaximum: arcs.map(arc => arc.maximum),
      diameterUpperBound: diameter
    });
  }
  const converged = diameter.length === targetNodeCount;
  return {levels, iterationCount, converged, iterationLimitReached: !stalled && !converged};
}

function matchReciprocalPairs(
  arcs: readonly QuotientArc[],
  nodeCount: number,
  pairLimit: number,
  budget: number
) {
  const rows = Array.from({length: nodeCount}, () => new Map<number, number>());
  for (const {source, destination, weight} of arcs) {
    rows[source].set(destination, Math.max(weight, rows[source].get(destination) ?? 0));
  }
  let candidates: Pair[] = [];
  for (const [leader, row] of rows.entries()) {
    for (const [follower, weight] of row) {
      const reverseWeight = rows[follower].get(leader);
      if (leader < follower && reverseWeight !== undefined) {
        candidates.push({leader, follower, priority: Math.max(weight, reverseWeight)});
      }
    }
  }
  // This order also ranks all incident edges by the other endpoint on a tie.
  candidates.sort(
    (first, second) =>
      second.priority - first.priority ||
      first.leader - second.leader ||
      first.follower - second.follower
  );
  const pairs: Pair[] = [];
  for (
    let round = 0;
    round < budget && candidates.length > 0 && pairs.length < pairLimit;
    round++
  ) {
    const favorite = new Map<number, Pair>();
    for (const pair of candidates) {
      if (!favorite.has(pair.leader)) favorite.set(pair.leader, pair);
      if (!favorite.has(pair.follower)) favorite.set(pair.follower, pair);
    }
    const chosen = candidates
      .filter(pair => favorite.get(pair.leader) === pair && favorite.get(pair.follower) === pair)
      .sort((first, second) => first.follower - second.follower)
      .slice(0, pairLimit - pairs.length);
    pairs.push(...chosen);
    const matched = new Set(chosen.flatMap(pair => [pair.leader, pair.follower]));
    candidates = candidates.filter(
      pair => !matched.has(pair.leader) && !matched.has(pair.follower)
    );
  }
  return {pairs, complete: candidates.length === 0 || pairs.length === pairLimit};
}

export function computeDirectedDistances(nodeCount: number, arcs: readonly CoarseningArc[]) {
  const distances = Array.from({length: nodeCount}, (_, source) =>
    Array.from({length: nodeCount}, (_, destination) => (source === destination ? 0 : Infinity))
  );
  for (const [source, destination, cost] of arcs) {
    distances[source][destination] = Math.min(distances[source][destination], cost);
  }
  for (let bridge = 0; bridge < nodeCount; bridge++) {
    for (let source = 0; source < nodeCount; source++) {
      for (let destination = 0; destination < nodeCount; destination++) {
        distances[source][destination] = Math.min(
          distances[source][destination],
          distances[source][bridge] + distances[bridge][destination]
        );
      }
    }
  }
  return distances;
}

export const HIERARCHY_ARCS = undirectedArcs([
  [0, 1, 9],
  [2, 3, 8],
  [4, 5, 7],
  [0, 2, 2],
  [1, 3, 4],
  [1, 2, 3],
  [1, 2, 1],
  [2, 4, 5],
  [3, 5, 2],
  [0, 5, 1],
  [0, 0, 99]
]);
export const HIERARCHY_MASSES = [1, 2, 3, 4, 5, 6, 7];
export const TIE_ARCS = undirectedArcs([
  [0, 5, 9],
  [1, 3, 9],
  [2, 4, 9],
  [0, 4, 9]
]);
export const DIRECTED_ARCS: CoarseningArc[] = [
  [0, 1, 8],
  [1, 0, 5],
  [1, 2, 7],
  [2, 3, 1]
];
export const MAXIMALITY_ARCS = undirectedArcs([
  [0, 1, 3],
  [1, 2, 2],
  [2, 3, 1]
]);
export const ROUNDING_ARCS = undirectedArcs([
  [0, 1, 1],
  [1, 2, 2 ** -24],
  [2, 3, 1]
]);
