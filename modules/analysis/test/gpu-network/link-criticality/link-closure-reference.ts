// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type LinkClosureNetwork = {
  readonly nodeCount: number;
  readonly edges: readonly (readonly number[])[];
  readonly origins: readonly number[];
  readonly destinations: readonly number[];
  readonly demand: readonly number[];
};

/** Linear-scan Dijkstra with round-to-nearest float32 relaxation for the small test networks. */
export function computeLinkClosureCosts(
  network: LinkClosureNetwork,
  closedEdge?: number
): number[] {
  const {nodeCount, edges, origins, destinations} = network;
  const adjacency = Array.from(
    {length: nodeCount},
    () => [] as {destination: number; weight: number}[]
  );
  for (const [edgeRow, [source, destination, rawWeight]] of edges.entries()) {
    const weight = Math.fround(rawWeight);
    if (edgeRow !== closedEdge && Number.isFinite(weight) && weight >= 0 && weight <= 2 ** 80) {
      adjacency[source].push({destination, weight});
    }
  }
  return origins.flatMap(origin => {
    const distances = new Array<number>(nodeCount).fill(Infinity);
    const settled = new Uint8Array(nodeCount);
    distances[origin] = 0;
    for (let step = 0; step < nodeCount; step++) {
      let nearest = -1;
      let nearestCost = Infinity;
      for (let node = 0; node < nodeCount; node++) {
        if (!settled[node] && distances[node] < nearestCost) {
          nearest = node;
          nearestCost = distances[node];
        }
      }
      if (nearest < 0) break;
      settled[nearest] = 1;
      for (const {destination, weight} of adjacency[nearest]) {
        distances[destination] = Math.min(
          distances[destination],
          Math.fround(nearestCost + weight)
        );
      }
    }
    return destinations.map(destination => distances[destination]);
  });
}

export function compareLinkClosureCosts(
  baseline: readonly number[],
  scenario: readonly number[],
  demand: readonly number[]
) {
  const baselineReachable = baseline.flatMap((cost, index) =>
    Number.isFinite(cost) ? [index] : []
  );
  const scenarioReachable = scenario.flatMap((cost, index) =>
    Number.isFinite(cost) ? [index] : []
  );
  const retained = baselineReachable.filter(index => Number.isFinite(scenario[index]));
  const lost = baselineReachable.filter(index => !Number.isFinite(scenario[index]));
  const gained = scenarioReachable.filter(index => !Number.isFinite(baseline[index]));
  const sumDemand = (indices: readonly number[]) =>
    indices.reduce((sum, index) => sum + demand[index], 0);
  return {
    reachableDemandDelta: sumDemand(gained) - sumDemand(lost),
    finiteCostDelta: retained.reduce((sum, index) => sum + (scenario[index] - baseline[index]), 0),
    newlyDisconnectedPairs: lost.length
  };
}
