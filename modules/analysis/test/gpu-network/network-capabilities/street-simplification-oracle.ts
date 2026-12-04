// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type Position = readonly [number, number];
export type StreetEdge = readonly [
  start: number,
  end: number,
  id: number,
  forwardCost: number,
  reverseCost: number
];
export type StreetScene = {
  positions: readonly Position[];
  edges: readonly StreetEdge[];
  preservedNodes?: readonly number[];
};

/** Packs the numeric measurements the same way as the uploaded float32 columns. */
export function getFloat32StreetScene(scene: StreetScene): StreetScene {
  return {
    ...scene,
    positions: scene.positions.map(
      ([east, north]): Position => [Math.fround(east), Math.fround(north)]
    ),
    edges: scene.edges.map(
      ([start, end, id, forward, reverse]): StreetEdge => [
        start,
        end,
        id,
        Math.fround(forward),
        Math.fround(reverse)
      ]
    )
  };
}

export const STREET_SCENE: StreetScene = {
  positions: [
    [0, 0],
    [1, 0],
    [1, 1],
    [1, 1],
    [2, 1],
    [33, 33],
    [0, 1],
    [1, 2],
    [4, 0],
    [5, 0],
    [10, 0],
    [11, 0],
    [11, 1],
    [13, 0],
    [13, 0],
    [15, 0],
    [16, 0],
    [17, 0],
    [18, 0],
    [19, 0],
    [20, 0],
    [21, 0],
    [22, 0],
    [23, 0],
    [24, 0]
  ],
  edges: [
    [0, 1, 91, 2, 13],
    [2, 1, 1, 11, 3],
    [2, 3, 91, 0, 7],
    [3, 4, 93, 5, Infinity],
    [3, 6, 94, 6, 16],
    [3, 7, 95, 7, 17],
    [8, 9, 96, 8, 18],
    [8, 9, 97, 9, 19],
    [12, 10, 98, 17, Infinity],
    [11, 12, 99, 13, Infinity],
    [10, 11, 100, 11, Infinity],
    [13, 14, 101, 0, 0],
    [15, 15, 102, 2, 3],
    [16, 17, 103, 4, Infinity],
    [18, 17, 104, 6, Infinity],
    [19, 20, 105, 2, Infinity],
    [20, 21, 106, 3, Infinity],
    [22, 23, 107, 1, 10],
    [24, 23, 108, 3, 11]
  ],
  preservedNodes: [23]
};

export const TURN_PAIRS: readonly (readonly [number, number])[] = [
  [0, 2],
  [0, 4],
  [0, 6],
  [0, 1],
  [5, 2],
  [3, 1],
  [0, 8],
  [14, 15],
  [13, 13],
  [12, 13],
  [0, 0xffffffff]
];
export const TURN_OFFSETS = [0, 4, 4, 8, 11];

type DirectedEdge = {
  row: number;
  direction: 0 | 1;
  start: number;
  end: number;
  cost: number;
  reverseCost: number;
};

function reverseEdge(edge: DirectedEdge): DirectedEdge {
  return {
    row: edge.row,
    direction: edge.direction === 0 ? 1 : 0,
    start: edge.end,
    end: edge.start,
    cost: edge.reverseCost,
    reverseCost: edge.cost
  };
}

type ReferenceChain = {
  id: number;
  nodes: [number, number];
  costs: [number, number];
  bearings: [Position, Position];
  sources: [number, number][];
};

function acceptedCoordinate(value: number): boolean {
  return value === 0 || (Math.abs(value) >= 2 ** -103 && Math.abs(value) <= 2 ** 120);
}

function acceptedCost(value: number): boolean {
  return value === Infinity || value === 0 || (value >= 2 ** -126 && value <= 2 ** 95);
}

/** Walks whole physical chains once on the CPU. No pointer jumping, atomics or prefix scans. */
export function walkStreetChains(scene: StreetScene, capacity = scene.edges.length) {
  const incidences = scene.positions.map((): DirectedEdge[] => []);
  const accepted: StreetEdge[] = [];
  for (const [row, edge] of scene.edges.entries()) {
    const [start, end, id, cost, reverseCost] = edge;
    if (
      !scene.positions[start]?.every(acceptedCoordinate) ||
      !scene.positions[end]?.every(acceptedCoordinate) ||
      id === 0xffffffff ||
      !acceptedCost(cost) ||
      !acceptedCost(reverseCost) ||
      (cost === Infinity && reverseCost === Infinity)
    ) {
      continue;
    }
    accepted.push(edge);
    const forward: DirectedEdge = {row, direction: 0, start, end, cost, reverseCost};
    incidences[start].push(forward);
    incidences[end].push(reverseEdge(forward));
  }

  const anchors = incidences.map((neighbors, node) => {
    if (neighbors.length !== 2 || scene.preservedNodes?.includes(node)) return true;
    const [first, second] = neighbors;
    return (
      first.end === second.end ||
      first.end === node ||
      second.end === node ||
      Number.isFinite(first.cost) !== Number.isFinite(second.reverseCost) ||
      Number.isFinite(second.cost) !== Number.isFinite(first.reverseCost)
    );
  });
  const visited = new Set<number>();
  const chains: ReferenceChain[] = [];
  const direction = (edges: readonly DirectedEdge[]): Position => {
    for (const edge of edges) {
      const [startX, startY] = scene.positions[edge.start];
      const [endX, endY] = scene.positions[edge.end];
      const east = Math.fround(endX - startX);
      const north = Math.fround(endY - startY);
      if (east !== 0 || north !== 0) return [east, north];
    }
    return [0, 0];
  };
  const walk = (first: DirectedEdge) => {
    const chain = [first];
    let last = first;
    visited.add(first.row);
    while (!anchors[last.end]) {
      const next = incidences[last.end].find(edge => edge.row !== last.row);
      if (!next || visited.has(next.row)) throw new Error('street oracle found a broken open walk');
      visited.add(next.row);
      chain.push(next);
      last = next;
    }
    const reversed = chain.slice().reverse().map(reverseEdge);
    const orientedRow = (edge: DirectedEdge) => edge.row * 2 + edge.direction;
    const followsFirst = orientedRow(first) < orientedRow(reversed[0]);
    const outward = followsFirst ? chain : reversed;
    const inward = followsFirst ? reversed : chain;
    const sumCosts = (edges: readonly DirectedEdge[]) =>
      edges.reduce((sum, edge) => sum + edge.cost, 0);
    chains.push({
      id: orientedRow(outward[0]),
      nodes: [outward[0].start, inward[0].start],
      costs: [sumCosts(outward), sumCosts(inward)],
      bearings: [direction(outward), direction(inward)],
      sources: outward.map(edge => [scene.edges[edge.row][2], orientedRow(edge)])
    });
  };

  for (const [node, outgoing] of incidences.entries()) {
    if (!anchors[node]) continue;
    for (const edge of outgoing) {
      if (!visited.has(edge.row)) walk(edge);
    }
  }
  // Iterating in node order chooses the lowest anchor in each remaining cycle.
  for (const [node, outgoing] of incidences.entries()) {
    const unvisited = outgoing.find(edge => !visited.has(edge.row));
    if (!unvisited) continue;
    anchors[node] = true;
    walk(unvisited);
  }

  chains.sort((first, second) => first.id - second.id);
  const published = chains.slice(0, capacity);
  const invalidCount = scene.edges.length - accepted.length;
  const offsets = [0];
  for (const chain of published) offsets.push(offsets[offsets.length - 1] + chain.sources.length);
  return {
    chains: published,
    offsets,
    accepted,
    anchors: anchors.flatMap((keep, node) => (keep ? [node] : [])),
    status: {
      count: published.length,
      requiredCount: chains.length,
      overflow: Number(published.length !== chains.length),
      invalidCount,
      complete: Number(published.length === chains.length && invalidCount === 0)
    }
  };
}

/** Float64 represents products of the supplied float32 displacement components exactly. */
export function summarizeStreetTurns(
  streets: ReturnType<typeof walkStreetChains>,
  pairs: readonly (readonly [number, number])[],
  offsets: readonly number[]
) {
  const layoutValid =
    offsets[0] === 0 &&
    offsets[offsets.length - 1] === pairs.length &&
    offsets.every((offset, row) => row === 0 || offset >= offsets[row - 1]);
  const signedAngles = pairs.map(([incoming, outgoing]) => {
    if (!layoutValid) return NaN;
    const first = streets.chains[Math.floor(incoming / 2)];
    const second = streets.chains[Math.floor(outgoing / 2)];
    const arrivalSide = 1 - (incoming % 2);
    const departureSide = outgoing % 2;
    if (
      !first ||
      !second ||
      first.nodes[arrivalSide] !== second.nodes[departureSide] ||
      !Number.isFinite(first.costs[incoming % 2]) ||
      !Number.isFinite(second.costs[outgoing % 2])
    )
      return NaN;
    const arrival = first.bearings[arrivalSide];
    const departure = second.bearings[departureSide];
    if (Math.hypot(...arrival) === 0 || Math.hypot(...departure) === 0) return NaN;
    const determinant = -arrival[0] * departure[1] + arrival[1] * departure[0];
    const dotProduct = -arrival[0] * departure[0] - arrival[1] * departure[1];
    if (determinant === 0) return dotProduct < 0 ? Math.PI : 0;
    return Math.atan2(determinant, dotProduct);
  });
  const groups = offsets.slice(1).map((end, group) => {
    const angles = layoutValid
      ? signedAngles.slice(offsets[group], end).filter(Number.isFinite)
      : [];
    const sum = layoutValid ? angles.reduce((total, angle) => total + Math.abs(angle), 0) : NaN;
    return {
      validCount: angles.length,
      sum,
      mean: sum / angles.length,
      validity: Number(angles.length > 0)
    };
  });
  const invalidCount = layoutValid ? signedAngles.filter(Number.isNaN).length : 0;
  return {
    signedAngles,
    groups,
    status: {
      complete: Number(layoutValid && invalidCount === 0 && streets.status.complete === 1),
      invalidCount,
      inputIncomplete: 1 - streets.status.complete
    }
  };
}

/** Floyd–Warshall over one physical edge row per cost pair, independent of the chain walk. */
export function getStreetPathCosts(nodeCount: number, edges: readonly StreetEdge[]): number[][] {
  const costs = Array.from({length: nodeCount}, (_, first) =>
    Array.from({length: nodeCount}, (_, second) => (first === second ? 0 : Infinity))
  );
  for (const [start, end, , forward, reverse] of edges) {
    costs[start][end] = Math.min(costs[start][end], forward);
    costs[end][start] = Math.min(costs[end][start], reverse);
  }
  for (let through = 0; through < nodeCount; through++) {
    for (let start = 0; start < nodeCount; start++) {
      for (let end = 0; end < nodeCount; end++) {
        costs[start][end] = Math.min(
          costs[start][end],
          costs[start][through] + costs[through][end]
        );
      }
    }
  }
  return costs;
}
