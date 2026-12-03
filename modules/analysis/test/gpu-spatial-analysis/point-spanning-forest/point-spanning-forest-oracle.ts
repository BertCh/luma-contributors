// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type Point = readonly [number, number];
export type WeightedEdge<Weight = number> = readonly [
  first: number,
  second: number,
  weight: Weight
];

function getPointDistance(first: Point, second: Point): number {
  return Math.hypot(first[0] - second[0], first[1] - second[1]);
}

export function getNearestEdges(points: readonly Point[], neighborCount: number): WeightedEdge[] {
  return points.flatMap((point, first) =>
    points
      .flatMap((other, second) =>
        second === first
          ? []
          : [{second, squared: (point[0] - other[0]) ** 2 + (point[1] - other[1]) ** 2}]
      )
      .sort((left, right) => left.squared - right.squared || left.second - right.second)
      .slice(0, neighborCount)
      .sort((left, right) => left.second - right.second)
      .map(({second}) => [first, second, getPointDistance(point, points[second])] as const)
  );
}

/** Independent Kruskal oracle. Explicit zero-cost edges are kept, and ties use endpoint IDs. */
export function runKruskal(
  vertexCount: number,
  candidates: readonly WeightedEdge[],
  threshold: number
) {
  const ordered = candidates
    .map(([first, second, weight], source) => ({
      lower: Math.min(first, second),
      higher: Math.max(first, second),
      weight: Math.fround(weight) + 0,
      source
    }))
    .filter(
      ({lower, higher, weight}) =>
        lower >= 0 &&
        higher < vertexCount &&
        lower < higher &&
        Number.isFinite(weight) &&
        weight >= 0
    )
    .sort(
      (left, right) =>
        left.weight - right.weight ||
        left.lower - right.lower ||
        left.higher - right.higher ||
        left.source - right.source
    );
  const groups = Array.from({length: vertexCount}, (_, index) => index);
  const selected = ordered.filter(({lower, higher}) => {
    const first = groups[lower];
    const second = groups[higher];
    if (first === second) return false;
    for (const [vertex, group] of groups.entries()) {
      if (group === second) groups[vertex] = first;
    }
    return true;
  });
  const edges = selected.map(({lower, higher, weight}) => [lower, higher, weight] as const);
  return {
    edges,
    sourceRows: selected.map(({source}) => source),
    componentCount: vertexCount - edges.length,
    clusterLabels: getThresholdLabels(vertexCount, edges, threshold),
    persistencePairs: edges.flatMap(([, , weight]) => [0, weight])
  };
}

/** Traverse the threshold forest from increasing seeds, so each seed is its component minimum. */
function getThresholdLabels<Weight extends number | bigint>(
  vertexCount: number,
  edges: readonly WeightedEdge<Weight>[],
  threshold: Weight
) {
  const adjacency = Array.from({length: vertexCount}, () => [] as number[]);
  for (const [first, second, weight] of edges) {
    if (weight <= threshold) {
      adjacency[first].push(second);
      adjacency[second].push(first);
    }
  }
  const labels = Array<number>(vertexCount).fill(-1);
  for (let seed = 0; seed < vertexCount; seed++) {
    if (labels[seed] !== -1) continue;
    const queue = [seed];
    labels[seed] = seed;
    for (const vertex of queue) {
      for (const neighbor of adjacency[vertex]) {
        if (labels[neighbor] !== -1) continue;
        labels[neighbor] = seed;
        queue.push(neighbor);
      }
    }
  }
  return labels;
}

// Express every float32 exactly in units of 2^-149, including fractional lattice coordinates.
function getFloat32LatticeInteger(value: number): bigint {
  const [bits] = new Uint32Array(Float32Array.of(value).buffer);
  const exponent = (bits >>> 23) & 0xff;
  const significand = (bits & 0x7fffff) | (exponent === 0 ? 0 : 0x800000);
  const magnitude = BigInt(significand) << BigInt(Math.max(exponent - 1, 0));
  return bits >>> 31 ? -magnitude : magnitude;
}

/** Independent probe via explicit traversal, with no merge-tree or binary-lifting logic. */
export function verifyRadiusCut(
  points: readonly Point[],
  forest: readonly WeightedEdge[],
  radius: number
) {
  const lattice = points.map(point => point.map(getFloat32LatticeInteger));
  const squaredDistance = (first: number, second: number) =>
    (lattice[first][0] - lattice[second][0]) ** 2n + (lattice[first][1] - lattice[second][1]) ** 2n;
  const squaredRadius = getFloat32LatticeInteger(radius) ** 2n;
  const squaredForest = forest.map(
    ([first, second]) => [first, second, squaredDistance(first, second)] as const
  );
  for (let first = 0; first < points.length; first++) {
    for (let second = first + 1; second < points.length; second++) {
      const squared = squaredDistance(first, second);
      if (squared > squaredRadius) continue;
      const labels = getThresholdLabels(points.length, squaredForest, squared);
      if (labels[first] !== labels[second]) return false;
    }
  }
  return true;
}
