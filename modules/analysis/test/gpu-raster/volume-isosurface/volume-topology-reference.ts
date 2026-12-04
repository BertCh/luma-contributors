// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  countVolumeMeshEdges,
  evaluateTrilinear,
  sampleVolume,
  traceVolumeIsosurface
} from './volume-isosurface-oracle';

export const TOPOLOGY_UNIT_GRID = {
  nx: 2,
  ny: 2,
  nz: 2,
  origin: [0, 0, 0],
  spacing: [1, 1, 1]
} as const;

export type VolumeTopologyFixture = ReturnType<typeof sampleVolume>;
export type TopologyTriangle = [number, number, number];

// F(x,y,z) = 5x - 1. The four x-edges cross at 1/5 with analytic normal +X.
// The classic fan starts at the lowest grid-edge slot and walks the square toward +X.
const ONE_FIFTH_WORD = 0x3e4ccccd;
const UNIT_WORD = 0x3f800000;
export const CLASSIC_PLANE_WORDS = {
  positions: [
    ONE_FIFTH_WORD,
    0,
    0,
    ONE_FIFTH_WORD,
    UNIT_WORD,
    0,
    ONE_FIFTH_WORD,
    0,
    UNIT_WORD,
    ONE_FIFTH_WORD,
    UNIT_WORD,
    UNIT_WORD
  ],
  normals: [UNIT_WORD, 0, 0, UNIT_WORD, 0, 0, UNIT_WORD, 0, 0, UNIT_WORD, 0, 0],
  indices: [0, 1, 3, 0, 3, 2]
} as const;

export function makeClassicPlane() {
  return sampleVolume(TOPOLOGY_UNIT_GRID, horizontal => 5 * horizontal - 1);
}

export function makeBodyDiagonalVolume(strength: number, padded: boolean, polarity = 1) {
  const length = padded ? 4 : 2;
  const first = padded ? 1 : 0;
  return sampleVolume(
    {...TOPOLOGY_UNIT_GRID, nx: length, ny: length, nz: length},
    (horizontal, vertical, depth) =>
      polarity *
      (horizontal === vertical &&
      horizontal === depth &&
      (horizontal === first || horizontal === first + 1)
        ? -strength
        : 1)
  );
}

export function getBodyDiagonalTopology(strength: number) {
  // For the regular levels, the plane x+y+z=3/2 attains its minimum at the center,
  // which also maximizes the field along x=y=z. Both extrema equal (3-strength)/4.
  // A positive plane separates the two corners. A negative diagonal joins them.
  if (strength === 3) {
    throw new Error('body-diagonal topology requires a regular level');
  }
  return strength > 3
    ? {euler: 0, components: 1, boundaryEdges: 6}
    : {euler: 2, components: 2, boundaryEdges: 6};
}

export function makeCaseThirteenTunnel(): VolumeTopologyFixture {
  // Custodio et al. (2013), Appendix A. Array order is A0, B0, D0, C0, A1, B1, D1, C1.
  // https://www.sci.utah.edu/~etiene/pdf/mc33.pdf#page=12
  return {
    grid: TOPOLOGY_UNIT_GRID,
    values: Float32Array.of(0.2864, -0.0639, -0.1692, 0.6568, -0.2384, 0.9486, 0.1075, -0.5049),
    isovalue: 0
  };
}

export function surroundCaseThirteenWithFaceNeighbors(volume = makeCaseThirteenTunnel()) {
  // A 4x4x4 sample grid has an interior cube at cell row 13. Keep its six face
  // neighbors eligible by supplying just the six one-sample face extensions.
  const grid = {...TOPOLOGY_UNIT_GRID, nx: 4, ny: 4, nz: 4};
  const samples = sampleVolume(grid, (horizontal, vertical, depth) => {
    if ([horizontal, vertical, depth].some(coordinate => coordinate === 0 || coordinate === 3)) {
      return 4;
    }
    return volume.values[horizontal - 1 + 2 * (vertical - 1) + 4 * (depth - 1)];
  });
  const mask = sampleVolume(grid, (horizontal, vertical, depth) => {
    const outsideAxes = [horizontal, vertical, depth].filter(
      coordinate => coordinate === 0 || coordinate === 3
    );
    return Number(outsideAxes.length <= 1);
  });
  return {...samples, validity: Uint32Array.from(mask.values)};
}

export function makeOppositeCheckerboardFaces(
  joined: boolean,
  sweepAxis = 2
): VolumeTopologyFixture {
  // The positive diagonal has product 4 throughout. The opposing diagonal has product
  // 2.5 at both ends and 7.5625 halfway in the joined cube. It stays at 1 in the other cube.
  const values = joined
    ? Float32Array.of(2, -5, -0.5, 2, 2, -0.5, -5, 2)
    : Float32Array.of(2, -1, -1, 2, 2, -1, -1, 2);
  return sampleVolume(TOPOLOGY_UNIT_GRID, (horizontal, vertical, depth) => {
    const coordinates = [horizontal, vertical, depth];
    [coordinates[sweepAxis], coordinates[2]] = [coordinates[2], coordinates[sweepAxis]];
    return values[coordinates[0] + 2 * coordinates[1] + 4 * coordinates[2]];
  });
}

/** Secondary check for the well-separated fixtures. Narrow connections need an analytic oracle. */
export function traceRefinedTopology(values: Float32Array) {
  const subdivisions = 23;
  const length = subdivisions + 1;
  const step = 1 / subdivisions;
  const fine = sampleVolume(
    {...TOPOLOGY_UNIT_GRID, nx: length, ny: length, nz: length, spacing: [step, step, step]},
    (horizontal, vertical, depth) => evaluateTrilinear(values, [horizontal, vertical, depth])
  );
  const mesh = traceVolumeIsosurface(fine);
  return summarizeVolumeTopology(mesh.triangles);
}

export function validateTopologyReadbackCount(
  name: 'count' | 'vertexCount',
  value: number,
  capacity: number
) {
  if (!Number.isInteger(value) || value < 0 || value > capacity) {
    throw new Error(`volume topology test ${name} ${value} must be between 0 and ${capacity}`);
  }
}

function countVertexComponents(adjacency: ReadonlyMap<number, ReadonlySet<number>>) {
  const unseen = new Set(adjacency.keys());
  let components = 0;
  for (const root of unseen) {
    unseen.delete(root);
    const pending = [root];
    components++;
    while (pending.length > 0) {
      for (const vertex of adjacency.get(pending.pop()!) ?? []) {
        if (unseen.delete(vertex)) {
          pending.push(vertex);
        }
      }
    }
  }
  return components;
}

function addNeighbor(adjacency: Map<number, Set<number>>, first: number, second: number) {
  const neighbors = adjacency.get(first) ?? new Set<number>();
  neighbors.add(second);
  adjacency.set(first, neighbors);
}

export function summarizeVolumeTopology(triangles: readonly TopologyTriangle[]) {
  const edges = countVolumeMeshEdges(triangles);
  const adjacency = new Map<number, Set<number>>();
  const vertexLinks = new Map<number, Map<number, Set<number>>>();
  for (const [first, second, third] of triangles) {
    for (const [vertex, previous, next] of [
      [first, third, second],
      [second, first, third],
      [third, second, first]
    ]) {
      const link = vertexLinks.get(vertex) ?? new Map<number, Set<number>>();
      addNeighbor(link, previous, next);
      addNeighbor(link, next, previous);
      vertexLinks.set(vertex, link);
    }
  }
  for (const {
    vertices: [first, second]
  } of edges) {
    addNeighbor(adjacency, first, second);
    addNeighbor(adjacency, second, first);
  }
  return {
    euler: adjacency.size - edges.length + triangles.length,
    components: countVertexComponents(adjacency),
    boundaryEdges: edges.filter(edge => edge.count === 1).length,
    nonManifoldEdges: edges.filter(edge => edge.count > 2).length,
    inconsistentEdges: edges.filter(edge => edge.count === 2 && edge.direction !== 0).length,
    nonManifoldVertices: [...vertexLinks.values()].filter(
      link =>
        countVertexComponents(link) !== 1 ||
        [...link.values()].some(neighbors => neighbors.size > 2)
    ).length
  };
}

export function getSignedVolume(
  positions: readonly number[],
  triangles: readonly TopologyTriangle[]
) {
  let sixTimesVolume = 0;
  for (const triangle of triangles) {
    const [first, second, third] = triangle.map(vertex => vertex * 3);
    sixTimesVolume +=
      positions[first] *
        (positions[second + 1] * positions[third + 2] -
          positions[second + 2] * positions[third + 1]) +
      positions[first + 1] *
        (positions[second + 2] * positions[third] - positions[second] * positions[third + 2]) +
      positions[first + 2] *
        (positions[second] * positions[third + 1] - positions[second + 1] * positions[third]);
  }
  return sixTimesVolume / 6;
}
