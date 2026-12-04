// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURepresentationVolumeGrid} from '../../../src/analysis-core/representation-contract/representation-descriptor';
import {getGPUMeshSignedDistanceFieldParameterValues} from '../../../src/gpu-spatial-analysis/mesh-signed-distance-field/mesh-signed-distance-field-parameters';
import {
  computeWindingReference,
  makeCube
} from '../../gpu-spatial-analysis/winding-number/winding-number-oracle';

type Point = readonly [number, number, number];
type ExactPoint = readonly [bigint, bigint, bigint];
export type ReferenceMesh = ReturnType<typeof makeCube>;

function subtractExact(first: ExactPoint, second: ExactPoint): ExactPoint {
  return [first[0] - second[0], first[1] - second[1], first[2] - second[2]];
}

function dotExact(first: ExactPoint, second: ExactPoint): bigint {
  return first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
}

function crossExact(first: ExactPoint, second: ExactPoint): ExactPoint {
  return [
    first[1] * second[2] - first[2] * second[1],
    first[2] * second[0] - first[0] * second[2],
    first[0] * second[1] - first[1] * second[0]
  ];
}

function packInteger(value: number): bigint {
  return BigInt(value * 2 ** 149);
}

function exactPoint(point: Point): ExactPoint {
  return [packInteger(point[0]), packInteger(point[1]), packInteger(point[2])];
}

function absolute(value: bigint): bigint {
  return value < 0n ? -value : value;
}

/** Exact face and edge classification, with float64 conversion of the exact distance numerators. */
export function getTriangleDistance(
  query: Point,
  first: Point,
  second: Point,
  third: Point
): number {
  const exactFirst = exactPoint(first);
  const exactSecond = subtractExact(exactPoint(second), exactFirst);
  const exactThird = subtractExact(exactPoint(third), exactFirst);
  const exactQuery = subtractExact(exactPoint(query), exactFirst);
  const vertices: ExactPoint[] = [[0n, 0n, 0n], exactSecond, exactThird];
  const normal = crossExact(exactSecond, exactThird);
  const axis =
    absolute(normal[0]) >= absolute(normal[1]) && absolute(normal[0]) >= absolute(normal[2])
      ? 0
      : absolute(normal[1]) >= absolute(normal[2])
        ? 1
        : 2;
  if (normal[axis] !== 0n) {
    const normalSquared = dotExact(normal, normal);
    const residual = dotExact(exactQuery, normal);
    // Coordinates of the orthogonal foot, with a common positive denominator normalSquared.
    const foot: ExactPoint = [
      exactQuery[0] * normalSquared - normal[0] * residual,
      exactQuery[1] * normalSquared - normal[1] * residual,
      exactQuery[2] * normalSquared - normal[2] * residual
    ];
    const inside = vertices.every((start, index) => {
      const end = vertices[(index + 1) % 3];
      const edge = subtractExact(end, start);
      const relative: ExactPoint = [
        foot[0] - start[0] * normalSquared,
        foot[1] - start[1] * normalSquared,
        foot[2] - start[2] * normalSquared
      ];
      return crossExact(edge, relative)[axis] * normal[axis] >= 0n;
    });
    if (inside) {
      const planeResidual = Number(absolute(residual)) * 2 ** -447;
      const twiceArea = Math.hypot(...normal.map(component => Number(component) * 2 ** -298));
      return planeResidual / twiceArea;
    }
  }

  return Math.min(
    ...vertices.map((start, index) => {
      const end = vertices[(index + 1) % 3];
      const edge = subtractExact(end, start);
      const fromStart = subtractExact(exactQuery, start);
      const projection = dotExact(fromStart, edge);
      if (projection <= 0n) {
        return Math.hypot(...fromStart.map(component => Number(component) * 2 ** -149));
      }
      if (projection >= dotExact(edge, edge)) {
        const fromEnd = subtractExact(exactQuery, end);
        return Math.hypot(...fromEnd.map(component => Number(component) * 2 ** -149));
      }
      const area = crossExact(edge, fromStart);
      const numerator = Math.hypot(...area.map(component => Number(component) * 2 ** -298));
      return numerator / Math.hypot(...edge.map(component => Number(component) * 2 ** -149));
    })
  );
}

function roundGridAxis(origin: bigint, spacing: bigint, doubledIndex: number): number {
  // A float32 word is an integer multiple of 2^-149, and a centered index is a half-integer.
  const value = 2n * origin + BigInt(doubledIndex) * spacing;
  if (value === 0n) return 0;
  const magnitude = absolute(value);
  const bitCount = magnitude.toString(2).length;
  if (bitCount < 25) return NaN; // The GPU field accepts normal constructed coordinates or zero.
  const discarded = BigInt(bitCount - 24);
  let significand = magnitude >> discarded;
  const remainder = magnitude - (significand << discarded);
  const half = 1n << (discarded - 1n);
  if (remainder > half || (remainder === half && (significand & 1n) === 1n)) significand++;
  const result = Number(significand) * 2 ** (Number(discarded) - 150);
  return result <= 2 ** 40 ? (value < 0n ? -result : result) : NaN;
}

export function getMeshFieldQueries(
  grid: GPURepresentationVolumeGrid,
  parameters = getGPUMeshSignedDistanceFieldParameterValues(grid)
): Float32Array {
  const {dimensions} = grid;
  const origin = Array.from(parameters.subarray(0, 3), packInteger);
  const spacing = Array.from(parameters.subarray(3, 6), packInteger);
  const shift = grid.sampleLocation === 'cell-center' ? 1 : 0;
  const queries: number[] = [];
  for (let layer = 0; layer < dimensions[2]; layer++) {
    for (let row = 0; row < dimensions[1]; row++) {
      for (let column = 0; column < dimensions[0]; column++) {
        queries.push(
          roundGridAxis(origin[0], spacing[0], 2 * column + shift),
          roundGridAxis(origin[1], spacing[1], 2 * row + shift),
          roundGridAxis(origin[2], spacing[2], 2 * layer + shift)
        );
      }
    }
  }
  return new Float32Array(queries);
}

function getPoint(data: Float32Array, row: number): Point {
  return [data[3 * row], data[3 * row + 1], data[3 * row + 2]];
}

export function getMeshFieldReference(
  mesh: ReferenceMesh,
  grid: GPURepresentationVolumeGrid,
  options: {maximumTriangles?: number; windingTolerance?: number} = {}
) {
  const {maximumTriangles = Infinity, windingTolerance} = options;
  const parameters = getGPUMeshSignedDistanceFieldParameterValues({...grid, windingTolerance});
  const queries = getMeshFieldQueries(grid, parameters);
  const triangleCount = mesh.triangles.length / 3;
  const winding = computeWindingReference(mesh, queries, 0.5, maximumTriangles).windingNumber;
  const points = winding.map((_, row) => getPoint(queries, row));
  const unsignedDistances = points.map(query => {
    if (!query.every(Number.isFinite)) return NaN;
    let distance = Infinity;
    for (let index = 0; index < Math.min(triangleCount, maximumTriangles); index++) {
      const first = getPoint(mesh.positions, mesh.triangles[3 * index]);
      const second = getPoint(mesh.positions, mesh.triangles[3 * index + 1]);
      const third = getPoint(mesh.positions, mesh.triangles[3 * index + 2]);
      if (![...first, ...second, ...third].every(Number.isFinite)) return NaN;
      distance = Math.min(distance, getTriangleDistance(query, first, second, third));
    }
    return Number.isFinite(distance) ? distance : NaN;
  });
  const distances = unsignedDistances.map((magnitude, row) => {
    if (maximumTriangles < triangleCount || !Number.isFinite(magnitude)) return NaN;
    if (magnitude === 0) return 0;
    if (!Number.isFinite(winding[row])) return NaN;
    if (winding[row] < 0.5 - parameters[6]) return magnitude;
    if (winding[row] > 0.5 + parameters[6]) return -magnitude;
    return NaN;
  });
  const validity = distances.map(value => Number(Number.isFinite(value)));
  const unresolvedCount =
    triangleCount === 0
      ? points.filter(point => !point.every(Number.isFinite)).length
      : validity.filter(value => value === 0).length;
  return {points, distances, unsignedDistances, windingNumber: winding, validity, unresolvedCount};
}

/** Analytic signed distance to a centered box. */
export function getBoxDistance(point: Point, halfExtent = 1): number {
  const offsets = point.map(value => Math.abs(value) - halfExtent);
  return (
    Math.hypot(...offsets.map(value => Math.max(0, value))) + Math.min(0, Math.max(...offsets))
  );
}

export const BOX_GRID: GPURepresentationVolumeGrid = {
  dimensions: [4, 3, 3],
  sampleLocation: 'cell-center',
  origin: [-0.625, -1.25, -1.75],
  spacing: [0.75, 1, 1.5]
};

export const SPHERE_GRID: GPURepresentationVolumeGrid = {
  dimensions: [7, 3, 2],
  sampleLocation: 'lattice-point',
  origin: [-1.0625, -0.375, -0.125],
  spacing: [0.375, 0.375, 0.625]
};

export const OPEN_BOX_GRID: GPURepresentationVolumeGrid = {
  dimensions: [1, 1, 3],
  sampleLocation: 'lattice-point',
  origin: [0, 0, 0.875],
  spacing: [1, 1, 0.25]
};

export const FLIPPED_BOX_GRID: GPURepresentationVolumeGrid = {
  dimensions: [1, 1, 5],
  sampleLocation: 'lattice-point',
  origin: [0, 0, 0],
  spacing: [1, 1, 0.25]
};

export const DISTANCE_SEARCH_POINT_GRID: GPURepresentationVolumeGrid = {
  dimensions: [2, 1, 1],
  sampleLocation: 'lattice-point',
  origin: [0, 0, 0],
  spacing: [16, 1, 1]
};

/** Each half of the four-leaf tree contains two copies of one point triangle. */
export function makeDistanceSearchPointMesh(otherPoint: number): ReferenceMesh {
  return {
    kind: 'triangle-mesh',
    positions: Float32Array.of(otherPoint, 0, 0, 0, 0, 0),
    triangles: Uint32Array.of(0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1)
  };
}

/** Analytic unsigned distances from the two query coordinates to the two point locations. */
export function getDistanceSearchPointMagnitudes(otherPoint: number): number[] {
  return [0, Math.min(16, Math.abs(16 - otherPoint))];
}

/** At the origin the first box has gap zero, its triangle is sqrt(2) away, and the point is one away. */
export const DISTANCE_SEARCH_LOOSE_BOX: ReferenceMesh = {
  kind: 'triangle-mesh',
  positions: Float32Array.of(2, 0, 0, 0, 2, 0, 2, 2, 0, 1, 0, 0),
  triangles: Uint32Array.of(0, 1, 2, 3, 3, 3)
};

export const FACE_PROJECTION_MESH: ReferenceMesh = {
  kind: 'triangle-mesh',
  positions: Float32Array.of(
    -(2 ** 20),
    -(2 ** 20),
    0,
    0,
    0,
    0,
    -(2 ** 20),
    0,
    0,
    3 / 128,
    -1 / 64,
    1 / 256
  ),
  triangles: Uint32Array.of(0, 1, 2, 3, 3, 3)
};

export const FACE_PROJECTION_GRID: GPURepresentationVolumeGrid = {
  dimensions: [1, 1, 1],
  sampleLocation: 'lattice-point',
  origin: [1 / 64, -1 / 64, 1 / 256],
  spacing: [1, 1, 1]
};

export const SEGMENT_RESIDUAL_MESH: ReferenceMesh = {
  kind: 'triangle-mesh',
  positions: Float32Array.of(0, 0, 0, 3, 1, 0),
  triangles: Uint32Array.of(0, 1, 0)
};

export const SEGMENT_RESIDUAL_GRID: GPURepresentationVolumeGrid = {
  dimensions: [1, 1, 1],
  sampleLocation: 'lattice-point',
  origin: [1, Math.fround(1 / 3), 0],
  spacing: [1, 1, 1]
};

export const LOWER_WINDING_BAND_MESH: ReferenceMesh = {
  kind: 'triangle-mesh',
  positions: Float32Array.of(0, 0, 4096, 3, 0, 4096, 0, 3, 4096),
  triangles: Uint32Array.of(0, 1, 2)
};

export const LOWER_WINDING_BAND_GRID: GPURepresentationVolumeGrid = {
  dimensions: [1, 1, 1],
  sampleLocation: 'lattice-point',
  origin: [0, 0, 0],
  spacing: [1, 1, 1]
};

export const LOWER_WINDING_BAND_TOLERANCE = 0.5 - 2 ** -25;

export const CAVITY_GRID: GPURepresentationVolumeGrid = {
  dimensions: [8, 1, 1],
  sampleLocation: 'lattice-point',
  origin: [-0.25, 0.125, 0],
  spacing: [0.25, 1, 1]
};

export const CANCELLING_FACE_GRID: GPURepresentationVolumeGrid = {
  dimensions: [1, 1, 1],
  sampleLocation: 'lattice-point',
  origin: [0, 0.5, 2 ** -26],
  spacing: [1, 1, 1]
};

export const CANCELLING_FACE: ReferenceMesh = {
  kind: 'triangle-mesh',
  positions: Float32Array.of(-1, 0, 1, 0, 1, 0, 1, 0, -1),
  triangles: Uint32Array.of(0, 1, 2)
};

export const CANCELLING_PLACEMENT_GRID: GPURepresentationVolumeGrid = {
  dimensions: [4, 1, 1],
  sampleLocation: 'lattice-point',
  origin: [-(3 + 2 ** -21), 0, 0],
  spacing: [1 + 2 ** -23, 1, 1]
};

export const THIN_FACE_GRID: GPURepresentationVolumeGrid = {
  dimensions: [1, 1, 1],
  sampleLocation: 'lattice-point',
  origin: [0.5, 2 ** -29, 0],
  spacing: [1, 1, 1]
};

export const THIN_FACE: ReferenceMesh = {
  kind: 'triangle-mesh',
  positions: Float32Array.of(0, 0, 0, 1, 0, 0, 1, 2 ** -27, 0),
  triangles: Uint32Array.of(0, 1, 2)
};

export const X_PLANE_FACE: ReferenceMesh = {
  kind: 'triangle-mesh',
  positions: Float32Array.of(0, -1, -1, 0, 1, -1, 0, 0, 1),
  triangles: Uint32Array.of(0, 1, 2)
};

/** The first 64 triangles have distance four at the origin. Triangle 65 reduces it to one. */
export function makeLateNearestMesh(): ReferenceMesh {
  const positions = new Float32Array(18);
  for (const [row, coordinate] of X_PLANE_FACE.positions.entries()) {
    positions[row] = row % 3 === 0 ? 4 : coordinate;
    positions[row + 9] = row % 3 === 0 ? 1 : coordinate;
  }
  const triangles = Uint32Array.from({length: 65 * 3}, (_, index) =>
    index < 64 * 3 ? index % 3 : (index % 3) + 3
  );
  return {kind: 'triangle-mesh', positions, triangles};
}

/** Solid angle of the unit box's square lid at distance height along its normal, divided by 4π. */
export function getLidWinding(height: number): number {
  return Math.atan(1 / (height * Math.sqrt(height * height + 2))) / Math.PI;
}

export function makeFlippedBox(): ReferenceMesh {
  const mesh = makeCube();
  mesh.triangles.set([4, 6, 5, 4, 7, 6], mesh.triangles.length - 6);
  return mesh;
}

/** Two projected refinements of an outward unit octahedron, giving 128 triangles. */
export function makeSphereMesh(): ReferenceMesh {
  type Face = readonly [Point, Point, Point];
  const faces: Face[] = [];
  for (const signX of [-1, 1]) {
    for (const signY of [-1, 1]) {
      for (const signZ of [-1, 1]) {
        const first: Point = [signX, 0, 0];
        const second: Point = [0, signY, 0];
        const third: Point = [0, 0, signZ];
        faces.push(signX * signY * signZ > 0 ? [first, second, third] : [first, third, second]);
      }
    }
  }
  const midpoint = (first: Point, second: Point): Point => {
    const sum = [first[0] + second[0], first[1] + second[1], first[2] + second[2]];
    const magnitude = Math.hypot(...sum);
    return [sum[0] / magnitude, sum[1] / magnitude, sum[2] / magnitude];
  };
  const subdivide = ([first, second, third]: Face): Face[] => {
    const firstMiddle = midpoint(first, second);
    const secondMiddle = midpoint(second, third);
    const thirdMiddle = midpoint(third, first);
    return [
      [first, firstMiddle, thirdMiddle],
      [firstMiddle, second, secondMiddle],
      [thirdMiddle, secondMiddle, third],
      [firstMiddle, secondMiddle, thirdMiddle]
    ];
  };
  const positions = new Float32Array(faces.flatMap(subdivide).flatMap(subdivide).flat(2));
  return {
    kind: 'triangle-mesh',
    positions,
    triangles: Uint32Array.from({length: positions.length / 3}, (_, index) => index)
  };
}

export const UNIT_SPHERE_MINIMUM_FACET_RADIUS = Math.sqrt(2 / 3);
