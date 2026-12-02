// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type TerrainTriangleRows = readonly [number, number, number];
type Point = readonly [number, number];
type Triangle = {
  hypotenuse: readonly [Point, Point];
  opposite: Point;
  children?: readonly [Triangle, Triangle];
};

// Use 2^-150 units: every float32 sample is even in these units, so midpoints are exact.
const HEIGHT_UNIT_EXPONENT = 150;

function getHeightUnits(heights: Float32Array): bigint[] {
  const bits = new Uint32Array(heights.buffer, heights.byteOffset, heights.length);
  return Array.from(bits, word => {
    const exponent = (word >>> 23) & 0xff;
    if (exponent === 0xff) throw new Error('The terrain oracle requires finite heights');
    const fraction = BigInt(word & 0x7fffff);
    const significand = exponent === 0 ? fraction : (1n << 23n) | fraction;
    const magnitude = significand << BigInt(Math.max(exponent, 1));
    return word >>> 31 === 0 ? magnitude : -magnitude;
  });
}

/** Floor of tolerance * divisor in height units, preserving the caller's binary64 tolerance. */
function getToleranceUnits(tolerance: number, divisor = 1n): bigint {
  if (!(tolerance >= 0 && Number.isFinite(tolerance))) {
    throw new Error('The terrain oracle requires a finite nonnegative tolerance');
  }
  const [bits] = new BigUint64Array(Float64Array.of(tolerance).buffer);
  const exponent = Number((bits >> 52n) & 0x7ffn);
  const fraction = bits & ((1n << 52n) - 1n);
  const significand = exponent === 0 ? fraction : (1n << 52n) | fraction;
  return (
    (significand * divisor) << BigInt(Math.max(exponent, 1) - 1023 - 52 + HEIGHT_UNIT_EXPONENT)
  );
}

function absolute(value: bigint): bigint {
  return value < 0n ? -value : value;
}

function maximum(first: bigint, second: bigint): bigint {
  return first > second ? first : second;
}

/** Exact recursive reference. Reconciles each full layer before evaluating parents. */

export function computeTerrainMeshReference(
  heights: Float32Array,
  side: number,
  maximumError: number,
  accumulate = true
): TerrainTriangleRows[] {
  const edge = side - 1;
  const heightUnits = getHeightUnits(heights);
  const tolerance = getToleranceUnits(maximumError);
  const layers: Triangle[][] = [];
  function sampleRow([column, row]: Point): number {
    return row * side + column;
  }
  function middle([first, second]: readonly [Point, Point]): Point {
    return [(first[0] + second[0]) / 2, (first[1] + second[1]) / 2];
  }
  function create(first: Point, second: Point, opposite: Point, depth: number): Triangle {
    const hypotenuse = [first, second] as const;
    const midpoint = middle(hypotenuse);
    const triangle: Triangle = {hypotenuse, opposite};
    layers[depth] ??= [];
    layers[depth].push(triangle);
    if (midpoint.every(Number.isInteger)) {
      triangle.children = [
        create(opposite, first, midpoint, depth + 1),
        create(second, opposite, midpoint, depth + 1)
      ];
    }
    return triangle;
  }
  create([0, 0], [edge, edge], [0, edge], 0);
  create([edge, edge], [0, 0], [edge, 0], 0);
  const vertexErrors = Array<bigint>(side * side).fill(0n);
  for (const layer of layers.slice(0, -1).reverse()) {
    for (const triangle of layer) {
      const [first, second] = triangle.hypotenuse;
      const midpoint = sampleRow(middle(triangle.hypotenuse));
      const residual = absolute(
        heightUnits[midpoint] -
          (heightUnits[sampleRow(first)] + heightUnits[sampleRow(second)]) / 2n
      );
      let childError = 0n;
      for (const child of triangle.children!) {
        const childMidpoint = middle(child.hypotenuse);
        if (childMidpoint.every(Number.isInteger)) {
          childError = maximum(childError, vertexErrors[sampleRow(childMidpoint)]);
        }
      }
      const bound = accumulate ? residual + childError : maximum(residual, childError);
      vertexErrors[midpoint] = maximum(vertexErrors[midpoint], bound);
    }
  }
  const triangles: TerrainTriangleRows[] = [];
  const pending = [...layers[0]];
  for (const triangle of pending) {
    if (triangle.children && vertexErrors[sampleRow(middle(triangle.hypotenuse))] > tolerance) {
      pending.push(...triangle.children);
    } else {
      triangles.push([
        sampleRow(triangle.hypotenuse[0]),
        sampleRow(triangle.hypotenuse[1]),
        sampleRow(triangle.opposite)
      ]);
    }
  }
  return triangles;
}

export function getTerrainTriangleKeys(triangles: readonly TerrainTriangleRows[]): string[] {
  return triangles.map(rows => [...rows].sort((first, second) => first - second).join(',')).sort();
}

/** Exact error in 2^-150 height units, represented by a rational accumulated from grid areas. */
type TerrainSampleError = {numerator: bigint; denominator: bigint};

export function terrainErrorWithinTolerance(error: TerrainSampleError, tolerance: number): boolean {
  return error.numerator <= getToleranceUnits(tolerance, error.denominator);
}

/** Evaluates every sample with integer barycentric numerators, independently of the bintree. */
export function getTerrainMeshMaximumSampleError(
  heights: Float32Array,
  side: number,
  triangles: readonly TerrainTriangleRows[]
): TerrainSampleError {
  const heightUnits = getHeightUnits(heights);
  const covered = new Set<number>();
  let worst = {numerator: 0n, denominator: 1n};
  const getPoint = (index: number): Point => [index % side, Math.floor(index / side)];
  function cross(first: Point, second: Point, third: Point): number {
    return (
      (second[0] - first[0]) * (third[1] - first[1]) -
      (second[1] - first[1]) * (third[0] - first[0])
    );
  }
  for (const [firstRow, secondRow, thirdRow] of triangles) {
    const first = getPoint(firstRow);
    const second = getPoint(secondRow);
    const third = getPoint(thirdRow);
    const area = cross(first, second, third);
    if (area === 0) throw new Error('Degenerate terrain triangle');
    const winding = Math.sign(area);
    const denominator = BigInt(Math.abs(area));
    for (
      let row = Math.min(first[1], second[1], third[1]);
      row <= Math.max(first[1], second[1], third[1]);
      row++
    ) {
      for (
        let column = Math.min(first[0], second[0], third[0]);
        column <= Math.max(first[0], second[0], third[0]);
        column++
      ) {
        const sample = [column, row] as const;
        const weights = [
          winding * cross(second, third, sample),
          winding * cross(third, first, sample),
          winding * cross(first, second, sample)
        ];
        if (weights.some(weight => weight < 0)) continue;
        const sampleRow = row * side + column;
        covered.add(sampleRow);
        const interpolated =
          BigInt(weights[0]) * heightUnits[firstRow] +
          BigInt(weights[1]) * heightUnits[secondRow] +
          BigInt(weights[2]) * heightUnits[thirdRow];
        const numerator = absolute(interpolated - denominator * heightUnits[sampleRow]);
        if (numerator * worst.denominator > worst.numerator * denominator) {
          worst = {numerator, denominator};
        }
      }
    }
  }
  if (covered.size !== side ** 2) throw new Error('Mesh does not cover all terrain samples');
  return worst;
}

/** A T-junction leaves a one-sided edge strictly inside the grid. */
export function hasTerrainMeshConformingEdges(
  side: number,
  triangles: readonly TerrainTriangleRows[]
): boolean {
  const edges = new Map<string, {count: number; boundary: boolean}>();
  for (const triangle of triangles) {
    for (const [index, first] of triangle.entries()) {
      const second = triangle[(index + 1) % 3];
      const key = `${Math.min(first, second)},${Math.max(first, second)}`;
      const columns = [first % side, second % side];
      const rows = [Math.floor(first / side), Math.floor(second / side)];
      const boundary = [columns, rows].some(
        axis => axis[0] === axis[1] && (axis[0] === 0 || axis[0] === side - 1)
      );
      const edge = edges.get(key) ?? {count: 0, boundary};
      edge.count++;
      edges.set(key, edge);
    }
  }
  return [...edges.values()].every(({count, boundary}) => count === (boundary ? 1 : 2));
}

/** On this terrain, a maximum-of-local-errors tree admits an actual error of 3 at tolerance 2. */
export const ACCUMULATING_TERRAIN = Float32Array.of(
  0,
  0,
  0,
  0,
  0,
  0,
  3,
  1,
  1,
  0,
  0,
  1,
  2,
  1,
  0,
  0,
  1,
  1,
  1,
  0,
  0,
  0,
  0,
  0,
  0
);

/** The midpoint of 2 and -2^-80 differs from 1 by exactly 2^-81. */
export const DYADIC_CANCELLATION_TERRAIN = Float32Array.from(
  {length: 9},
  (_, index) => [2, 1, -(2 ** -80)][index % 3]
);

/** A western boundary peak splits only the first depth-one triangle. */
export const MIXED_DEPTH_TERRAIN = Float32Array.of(0, 0, 0, 4, 0, 0, 0, 0, 0);
/** Leaves at heap rows 5, 6, 7, 8, 9, with a positive-determinant affine. */
export const MIXED_DEPTH_TRIANGLE_ROWS: readonly TerrainTriangleRows[] = [
  [8, 6, 4],
  [2, 8, 4],
  [0, 2, 4],
  [4, 6, 3],
  [0, 4, 3]
];

/** A western-boundary spike affects only the southwest half of the first 2x2 diamond. */
export const CROSS_WORKGROUP_DIAMOND_SIDE = 33;
export const CROSS_WORKGROUP_DIAMOND_TERRAIN = new Float32Array(CROSS_WORKGROUP_DIAMOND_SIDE ** 2);
CROSS_WORKGROUP_DIAMOND_TERRAIN[CROSS_WORKGROUP_DIAMOND_SIDE] = 4;
