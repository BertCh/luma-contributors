// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';

export type Point = readonly [number, number, number];
type Triangle = readonly [number, number, number];

export const NEAREST_GROUND: readonly Point[] = [
  [2, 0, 11],
  [-2, 0, 90],
  [0, 0, -100],
  [0, 1, NaN],
  [3, 7, 130]
];
export const NEAREST_MASK = [1, 1, 0, 1, 1];
export const NEAREST_QUERIES: readonly Point[] = [
  [0, 0, 20],
  [2, 0, 3],
  [-3, 0, 100],
  [100, 100, 145],
  [NaN, 0, 0]
];

export const DELAUNAY_GROUND: readonly Point[] = [
  [0, 0, 10],
  [4, 0, 18],
  [0, 4, -2],
  [4, 2, 24],
  [0, 0, 1000], // Duplicate XY, higher source row.
  [1, 2, 200], // Masked.
  [2, 1, NaN]
];
export const DELAUNAY_MASK = [1, 1, 1, 1, 1, 0, 1];
// (4, 2) is inside the circle of [(0, 0), (4, 0), (0, 4)] (squared radius 8,
// squared distance 4). The Delaunay diagonal therefore joins rows 0 and 3.
export const DELAUNAY_TRIANGLES: readonly Triangle[] = [
  [0, 1, 3],
  [0, 3, 2]
];
export const DELAUNAY_QUERIES: readonly Point[] = [
  [2, 0.5, 20],
  [1, 2, 0],
  [2, 1, 22],
  [4, 2, 23],
  [3, 3, 120],
  [0, 0, Infinity]
];

export const GEOID_GRID: GPURasterMetadata = {
  width: 2,
  height: 2,
  affine: [2, 1, 10, 0, -2, 20],
  pixelInterpretation: 'point'
};
export const GEOID_QUERIES: readonly (readonly [number, number])[] = [
  [10, 20], // First sample center.
  [11, 19], // 1/4 column and 1/2 row.
  [9.5, 20], // Outside the sample-center rectangle.
  [13, 18], // Last sample center.
  [NaN, 19]
];

export const NEAR_TIE_GROUND: readonly Point[] = [
  [1, 2 ** -28, 3],
  [1, 0, 11]
];
export const NEAR_TIE_QUERY: Point = [0, 0, 20];
export const MIDPOINT_GROUND: readonly Point[] = [
  [0, 0, 4096],
  [2, 0, 4096 + 2 ** -11],
  [0, 2, 4096]
];
export const MIDPOINT_QUERY: Point = [1, 0, 4096];

const float32Word = new DataView(new ArrayBuffer(4));

/** Decode the stored coordinate as an exact integer in units of 2^-149. */
function getFloat32Integer(value: number): bigint {
  float32Word.setFloat32(0, value);
  const bits = float32Word.getUint32(0);
  const exponent = (bits >>> 23) & 0xff;
  const fraction = bits & 0x7fffff;
  const significand = BigInt(fraction + (exponent === 0 ? 0 : 0x800000));
  const magnitude = significand << BigInt(Math.max(0, exponent - 1));
  return bits >>> 31 ? -magnitude : magnitude;
}

export function nearestGroundReference(
  query: Point,
  ground: readonly Point[],
  mask?: readonly number[]
): number | undefined {
  if (!query.every(component => Number.isFinite(Math.fround(component)))) return undefined;
  const queryX = getFloat32Integer(query[0]);
  const queryY = getFloat32Integer(query[1]);
  let distance: bigint | undefined;
  let elevation: number | undefined;
  for (const [row, point] of ground.entries()) {
    if (
      (mask && !mask[row]) ||
      !point.every(component => Number.isFinite(Math.fround(component)))
    ) {
      continue;
    }
    const deltaX = queryX - getFloat32Integer(point[0]);
    const deltaY = queryY - getFloat32Integer(point[1]);
    const candidate = deltaX * deltaX + deltaY * deltaY;
    if (distance === undefined || candidate < distance) {
      distance = candidate;
      elevation = Math.fround(point[2]);
    }
  }
  return elevation;
}

/** Solve the surface plane in each known triangle instead of reproducing tessellation or traversal. */
export function triangulatedGroundReference(
  query: Point,
  ground: readonly Point[],
  triangles: readonly Triangle[]
): number | undefined {
  for (const [firstRow, secondRow, thirdRow] of triangles) {
    const [first, second, third] = [ground[firstRow], ground[secondRow], ground[thirdRow]];
    const firstEdgeX = second[0] - first[0];
    const firstEdgeY = second[1] - first[1];
    const secondEdgeX = third[0] - first[0];
    const secondEdgeY = third[1] - first[1];
    const deltaX = query[0] - first[0];
    const deltaY = query[1] - first[1];
    const determinant = firstEdgeX * secondEdgeY - firstEdgeY * secondEdgeX;
    if (determinant === 0) continue;
    const alongFirst = (deltaX * secondEdgeY - deltaY * secondEdgeX) / determinant;
    const alongSecond = (firstEdgeX * deltaY - firstEdgeY * deltaX) / determinant;
    if (alongFirst >= 0 && alongSecond >= 0 && alongFirst + alongSecond <= 1) {
      return first[2] + alongFirst * (second[2] - first[2]) + alongSecond * (third[2] - first[2]);
    }
  }
  return undefined;
}

export function geoidReference(
  point: readonly [number, number],
  grid: GPURasterMetadata,
  values: readonly number[],
  validity?: readonly number[],
  noDataValue?: number
): number | undefined {
  const [columnX, rowX, originX, columnY, rowY, originY] = grid.affine;
  const determinant = columnX * rowY - columnY * rowX;
  const deltaX = point[0] - originX;
  const deltaY = point[1] - originY;
  const center = grid.pixelInterpretation === 'area' ? 0.5 : 0;
  const column = (rowY * deltaX - rowX * deltaY) / determinant - center;
  const row = (columnX * deltaY - columnY * deltaX) / determinant - center;
  if (!(column >= 0 && row >= 0 && column <= grid.width - 1 && row <= grid.height - 1)) {
    return undefined;
  }

  const read = (cellColumn: number, cellRow: number): number | undefined => {
    const cell = cellRow * grid.width + cellColumn;
    const value = values[cell];
    return Number.isFinite(value) && value !== noDataValue && (!validity || validity[cell])
      ? value
      : undefined;
  };
  const interpolateRow = (cellRow: number): number | undefined => {
    const left = read(Math.floor(column), cellRow);
    if (left === undefined || Number.isInteger(column)) return left;
    const right = read(Math.ceil(column), cellRow);
    return right === undefined ? undefined : left + (right - left) * (column - Math.floor(column));
  };
  const top = interpolateRow(Math.floor(row));
  if (top === undefined || Number.isInteger(row)) return top;
  const bottom = interpolateRow(Math.ceil(row));
  return bottom === undefined ? undefined : top + (bottom - top) * (row - Math.floor(row));
}
