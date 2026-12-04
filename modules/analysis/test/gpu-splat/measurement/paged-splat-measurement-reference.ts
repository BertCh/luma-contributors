// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Point3} from './splat-measurement-reference';

type Point2 = readonly [number, number];
export type PagedReferenceGaussian = {centre: Point3; worldScales: Point3; opacity: number};

export const PAGED_GRID = {origin: [0, 0, 0], cellSize: 1, dimensions: [4, 2, 2]} as const;
export const PAGED_ISOVALUE = 0.26;
export const PAGED_SCALE = [1, 1, 0.5] as const;
export const PAGED_CENTERS = [
  [1.5, 1, 0.5],
  [2.5, 1, 0.5]
] as const;
export const PAGED_SECOND_WORLD_SCALE = [1.0625, 1, 0.5] as const;
export const PAGED_QUERIES = [
  [0.5, 1, 0.5],
  [2, 1, 2],
  [3.5, 2, 0.7]
] as const;

/** Direct float64 Gaussian evaluation for axis-aligned fixture covariances. */
export function pagedGaussianDensity(
  point: Point3,
  {centre, worldScales, opacity}: PagedReferenceGaussian
): number {
  const squared = point.reduce(
    (sum, coordinate, axis) => sum + ((coordinate - centre[axis]) / worldScales[axis]) ** 2,
    0
  );
  return squared <= 9 ? Math.fround(opacity) * Math.exp(-squared / 2) : 0;
}

export function makePagedReferenceRows(opacity: number): PagedReferenceGaussian[] {
  return [
    {centre: PAGED_CENTERS[0], worldScales: PAGED_SCALE, opacity},
    {centre: PAGED_CENTERS[1], worldScales: PAGED_SECOND_WORLD_SCALE, opacity}
  ];
}

/**
 * For the fixture's Gaussians, reflection about y=1 makes the density equal at both
 * y centres. At every x centre the lower z sample is inside and the upper is outside.
 * The interpolated surface is the x-z chain extruded through one unit of y. This avoids
 * the marching-cubes table, GPU fixed-point accumulator, BVH and triangle-distance formulas.
 */
export function referencePagedStrip(rows: readonly PagedReferenceGaussian[]): Point2[] {
  return [0.5, 1.5, 2.5, 3.5].map((horizontal): Point2 => {
    const lower = rows.reduce(
      (sum, row) => sum + pagedGaussianDensity([horizontal, 0.5, 0.5], row),
      0
    );
    const upper = rows.reduce(
      (sum, row) => sum + pagedGaussianDensity([horizontal, 0.5, 1.5], row),
      0
    );
    if (!(upper < PAGED_ISOVALUE && lower > PAGED_ISOVALUE)) {
      throw new Error('The paged measurement oracle needs one crossing on each vertical edge');
    }
    return [horizontal, 0.5 + (lower - PAGED_ISOVALUE) / (lower - upper)];
  });
}

export function referencePagedArea(strip: readonly Point2[]): number {
  return strip
    .slice(1)
    .reduce(
      (sum, point, index) =>
        sum + Math.hypot(point[0] - strip[index][0], point[1] - strip[index][1]),
      0
    );
}

function distanceToStrip(point: Point2, strip: readonly Point2[]): number {
  return Math.min(
    ...strip.slice(1).map((end, index) => {
      const start = strip[index];
      const horizontal = end[0] - start[0];
      const vertical = end[1] - start[1];
      const projection =
        ((point[0] - start[0]) * horizontal + (point[1] - start[1]) * vertical) /
        (horizontal ** 2 + vertical ** 2);
      const fraction = Math.max(0, Math.min(1, projection));
      return Math.hypot(
        point[0] - (start[0] + fraction * horizontal),
        point[1] - (start[1] + fraction * vertical)
      );
    })
  );
}

export function referencePagedPointDistance(point: Point3, strip: readonly Point2[]): number {
  const transverse = Math.max(0.5 - point[1], point[1] - 1.5, 0);
  return Math.hypot(transverse, distanceToStrip([point[0], point[2]], strip));
}

/** The secondary fixture lies strictly below the primary at every x; their strips are disjoint. */
export function referencePagedComparison(
  first: readonly Point2[],
  second: readonly Point2[]
): number {
  return Math.min(
    ...first.map(point => distanceToStrip(point, second)),
    ...second.map(point => distanceToStrip(point, first))
  );
}

export function referencePagedSignedField(strip: readonly Point2[]): number[] {
  const field: number[] = [];
  for (const layer of [0.5, 1.5]) {
    for (const row of [0.5, 1.5]) {
      for (const column of [0.5, 1.5, 2.5, 3.5]) {
        field.push((layer < 1 ? -1 : 1) * referencePagedPointDistance([column, row, layer], strip));
      }
    }
  }
  return field;
}
