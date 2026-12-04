// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {PointCloudRasterGrid} from '../../../src/pointcloud-analysis/operations/gpu-pointcloud-surfaces';

type Point = readonly [number, number, number];
export type ClothScene = {
  grid: PointCloudRasterGrid;
  points: readonly Point[];
  mask?: readonly number[];
  maximumIterations: number;
};

// Dyadic values give exact float32 and float64 updates on the small fixtures below.
export const CLOTH_TEST_SETTINGS = {
  gravityStep: 0.25,
  stiffness: 0.25,
  convergenceTolerance: 0,
  threshold: 0.5
};

/**
 * Test oracle using the float32 input encoding and float64 mass integration in positive-up
 * coordinates. Enumerate undirected springs once and deposit equal and opposite forces,
 * then integrate the overdamped masses against their per-particle ceilings.
 */
export function simulateClothReference(
  {grid, points, mask, maximumIterations}: ClothScene,
  settings = CLOTH_TEST_SETTINGS
) {
  const {width, height} = grid;
  const [originX, originY] = grid.origin.map(Math.fround);
  const cellSize = Math.fround(grid.cellSize);
  const uploadedPoints = points.map(point => point.map(Math.fround));
  const gravityStep = Math.fround(settings.gravityStep);
  const stiffness = Math.fround(settings.stiffness);
  const tolerance = Math.fround(settings.convergenceTolerance);
  const threshold = Math.fround(settings.threshold);
  const cellCount = width * height;
  const ceilings = new Array<number>(cellCount).fill(Infinity);
  const pointCells = uploadedPoints.map(([pointX, pointY, elevation], pointRow) => {
    if (
      mask?.[pointRow] === 0 ||
      ![pointX, pointY, elevation].every(Number.isFinite) ||
      Math.abs(elevation) > 2 ** 120
    ) {
      return -1;
    }
    if (pointX < originX || pointY < originY) return -1;
    const offsetX = Math.fround(pointX - originX);
    const offsetY = Math.fround(pointY - originY);
    if (!Number.isFinite(offsetX) || !Number.isFinite(offsetY)) return -1;
    const column = Math.floor(Math.fround(offsetX / cellSize));
    const northRow = Math.floor(Math.fround(offsetY / cellSize));
    if (column < 0 || column >= width || northRow < 0 || northRow >= height) return -1;
    const row = grid.rowDirection === 'north' ? northRow : height - 1 - northRow;
    const cell = row * width + column;
    ceilings[cell] = Math.min(ceilings[cell], elevation);
    return cell;
  });

  const supported = ceilings.filter(Number.isFinite);
  const hasSupport = supported.length > 0;
  const highestReturn = hasSupport ? Math.max(...supported) : 0;
  const initialPlane = hasSupport ? Math.min(...supported) : 0;
  const limits = ceilings.map(ceiling => Math.min(ceiling, highestReturn));
  const springs: [number, number][] = [];
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const cell = row * width + column;
      if (row + 1 < height) springs.push([cell, cell + width]);
      if (column + 1 < width) springs.push([cell, cell + 1]);
    }
  }
  let groundSurface = ceilings.map(() => initialPlane);
  let iterationCount = 0;
  let converged = !hasSupport;
  while (!converged && iterationCount < maximumIterations) {
    const force = ceilings.map(() => gravityStep);
    for (const [first, second] of springs) {
      const difference = (groundSurface[second] - groundSurface[first]) * stiffness;
      force[first] += difference;
      force[second] -= difference;
    }
    const next = groundSurface.map((elevation, cell) =>
      Math.min(limits[cell], elevation + force[cell])
    );
    converged = next.every(
      (elevation, cell) => Math.abs(elevation - groundSurface[cell]) <= tolerance
    );
    groundSurface = next;
    iterationCount++;
  }
  return {
    groundSurface: groundSurface.map(Math.fround),
    validity: pointCells.map(cell => Number(cell >= 0)),
    groundMask: pointCells.map((cell, pointRow) =>
      Number(cell >= 0 && Math.abs(uploadedPoints[pointRow][2] - groundSurface[cell]) <= threshold)
    ),
    status: {
      iterationCount,
      converged: Number(converged),
      iterationLimitReached: Number(!converged),
      complete: Number(converged),
      approximation: Number(hasSupport)
    }
  };
}

export const FLAT_CLOTH: ClothScene = {
  grid: {origin: [8, 16], cellSize: 2, width: 3, height: 2},
  points: [
    [10, 18, -2.5], // Exactly at an interior XY edge and at the classification threshold.
    [13, 17, -3],
    [10, 18, -1],
    [10, 18, -3], // Lowest point arrives after both elevated returns.
    [14, 17, -50], // Half-open boundary.
    [9, 19, -60], // Masked return cannot lower the starting plane.
    [9, 17, NaN],
    [9, 17, 2 ** 121]
  ],
  mask: [2, 1, 1, 1, 1, 0, 1, 1],
  maximumIterations: 5
};

export const ROOF_CLOTH: ClothScene = {
  grid: {origin: [0, 0], cellSize: 1, width: 3, height: 3},
  points: [
    [1.5, 1.5, 6],
    [0.5, 0.5, -2],
    [1.5, 0.5, -2],
    [2.5, 0.5, -2],
    [0.5, 1.5, -2],
    [2.5, 1.5, -2],
    [0.5, 2.5, -2],
    [1.5, 2.5, -2],
    [2.5, 2.5, -2]
  ],
  maximumIterations: 5
};

export const SLOPE_CLOTH: ClothScene = {
  grid: {origin: [0, 0], cellSize: 1, width: 3, height: 2},
  points: [
    [2, 1, 10.75],
    [0, 0, 10],
    [0, 1, 10.25],
    [2, 0, 10.5],
    [1, 1, 10.5],
    [1, 0, 10.25]
  ],
  maximumIterations: 7
};

export const GAP_CLOTH: ClothScene = {
  grid: {origin: [0, 0], cellSize: 1, width: 5, height: 1},
  points: [
    [0, 0, 8],
    [1, 0, 0],
    [3, 0, 0],
    [4, 0, 0]
  ],
  maximumIterations: 2
};

export const UNEQUAL_CLOTH_SETTINGS = {...CLOTH_TEST_SETTINGS, gravityStep: 0.125};

export const STOPPING_CLOTH: ClothScene = {
  grid: {origin: [0, 0], cellSize: 1, width: 3, height: 1},
  points: [
    [0, 0, 0],
    [1, 0, 0.5],
    [2, 0, 0]
  ],
  maximumIterations: 5
};
export const STOPPING_CLOTH_SETTINGS = {
  ...CLOTH_TEST_SETTINGS,
  convergenceTolerance: 0.125,
  threshold: 0.125
};

export function makeDatumCloth(originElevation: number, maximumIterations = 5): ClothScene {
  return {
    grid: {origin: [0, 0], cellSize: 1, width: 2, height: 1},
    points: [
      [0, 0, originElevation],
      [1, 0, originElevation + 2 ** -14]
    ],
    maximumIterations
  };
}

export const DATUM_CLOTH_SETTINGS = {
  gravityStep: 2 ** -16,
  stiffness: 0,
  convergenceTolerance: 0,
  threshold: 0
};

export const FLOAT32_EDGE_CLOTH: ClothScene = {
  grid: {origin: [0, 0], cellSize: 1, width: 1, height: 1},
  points: [
    [0.5, 0, 0],
    [1 - 2 ** -26, 0, 8]
  ],
  maximumIterations: 3
};

export const LOWER_FACE_CLOTH: ClothScene = {
  grid: {origin: [0, 0], cellSize: 2 ** 80, width: 1, height: 2},
  points: [
    [-(2 ** -80), 0, 2],
    [0, -(2 ** -80), 3],
    [0, 0, 6],
    [0, 2 ** 80, 6.25]
  ],
  maximumIterations: 3
};

export const OVERFLOWING_OFFSET_CLOTH: ClothScene = {
  grid: {origin: [-(2 ** 127), 0], cellSize: 2 ** 127, width: 3, height: 1},
  points: [
    [2 ** 127, 0, -10],
    [0, 0, 5]
  ],
  maximumIterations: 3
};
