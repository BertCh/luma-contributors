// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {PointCloudRasterGrid} from '../../../src/pointcloud-analysis/operations/gpu-pointcloud-surfaces';

export const SURFACE_GRID: PointCloudRasterGrid = {
  width: 3,
  height: 2,
  origin: [10, -2],
  cellSize: 2
};

// Each line is one XYZ row. The first four points share a cell with two possible ground points.
export const SURFACE_POSITIONS = Float32Array.from(
  [
    [10.25, 0.5, 4],
    [11, 1, 1],
    [10.5, 0.25, 10],
    [10.5, 0.25, 3],
    [12, 0, -4],
    [13, 1.5, -7],
    [11, -1, 0],
    [10, -2, 2],
    [13, -0.5, -3],
    [13.5, -0.25, -1],
    [14.5, 0.5, Number.NaN],
    [16, 1, 99],
    [15, 2, 100],
    [9.5, 0.5, 101]
  ].flat()
);
export const SURFACE_CLASSIFICATIONS = Uint32Array.of(2, 2, 5, 5, 5, 5, 2, 5, 2, 5, 2, 2, 2, 2);

/** Small-fixture oracle. Scan the original points in each world-space cell's half-open rectangle. */
export function computeSurfacesReference(
  positions: Float32Array,
  classifications: Uint32Array,
  grid: PointCloudRasterGrid,
  groundClass = 2
) {
  const cellCount = grid.width * grid.height;
  const terrain = new Float32Array(cellCount);
  const surface = new Float32Array(cellCount);
  const canopy = new Float32Array(cellCount);
  const coverage = new Uint32Array(cellCount);
  const terrainValidity = new Uint32Array(cellCount);
  const surfaceValidity = new Uint32Array(cellCount);
  const canopyValidity = new Uint32Array(cellCount);
  const originX = Math.fround(grid.origin[0]);
  const originY = Math.fround(grid.origin[1]);
  const cellSize = Math.fround(grid.cellSize);

  for (let row = 0; row < grid.height; row++) {
    const rowFromBottom = grid.rowDirection === 'north' ? row : grid.height - 1 - row;
    const bottom = originY + rowFromBottom * cellSize;
    const top = originY + (rowFromBottom + 1) * cellSize;
    for (let column = 0; column < grid.width; column++) {
      const left = originX + column * cellSize;
      const right = originX + (column + 1) * cellSize;
      const cell = row * grid.width + column;
      let lowestGround = Infinity;
      let highestPoint = -Infinity;
      for (let point = 0; point < classifications.length; point++) {
        const offset = point * 3;
        const x = positions[offset];
        const y = positions[offset + 1];
        const elevation = positions[offset + 2];
        if (x >= left && x < right && y >= bottom && y < top && Number.isFinite(elevation)) {
          highestPoint = Math.max(highestPoint, elevation);
          if (classifications[point] === groundClass) {
            lowestGround = Math.min(lowestGround, elevation);
          }
        }
      }
      if (highestPoint !== -Infinity) {
        surface[cell] = highestPoint;
        surfaceValidity[cell] = 1;
        coverage[cell] = 1;
      }
      if (lowestGround !== Infinity) {
        terrain[cell] = lowestGround;
        terrainValidity[cell] = 1;
        coverage[cell] += 2;
        const height = Math.fround(highestPoint - lowestGround);
        if (Number.isFinite(height)) {
          canopy[cell] = height;
          canopyValidity[cell] = 1;
        } else {
          coverage[cell] += 4;
        }
      }
    }
  }

  return {terrain, surface, canopy, coverage, terrainValidity, surfaceValidity, canopyValidity};
}
