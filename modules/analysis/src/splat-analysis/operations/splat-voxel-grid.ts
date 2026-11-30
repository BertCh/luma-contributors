// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Largest grid axis, keeping cell-centre indices exactly representable in float32. */
export const GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS = 8192;

/** Largest grid volume, fitting one four-byte field in a 128 MiB storage binding. */
export const GPU_SPLAT_MAXIMUM_VOXEL_CELLS = 33554432;

/** A regular, axis-aligned grid of cubic cells in the local Cartesian scene frame. */
export type GPUSplatVoxelGrid = {
  /** Minimum corner of cell (0, 0, 0), in scene units. */
  origin: readonly [number, number, number];
  /** Edge length in scene units, positive and normal when encoded as float32. */
  cellSize: number;
  /** Cell counts along x, y and z. */
  dimensions: readonly [number, number, number];
};

/** Validates the affine and dimensions of a voxel grid and returns its cell count. */
export function validateSplatVoxelGrid(id: string, grid: GPUSplatVoxelGrid): number {
  validateRequirement(id, grid != null, 'grid must be given');
  validateRequirement(id, grid.origin?.length === 3, 'grid.origin must have 3 coordinates');
  validateRequirement(id, grid.dimensions?.length === 3, 'grid.dimensions must have 3 axes');
  validateFiniteNumber(id, 'grid.cellSize', grid.cellSize);
  validateRequirement(
    id,
    Math.fround(grid.cellSize) > 0 && Number.isFinite(Math.fround(1 / Math.fround(grid.cellSize))),
    'grid.cellSize must be positive with a finite float32 reciprocal'
  );
  // Subnormal cell sizes can be flushed to zero by GPU arithmetic even when their reciprocal fits.
  validateFiniteNumber(id, 'grid.cellSize', grid.cellSize, 2 ** -126);
  for (const [axis, dimension] of grid.dimensions.entries()) {
    validateCapacity(
      id,
      `grid.dimensions[${axis}]`,
      dimension,
      1,
      GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS,
      'GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS'
    );
    validateFiniteNumber(id, `grid.origin[${axis}]`, grid.origin[axis]);
  }
  const [columns, rows, layers] = grid.dimensions;
  const cellCount = columns * rows * layers;
  validateCapacity(
    id,
    'grid cell count',
    cellCount,
    1,
    GPU_SPLAT_MAXIMUM_VOXEL_CELLS,
    'GPU_SPLAT_MAXIMUM_VOXEL_CELLS'
  );
  return cellCount;
}

/** Returns the packed index x + nx * (y + ny * z) of a cell inside the grid. */
export function getSplatVoxelCellIndex(
  dimensions: GPUSplatVoxelGrid['dimensions'],
  x: number,
  y: number,
  z: number
): number {
  return x + dimensions[0] * (y + dimensions[1] * z);
}
