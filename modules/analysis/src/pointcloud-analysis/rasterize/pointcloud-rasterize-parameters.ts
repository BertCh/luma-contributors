// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  getCoreBindingElementLimit,
  validateCapacity,
  validateFiniteNumber,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {FIXED_POINT_WORD_COUNT} from '../../analysis-core/kernels/fixed-point-accumulator';
import {GPU_POINT_CLOUD_MAXIMUM_IDW_POWER} from '../operations/pointcloud-limits';
import {
  RASTERIZE_MEAN_WORD_COUNT,
  RASTERIZE_WEIGHTED_VALUE_WORD_COUNT
} from './pointcloud-rasterize-sums';

export const POINT_CLOUD_RASTERIZE_ID = 'gpu-pointcloud-rasterize';
export const POINT_CLOUD_RASTERIZE_POPULATION_WORD_COUNT = 5;
export const POINT_CLOUD_RASTERIZE_SUM_WORD_COUNT =
  RASTERIZE_MEAN_WORD_COUNT + RASTERIZE_WEIGHTED_VALUE_WORD_COUNT + FIXED_POINT_WORD_COUNT;
export const POINT_CLOUD_RASTERIZE_DEVIATION_WORD_COUNT = 2 * FIXED_POINT_WORD_COUNT;

/** Radius, IDW power, no-data value, and high and low words of the affine origin XY. */
export const GPU_POINT_CLOUD_RASTERIZE_PARAMETER_LENGTH = 7;

/** Largest radius projected onto either raster axis. This bounds the scatter stencil. */
export const GPU_POINT_CLOUD_RASTERIZE_MAXIMUM_RADIUS_CELLS = 16;
/** Limits affine inversion error so one cell of stencil padding covers float32 boundary rounding. */
export const GPU_POINT_CLOUD_RASTERIZE_MAXIMUM_AXIS_CELLS = 2 ** 17;
/** Fits the largest per-cell scratch binding (29 uint32 words per cell) in 128 MiB. */
export const GPU_POINT_CLOUD_RASTERIZE_MAXIMUM_CELL_COUNT = getCoreBindingElementLimit(
  4 * (POINT_CLOUD_RASTERIZE_SUM_WORD_COUNT + 1)
);
/** Fits packed float32x3 positions in a 128 MiB binding. */
export const GPU_POINT_CLOUD_RASTERIZE_MAXIMUM_POINT_COUNT = getCoreBindingElementLimit(12);
/** Bounds the product of the infinity norms of the affine linear part and its inverse. */
export const GPU_POINT_CLOUD_RASTERIZE_MAXIMUM_AFFINE_CONDITION = 32;

export const POINT_CLOUD_RASTERIZE_DEFAULT_EMPTY_VALUE = -9999;
export const POINT_CLOUD_RASTERIZE_MINIMUM_NORMAL = 2 ** -126;
// A vector whose largest component is below this radius can be normed without overflowing.
export const POINT_CLOUD_RASTERIZE_MAXIMUM_WORLD_RADIUS = 2 ** 127;
export const POINT_CLOUD_RASTERIZE_MAXIMUM_ORIGIN_MAGNITUDE = 3.4028234663852886e38 / 2;

/** Shape and affine of a caller-owned raster, using the published raster conventions. */
export type GPUPointCloudRasterizeGrid = Pick<
  GPURasterMetadata,
  'width' | 'height' | 'affine' | 'pixelInterpretation'
>;

export type GPUPointCloudRasterizeSettings = {
  grid: GPUPointCloudRasterizeGrid;
  /** Radius mode (default) uses a circle about each centre. Bin mode uses the containing pixel. */
  mode?: 'radius' | 'bin';
  /** Strict radius in planar units. Defaults to the longer affine pixel diagonal in radius mode. */
  radius?: number;
  /** IDW exponent in radius mode. Defaults to 1. */
  power?: number;
  /** Finite float32 no-data value for the five float outputs. Defaults to -9999. */
  emptyCellValue?: number;
};

/**
 * Pack a GPUParameterBuffer for the receiving contributor's mode and grid. The supplied grid
 * may have a different origin when replaying an unchanged raster layout.
 */
export function getGPUPointCloudRasterizeParameterValues(
  settings: GPUPointCloudRasterizeSettings
): Float32Array {
  return packPointCloudRasterizeSettings(
    POINT_CLOUD_RASTERIZE_ID,
    settings,
    getPointCloudRasterizeGridValues(POINT_CLOUD_RASTERIZE_ID, settings.grid)
  );
}

/** Affine coefficients, inverse coefficients, projected radius, determinant sign and origin residuals. */
export function getPointCloudRasterizeGridValues(
  id: string,
  grid: GPUPointCloudRasterizeGrid
): Float32Array {
  validateRequirement(id, grid != null, 'grid must be provided');
  validateCapacity(id, 'grid.width', grid.width, 1, GPU_POINT_CLOUD_RASTERIZE_MAXIMUM_AXIS_CELLS);
  validateCapacity(id, 'grid.height', grid.height, 1, GPU_POINT_CLOUD_RASTERIZE_MAXIMUM_AXIS_CELLS);
  validateMaximumCount(
    id,
    'grid cell count',
    grid.width * grid.height,
    GPU_POINT_CLOUD_RASTERIZE_MAXIMUM_CELL_COUNT
  );
  validateRequirement(
    id,
    grid.pixelInterpretation === 'area' || grid.pixelInterpretation === 'point',
    "grid.pixelInterpretation must be 'area' or 'point'"
  );
  validateRequirement(
    id,
    Array.isArray(grid.affine) && grid.affine.length === 6,
    'grid.affine must contain six coefficients'
  );
  const affine = Array.from(grid.affine);
  affine.forEach((coefficient, index) =>
    validateFiniteNumber(id, `grid.affine[${index}]`, coefficient)
  );
  const coefficients = affine.map(Math.fround);
  const [columnX, rowX, originX, columnY, rowY, originY] = coefficients;
  const determinant = columnX * rowY - rowX * columnY;
  validateRequirement(id, determinant !== 0, 'grid.affine must be invertible in float32');
  const inverse = [rowY, -rowX, -columnY, columnX].map(value => Math.fround(value / determinant));
  const [columnFromX, columnFromY, rowFromX, rowFromY] = inverse;
  const linearNorm = Math.max(
    Math.abs(columnX) + Math.abs(rowX),
    Math.abs(columnY) + Math.abs(rowY)
  );
  const inverseNorm = Math.max(
    Math.abs(columnFromX) + Math.abs(columnFromY),
    Math.abs(rowFromX) + Math.abs(rowFromY)
  );
  validateMaximumCount(
    id,
    'grid.affine condition number',
    linearNorm * inverseNorm,
    GPU_POINT_CLOUD_RASTERIZE_MAXIMUM_AFFINE_CONDITION
  );
  const columnReach = Math.fround(Math.hypot(columnFromX, columnFromY));
  const rowReach = Math.fround(Math.hypot(rowFromX, rowFromY));
  // Keep both the forward affine and its inverse in normal, finite float32 arithmetic.
  validateRequirement(
    id,
    Math.min(columnReach, rowReach) >= POINT_CLOUD_RASTERIZE_MINIMUM_NORMAL &&
      Number.isFinite(Math.max(columnReach, rowReach)) &&
      Number.isFinite(Math.fround(linearNorm * (Math.max(grid.width, grid.height) + 1))) &&
      Math.max(Math.abs(affine[2]), Math.abs(affine[5])) <=
        POINT_CLOUD_RASTERIZE_MAXIMUM_ORIGIN_MAGNITUDE,
    'grid.affine must have normal finite inverse axis norms, finite grid offsets, and an origin within half the float32 range'
  );
  return Float32Array.of(
    ...coefficients,
    ...inverse,
    columnReach,
    rowReach,
    Math.sign(determinant),
    affine[2] - originX,
    affine[5] - originY
  );
}

/** Pack runtime scalars against already-validated affine coefficients. */
export function packPointCloudRasterizeSettings(
  id: string,
  settings: GPUPointCloudRasterizeSettings,
  gridValues: Float32Array
): Float32Array {
  const mode = settings.mode ?? 'radius';
  validateRequirement(id, mode === 'radius' || mode === 'bin', "mode must be 'radius' or 'bin'");
  const emptyCellValue = settings.emptyCellValue ?? POINT_CLOUD_RASTERIZE_DEFAULT_EMPTY_VALUE;
  validateFiniteNumber(id, 'emptyCellValue', emptyCellValue);
  const originX = gridValues[2];
  const originY = gridValues[5];
  const originErrorX = gridValues[13];
  const originErrorY = gridValues[14];
  if (mode === 'bin') {
    return Float32Array.of(0, 1, emptyCellValue, originX, originY, originErrorX, originErrorY);
  }

  const [columnX, rowX, , columnY, rowY] = gridValues;
  const radius =
    settings.radius ??
    Math.max(
      Math.hypot(columnX + rowX, columnY + rowY),
      Math.hypot(columnX - rowX, columnY - rowY)
    );
  validateFiniteNumber(
    id,
    'radius',
    radius,
    POINT_CLOUD_RASTERIZE_MINIMUM_NORMAL,
    POINT_CLOUD_RASTERIZE_MAXIMUM_WORLD_RADIUS
  );
  validateMaximumCount(
    id,
    'radius projected onto either grid axis in cells',
    Math.fround(Math.fround(radius) * Math.max(gridValues[10], gridValues[11])),
    GPU_POINT_CLOUD_RASTERIZE_MAXIMUM_RADIUS_CELLS
  );
  const power = settings.power ?? 1;
  validateFiniteNumber(
    id,
    'power',
    power,
    POINT_CLOUD_RASTERIZE_MINIMUM_NORMAL,
    GPU_POINT_CLOUD_MAXIMUM_IDW_POWER
  );
  return Float32Array.of(
    radius,
    power,
    emptyCellValue,
    originX,
    originY,
    originErrorX,
    originErrorY
  );
}
