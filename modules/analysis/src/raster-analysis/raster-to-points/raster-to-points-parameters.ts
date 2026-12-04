// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUSpatialContext} from '../../analysis-core/contracts/spatial-context';
import {
  validateCapacity,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {getContourDeterminants} from '../isolines/contour-placement';
import {validateParameterTarget, validateRasterGrid} from '../raster-band-utils';
import {resolveRasterToPointsFrame} from './raster-to-points-frame';

/** Float32 words in the placement parameter view. */
export const GPU_RASTER_TO_POINTS_PARAMETER_LENGTH = 6;

/** @internal Default graph prefix and parameter-packer diagnostic prefix. */
export const RASTER_TO_POINTS_ID = 'raster-to-points';

// Indices through 2^24 convert from u32 to f32 exactly. The half-pixel shift is packed on the CPU.
const MAXIMUM_RASTER_AXIS_LENGTH = 2 ** 24 + 1;
/** Leaves room for the aligned binding's word offset in source and destination indexing. @internal */
export const MAXIMUM_RASTER_TO_POINTS_ROWS = 2 ** 30;
// Leave headroom for rounding in the two products and two additions at every cell.
const MAXIMUM_AFFINE_TERM_SUM = 2 ** 127;

/** @internal Packs the first cell center relative to the retained origin and the two basis vectors. */
export function packRasterToPointsParameters(
  id: string,
  grid: GPURasterMetadata,
  localOrigin: readonly [number, number],
  target?: Float32Array
): number {
  const cellCount = validateRasterGrid(id, grid);
  const {width, height, pixelInterpretation} = grid;
  validateMaximumCount(id, 'grid.width', width, MAXIMUM_RASTER_AXIS_LENGTH);
  validateMaximumCount(id, 'grid.height', height, MAXIMUM_RASTER_AXIS_LENGTH);
  validateMaximumCount(id, 'grid cell count', cellCount, MAXIMUM_RASTER_TO_POINTS_ROWS);
  validateRequirement(
    id,
    pixelInterpretation === 'area' || pixelInterpretation === 'point',
    'grid.pixelInterpretation must be area or point'
  );
  getContourDeterminants(id, grid);
  if (grid.level !== undefined) {
    validateCapacity(id, 'grid.level', grid.level, 0, Number.MAX_SAFE_INTEGER);
  }
  const {levelZeroOrigin} = grid;
  if (levelZeroOrigin !== undefined) {
    validateRequirement(
      id,
      levelZeroOrigin.length === 2 && levelZeroOrigin.every(Number.isFinite),
      'grid.levelZeroOrigin must contain two finite coordinates'
    );
  }

  const [columnX, rowX, translationX, columnY, rowY, translationY] = grid.affine;
  const shift = pixelInterpretation === 'area' ? 0.5 : 0;
  const packed = [
    columnX,
    rowX,
    translationX - localOrigin[0] + shift * columnX + shift * rowX,
    columnY,
    rowY,
    translationY - localOrigin[1] + shift * columnY + shift * rowY
  ].map(Math.fround);
  for (const axis of [0, 3]) {
    const absoluteTermSum =
      Math.abs(packed[axis + 2]) +
      Math.abs(packed[axis]) * (width - 1) +
      Math.abs(packed[axis + 1]) * (height - 1);
    validateMaximumCount(
      id,
      'grid.affine float32 placement term sum',
      absoluteTermSum,
      MAXIMUM_AFFINE_TERM_SUM
    );
  }
  target?.set(packed);
  return cellCount;
}

/**
 * Packs `[columnX, rowX, firstCenterX, columnY, rowY, firstCenterY]` for `GPURasterToPoints`.
 * Subtracts the frame's relative storage origin in binary64 before packing float32 coordinates.
 * Use the same spatial context as the contributor and frame grid metadata for each submission.
 */
export function getGPURasterToPointsParameterValues(
  grid: GPURasterMetadata,
  spatialContext?: GPUSpatialContext,
  target: Float32Array = new Float32Array(GPU_RASTER_TO_POINTS_PARAMETER_LENGTH)
): Float32Array {
  validateParameterTarget(RASTER_TO_POINTS_ID, target, GPU_RASTER_TO_POINTS_PARAMETER_LENGTH);
  validateRequirement(
    RASTER_TO_POINTS_ID,
    Array.isArray(grid?.affine) && grid.affine.length === 6,
    'grid.affine must be six finite values'
  );
  const {localOrigin} = resolveRasterToPointsFrame(RASTER_TO_POINTS_ID, grid, spatialContext);
  packRasterToPointsParameters(RASTER_TO_POINTS_ID, grid, localOrigin, target);
  return target;
}
