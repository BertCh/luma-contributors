// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {validateCapacity, validateRequirement} from '../../../analysis-core/index';
import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';

/** Signed center offsets and their half-pixel bounds must be exact in float32. */
export const MAXIMUM_RASTER_MASK_WARP_AXIS = 2 ** 23;
/** Each packed raster band occupies at most 64 MiB, before binding alignment. */
export const MAXIMUM_RASTER_MASK_WARP_PIXELS = 2 ** 24;

/** Per-pixel coverage codes. Covered pixels include valid background. */
export const RASTER_MASK_WARP_COVERAGE = Object.freeze({uncovered: 0, covered: 1, occluded: 2});

export type RasterMaskWarpFormat = 'uint32' | 'float32';
export type RasterMaskWarpSampling = 'nearest' | 'bilinear';

export const RASTER_MASK_WARP_ID = 'raster-mask-warp';
export const RASTER_MASK_WARP_STATUS_FIELDS = ['complete', 'unresolvedCount'] as const;

export function resolveRasterMaskWarpGrid(
  id: string,
  grid: Pick<GPURasterMetadata, 'width' | 'height'>
) {
  validateRequirement(
    id,
    grid !== null && typeof grid === 'object',
    'grid must declare width and height'
  );
  const {width, height} = captureConstructionFields(grid, ['width', 'height']);
  validateCapacity(id, 'grid.width', width, 1, MAXIMUM_RASTER_MASK_WARP_AXIS);
  validateCapacity(id, 'grid.height', height, 1, MAXIMUM_RASTER_MASK_WARP_AXIS);
  const pixelCount = width * height;
  validateCapacity(id, 'grid pixel count', pixelCount, 1, MAXIMUM_RASTER_MASK_WARP_PIXELS);
  return {width, height, pixelCount};
}

export function validateRasterMaskWarpSampling(
  id: string,
  format: RasterMaskWarpFormat,
  sampling: RasterMaskWarpSampling
): void {
  validateRequirement(
    id,
    format === 'uint32' || format === 'float32',
    'input.format must be uint32 instance IDs or float32 probabilities'
  );
  validateRequirement(
    id,
    sampling === 'nearest' || (format === 'float32' && sampling === 'bilinear'),
    "sampling must be 'nearest' for uint32 or 'nearest' or 'bilinear' for float32"
  );
}
