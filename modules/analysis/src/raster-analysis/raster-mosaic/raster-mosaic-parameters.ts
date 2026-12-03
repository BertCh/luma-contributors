// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Keeps overlap counts exactly representable in the float32 fit and leaves room for packed indices. */
export const MAXIMUM_RASTER_MOSAIC_CELL_COUNT = 2 ** 24;
/** Bounds per-pixel candidate selection and the median's private arrays. */
export const MAXIMUM_RASTER_MOSAIC_SOURCE_COUNT = 16;
/** Bounds per-source graph passes and per-pixel radiometric correction work. */
export const MAXIMUM_RASTER_MOSAIC_BAND_COUNT = 16;

export const GPU_RASTER_MOSAIC_NO_SOURCE = 0xffffffff;

/** Per-source, per-band outcomes of the radiometric fit. */
export const GPU_RASTER_MOSAIC_FIT_STATUS = {
  success: 0,
  insufficientOverlap: 1,
  singular: 2,
  numericalFailure: 3
} as const;

export const MOSAIC_PARAMETER_HEADER_LENGTH = 4;
export const GPU_RASTER_MOSAIC_PARAMETER_LENGTH =
  MOSAIC_PARAMETER_HEADER_LENGTH + 4 * MAXIMUM_RASTER_MOSAIC_SOURCE_COUNT;

export const MOSAIC_OPERATION = 'GPURasterMosaic';

/** Numeric settings that can change without recompiling the mosaic graph. */
export type GPURasterMosaicSettings = {
  /** Target-grid pixels. Zero disables feathering. Default 0. */
  featherWidth?: number;
  /** Target date in ticks relative to the acquisition dates' epoch. Default 0. */
  targetDate?: number;
  /** Valid common pixels required per nonreference fit, in [2, 16777216]. Default 2. */
  minimumOverlapCount?: number;
  /** Zero-based index of the scene that defines the radiometric scale. Default 0. */
  referenceSourceIndex?: number;
  /** Half-open [left, top, right, bottom] per source. Unspecified entries cover the whole grid. */
  pixelBounds?: readonly (readonly [number, number, number, number] | undefined)[];
};

/**
 * Packs [featherWidth, targetDate, minimumOverlapCount, referenceSourceIndex] followed by
 * the half-open bounds, four words per source. Upload with a float32 GPUParameterBuffer.
 */
export function getGPURasterMosaicParameterValues(
  grid: Pick<GPURasterMetadata, 'width' | 'height'>,
  sourceCount: number,
  settings: GPURasterMosaicSettings = {},
  destination = new Float32Array(GPU_RASTER_MOSAIC_PARAMETER_LENGTH)
): Float32Array {
  const id = 'raster-mosaic';
  const {width, height} = grid;
  const {
    featherWidth = 0,
    targetDate = 0,
    minimumOverlapCount = 2,
    referenceSourceIndex = 0,
    pixelBounds = []
  } = settings;
  const encodedWidth = Math.fround(featherWidth);
  validateCapacity(id, 'grid.width', width, 1, MAXIMUM_RASTER_MOSAIC_CELL_COUNT);
  validateCapacity(id, 'grid.height', height, 1, MAXIMUM_RASTER_MOSAIC_CELL_COUNT);
  validateCapacity(id, 'sources.length', sourceCount, 1, MAXIMUM_RASTER_MOSAIC_SOURCE_COUNT);
  validateRequirement(
    id,
    featherWidth >= 0 && Number.isFinite(encodedWidth) && (featherWidth === 0 || encodedWidth > 0),
    'featherWidth must be a nonnegative finite float32 width without rounding a positive width to zero'
  );
  validateRequirement(
    id,
    Number.isFinite(Math.fround(targetDate)),
    'targetDate must be finite when encoded as float32'
  );
  validateCapacity(
    id,
    'minimumOverlapCount',
    minimumOverlapCount,
    2,
    MAXIMUM_RASTER_MOSAIC_CELL_COUNT
  );
  validateCapacity(id, 'referenceSourceIndex', referenceSourceIndex, 0, sourceCount - 1);
  validateCapacity(id, 'pixelBounds.length', pixelBounds.length, 0, sourceCount);
  validateRequirement(
    id,
    destination.length >= GPU_RASTER_MOSAIC_PARAMETER_LENGTH,
    `destination must hold at least ${GPU_RASTER_MOSAIC_PARAMETER_LENGTH} float32 values`
  );

  const bounds = Array.from({length: sourceCount}, (_, sourceIndex) => {
    const rectangle = pixelBounds[sourceIndex] ?? [0, 0, width, height];
    const [left, top, right, bottom] = rectangle;
    validateRequirement(
      id,
      rectangle.length === 4 &&
        [left, top, right, bottom].every(Number.isInteger) &&
        left >= 0 &&
        right > left &&
        right <= width &&
        top >= 0 &&
        bottom > top &&
        bottom <= height,
      `pixelBounds.${sourceIndex} must be a nonempty integer rectangle within [0, 0, ${width}, ${height}]`
    );
    return [left, top, right, bottom];
  });
  // Validate the complete update before changing a caller-supplied destination.
  destination.fill(0, 0, GPU_RASTER_MOSAIC_PARAMETER_LENGTH);
  destination.set([encodedWidth, targetDate, minimumOverlapCount, referenceSourceIndex]);
  for (const [sourceIndex, rectangle] of bounds.entries()) {
    destination.set(rectangle, MOSAIC_PARAMETER_HEADER_LENGTH + 4 * sourceIndex);
  }
  return destination;
}
