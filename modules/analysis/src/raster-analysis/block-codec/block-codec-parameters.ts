// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateCapacity,
  validateFiniteNumber,
  validateMaximumCount
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const RASTER_BLOCK_CODEC_ID = 'raster-block-codec';
export const GPU_RASTER_BLOCK_CODEC_PARAMETER_LENGTH = 1;
const NO_SENTINEL_BITS = 0x7fc00000;

/** The rows and columns whose cell order is preserved by the codec. */
export type GPURasterBlockCodecGrid = Pick<GPURasterMetadata, 'width' | 'height'>;

/** Runtime settings for an encode dispatch. */
export type GPURasterBlockCodecSettings = {
  /** A raw sentinel rounded to float32. Omit it or use NaN to filter only nonfinite values. */
  noDataValue?: number;
};
export const RASTER_BLOCK_CODEC_EDGE = 4;
export const RASTER_BLOCK_CODEC_WORDS_PER_BLOCK = 4;

/** Keeps packed word offsets, cell offsets and padded dispatch indices within uint32. */
export const GPU_RASTER_BLOCK_CODEC_MAXIMUM_CELL_COUNT = 0x3fffffff;

/** Storage sizes and block-grid dimensions for a codec raster. */
export type GPURasterBlockCodecLayout = {
  cellCount: number;
  blockColumns: number;
  blockRows: number;
  blockCount: number;
  compressedWordCount: number;
};

/** Computes the exact destination lengths before the caller allocates its buffers. */
export function getGPURasterBlockCodecLayout(
  grid: GPURasterBlockCodecGrid
): GPURasterBlockCodecLayout {
  return resolveRasterBlockCodecLayout(RASTER_BLOCK_CODEC_ID, grid.width, grid.height);
}

/** @internal */
export function resolveRasterBlockCodecLayout(
  id: string,
  width: number,
  height: number
): GPURasterBlockCodecLayout {
  validateCapacity(id, 'grid.width', width);
  validateCapacity(id, 'grid.height', height);
  const cellCount = width * height;
  validateMaximumCount(id, 'grid cell count', cellCount, GPU_RASTER_BLOCK_CODEC_MAXIMUM_CELL_COUNT);
  const blockColumns = Math.ceil(width / RASTER_BLOCK_CODEC_EDGE);
  const blockRows = Math.ceil(height / RASTER_BLOCK_CODEC_EDGE);
  const blockCount = blockColumns * blockRows;
  return {
    cellCount,
    blockColumns,
    blockRows,
    blockCount,
    compressedWordCount: blockCount * RASTER_BLOCK_CODEC_WORDS_PER_BLOCK
  };
}

/** Packs the raw nodata sentinel as one uint32 for use in a GPUParameterBuffer. */
export function getGPURasterBlockCodecParameterValues(
  settings: GPURasterBlockCodecSettings = {}
): Uint32Array {
  const {noDataValue} = settings;
  if (noDataValue === undefined || Number.isNaN(noDataValue)) {
    return Uint32Array.of(NO_SENTINEL_BITS);
  }
  validateFiniteNumber(RASTER_BLOCK_CODEC_ID, 'noDataValue', noDataValue);
  const value = Math.fround(noDataValue);
  // Treat the two signed zeros as the same input and sentinel.
  return new Uint32Array(Float32Array.of(value === 0 ? 0 : value).buffer);
}

/** @internal */
export function getRasterBlockCodecId(id: string | undefined, mode: 'encode' | 'decode'): string {
  return id ?? `${RASTER_BLOCK_CODEC_ID}-${mode}`;
}
