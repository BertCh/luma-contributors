// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';

export {makeGPURasterBand} from '../../analysis-core/contracts/raster-band';
export type {
  GPUElevationRaster,
  GPURasterBandOptions,
  GPURasterBufferBandWithDatum
} from '../../analysis-core/contracts/raster-band';

/** Options for {@link makeGPURasterMetadata}. */
export type GPURasterMetadataOptions = {
  /** Grid width in pixels. */
  width: number;
  /** Grid height in pixels. */
  height: number;
  /**
   * Cell size in world units, `[x, y]` or one value for square cells. Defaults to 1. Meters for
   * `cellSizeMode: 'uniform'`, EPSG:3857 meters for `'web-mercator'`, degrees for `'geographic'`.
   */
  cellSize?: number | readonly [number, number];
  /** World `[x, y]` of the top-left corner of pixel `(0, 0)`. Defaults to `[0, 0]`. */
  origin?: readonly [number, number];
  /**
   * Direction in which rows advance in world y. Defaults to `'south'`: row 0 is the top row and
   * world y decreases down the grid (a north-up raster).
   */
  rowDirection?: 'south' | 'north';
};

/**
 * Returns the metadata of an axis-aligned area grid: `affine = [cellX, 0, originX, 0, -cellY,
 * originY]` (`+cellY` when rows advance north).
 *
 * Every raster and terrain analysis contributor takes its shape from `grid`, and every parameter
 * packer that needs a cell size or a latitude band reads them from the same object.
 */
export function makeGPURasterMetadata(options: GPURasterMetadataOptions): GPURasterMetadata {
  const cellSize = options.cellSize ?? 1;
  const [cellX, cellY] = typeof cellSize === 'number' ? [cellSize, cellSize] : cellSize;
  const [originX, originY] = options.origin ?? [0, 0];
  const rowStep = (options.rowDirection ?? 'south') === 'south' ? -cellY : cellY;
  return {
    width: options.width,
    height: options.height,
    affine: [cellX, 0, originX, 0, rowStep, originY],
    pixelInterpretation: 'area'
  };
}
