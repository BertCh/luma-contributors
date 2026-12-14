// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getBand, type RasterGrid} from '../raster-grid';
import type {ToolRun} from '../types';

export const RASTER_BATCH_SIZE = 2048;

export function getNoDataValue(input: ToolRun) {
  const value = input.values['noDataValue'];
  if (value === undefined || value === '') return undefined;
  const sentinel = typeof value === 'number' ? Math.fround(value) : NaN;
  if (!Number.isFinite(sentinel)) throw new Error('Enter a finite float32 no-data value.');
  return sentinel;
}

export function packRasterBand(
  input: ToolRun,
  grid: RasterGrid,
  key: string,
  noDataValue?: number
) {
  return Float32Array.from(getBand(input.layer, grid, input.values[key]), value => {
    const sample = Math.fround(value);
    if (Number.isFinite(value) && !Number.isFinite(sample))
      throw new Error('Reduce the band values to fit float32 precision.');
    return sample === noDataValue ? NaN : sample;
  });
}
