// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {makeAreaGrid, type OracleBand} from './stack-alignment-oracle';

/**
 * Generated with GDALWarp from libgdal 3.12.4, using source and destination MEM datasets.
 * All renders used -of MEM -et 0, one north-up band, and the same source/destination local CRS
 * (no CRS transformation). The per-render arguments below are gdalwarp arguments.
 */
export const GDAL_VERSION = '3.12.4';

const bilinearGrid = makeAreaGrid(4, 3, 0, 3, 1, 1);
const bilinearValues = [0, 4, 20, 32, 10, 18, 40, 52, 50, 60, 90, 100];
const bilinearBand: OracleBand = {grid: bilinearGrid, method: 'bilinear', values: bilinearValues};

// Both output centers have fractional source center indices (1/4, 3/4) within their tap square.
export const gdalBilinear = {
  destination: makeAreaGrid(2, 1, 0.25, 2.25, 1, 1),
  args: '-te 0.25 1.25 2.25 2.25 -ts 2 1 -r bilinear -ot Float64 -srcnodata -9999 -dstnodata -9999',
  unmasked: {band: bilinearBand, values: [9.25, 19.625]},
  masked: {
    // Encode the GDAL source value -9999 as explicit validity in the GPU input.
    band: {...bilinearBand, validity: [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]},
    values: [11.384615384615385, 19.625],
    // The containing source cell is valid, but the recipe also requires the noncentral tap.
    strictValues: [NaN, 19.625]
  }
};

export const gdalAverage = {
  source: makeAreaGrid(2, 2, 0, 4, 2, 2),
  sourceValues: [8, 12, 20, 24],
  destination: makeAreaGrid(4, 2, -0.5, 4, 1.5, 2),
  args: '-te -0.5 0 5.5 4 -ts 4 2 -r average -ot Float64 -dstnodata -9999',
  noData: -9999,
  values: [8, 9.333333333333334, 12, -9999, 20, 21.333333333333332, 24, -9999]
};

export const gdalMode = {
  destination: makeAreaGrid(2, 1, 0, 2, 2, 2),
  args: '-te 0 0 4 2 -ts 2 1 -r mode -ot UInt32 -srcnodata 0 -dstnodata 4294967295 -wo MODE_TIES=MIN',
  band: {
    grid: makeAreaGrid(4, 2, 0, 2, 1, 1),
    method: 'mode',
    values: [9, 3, 0, 5, 9, 3, 0, 5],
    noDataValue: 0
  } satisfies OracleBand,
  values: [3, 5]
};
