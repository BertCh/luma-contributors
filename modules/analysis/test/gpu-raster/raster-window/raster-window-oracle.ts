// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {RasterMixedData} from '@loaders.gl/core/loader-utils';
import tiffOracle from './raster-window-gdal.json';

// GDAL windows use one-based band numbers. It reports corner affines for both TIFF registrations.
export const {
  area: AREA_WINDOW,
  point: POINT_WINDOW,
  overview: OVERVIEW_WINDOW,
  calibration: TIFF_CALIBRATION
} = tiffOracle;
export const TIFF_CRS = `EPSG:${tiffOracle.authorityCode}`;

export function createMixedWindow(): RasterMixedData {
  return {
    dtype: 'mixed',
    interleaved: false,
    width: 4,
    height: 2,
    bandCount: 3,
    data: [
      Uint32Array.of(4294967295, 16777217, 42, 9, 4, 0, 12, 20),
      Float64Array.of(0, 16777216, 16777217, 1e40, 7, 0.125, -Infinity, 13),
      Uint8Array.of(255, 8, 255, 255, 255, 1, 0, 255)
    ],
    bands: [
      {index: 5, dtype: 'uint32', noData: null},
      {index: 2, dtype: 'float64', noData: 16777216, scale: 2, offset: -1},
      {index: 8, dtype: 'uint8', noData: null, colorInterpretation: 'alpha'}
    ],
    noData: 0,
    transform: [2, 0.5, 100, 0.25, -3, 200],
    pixelRegistration: 'point',
    crs: 'EPSG:32631',
    overview: 2,
    nativeResolution: [4.5, 6],
    overzoom: true,
    validityMasks: [
      {
        width: 4,
        height: 2,
        offset: 2,
        pixelStride: 2,
        rowStride: 10,
        data: Uint8Array.of(0, 0, 1, 0, 3, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0)
      },
      {width: 3, height: 2, band: 0, data: Uint8Array.of(1, 1, 0, 1, 1, 1)}
    ]
  };
}

export const MIXED_WINDOW = {
  // Columns 1 through 3. The two float64 samples that round to 16777216 have different validity.
  values: [
    [16777216, 16777216, Infinity, 0.125, -Infinity, 13],
    [16777217, 42, 9, 0, 12, 20]
  ],
  validity: [
    [0, 1, 0, 1, 0, 0],
    [1, 0, 0, 1, 0, 0]
  ],
  affine: [2, 0.5, 102, 0.25, -3, 200.25],
  firstCenter: [102, 200.25]
};
