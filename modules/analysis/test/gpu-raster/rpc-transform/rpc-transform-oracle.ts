// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  RPC00BGround,
  RPC00BLineSample,
  RPC00BModel
} from '../../../src/raster-analysis/rpc-model/index';

export function makeCoefficients(entries: Readonly<Record<number, number>>): number[] {
  return Array.from({length: 20}, (_, termIndex) => entries[termIndex] ?? 0);
}

export const CAMERA_MODEL: RPC00BModel = {
  groundOffset: [-121, 34, 640],
  groundScale: [0.25, 0.5, 128],
  imageOffset: [40000.125, 35000.375],
  imageScale: [64, 96],
  lineNumerator: makeCoefficients({1: 2, 2: 1, 3: 1}),
  lineDenominator: makeCoefficients({0: 1, 1: 0.25}),
  sampleNumerator: makeCoefficients({1: -1, 2: 2, 3: -1}),
  sampleDenominator: makeCoefficients({0: 1, 1: 0.25})
};

export const IMAGE_ORIGIN: RPC00BLineSample = [40000, 35000];

// Original camera and coordinates. Captured with Rasterio 1.5.1 / GDAL 3.12.4 RPCTransformer
// without DEM or RPC_HEIGHT, with RPC_PIXEL_ERROR_THRESHOLD=1e-9 and RPC_MAX_ITERATIONS=100.
// rowcol(longitude, latitude, zs=height, op=float) gives GDAL's full-image corner coordinates.
// xy(cornerLine, cornerSample, zs=height, offset='ul') yields the inverse lon/lat without
// applying Rasterio's additional 0.5 pixel-center shift to those already shifted coordinates.
export const GDAL_PAIRS: ReadonlyArray<{
  ground: RPC00BGround;
  corner: RPC00BLineSample;
  inverse: readonly [longitude: number, latitude: number];
}> = [
  {
    ground: [-121, 34, 640],
    corner: [40000.625, 35000.875],
    inverse: [-120.99999999999926, 33.9999999999995]
  },
  {
    ground: [-120.875, 33.875, 704],
    corner: [40071.73611111111, 34872.875],
    inverse: [-120.87499999999869, 33.87499999999902]
  },
  {
    ground: [-121.1875, 34.25, 608],
    corner: [39902.16346153846, 35237.182692307695],
    inverse: [-121.18749999999999, 34.250000000001194]
  },
  {
    ground: [-120.875, 33.875, 640],
    corner: [40043.291666666664, 34915.541666666664],
    inverse: [-120.87499999999882, 33.87499999999912]
  }
];

export function gdalCornerToTileCenter(corner: RPC00BLineSample): RPC00BLineSample {
  return [corner[0] - 40000.5, corner[1] - 35000.5];
}

/** Direct rational camera formula, with offsets and scales substituted independently. */
export function geographicToPixelOracle(ground: RPC00BGround): RPC00BLineSample {
  const longitude = (ground[0] + 121) * 4;
  const latitude = (ground[1] - 34) * 2;
  const height = (ground[2] - 640) / 128;
  const denominator = 1 + longitude / 4;
  return [
    0.125 + (64 * (2 * longitude + latitude + height)) / denominator,
    0.375 + (96 * (-longitude + 2 * latitude - height)) / denominator
  ];
}

/**
 * Multiplying the two camera equations by the common denominator gives two linear equations
 * in normalized longitude and latitude. Twice the line equation minus the sample equation
 * eliminates latitude. This oracle needs no Jacobian, iterations or production term table.
 */
export function pixelToGeographicOracle(pixel: RPC00BLineSample, height: number): RPC00BGround {
  const line = (pixel[0] - 0.125) / 64;
  const sample = (pixel[1] - 0.375) / 96;
  const normalizedHeight = (height - 640) / 128;
  const longitude = (2 * line - sample - 3 * normalizedHeight) / (5 - line / 2 + sample / 4);
  const latitude = line - normalizedHeight - (2 - line / 4) * longitude;
  return [-121 + longitude / 4, 34 + latitude / 2, height];
}

export const AXIS_MODEL: RPC00BModel = {
  groundOffset: [0, 0, 0],
  groundScale: [1, 1, 1],
  imageOffset: [0, 0],
  imageScale: [1, 1],
  lineNumerator: makeCoefficients({2: 1}),
  lineDenominator: makeCoefficients({0: 1}),
  sampleNumerator: makeCoefficients({1: 1}),
  sampleDenominator: makeCoefficients({0: 1})
};

export const INVERSE_OUTPUT = {
  ground: 'inverse-ground',
  reprojectionResidual: 'inverse-residual',
  validity: 'inverse-validity',
  status: {
    iterationCount: 'inverse-iterations',
    converged: 'inverse-converged',
    iterationLimitReached: 'inverse-limit',
    singularJacobian: 'inverse-singular',
    stalled: 'inverse-stalled'
  }
} as const;
