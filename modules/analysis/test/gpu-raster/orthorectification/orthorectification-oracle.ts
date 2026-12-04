// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {RPC00BModel} from '../../../src/raster-analysis/rpc-model/index';

export const DEGREE = 2 ** -10;
export const IMAGE_WIDTH = 9;
export const IMAGE_HEIGHT = 8;
export const IMAGE_ORIGIN = [40000, 41000] as const;
export const GEOID_UNDULATION = 12;
export const ELEVATION_GRID: GPURasterMetadata = {
  width: 8,
  height: 4,
  pixelInterpretation: 'area',
  affine: [DEGREE, 0, -120 - 4 * DEGREE, 0, -DEGREE, 40 + 2 * DEGREE]
};
export const DESTINATION_GRID: GPURasterMetadata = {
  width: 8,
  height: 3,
  pixelInterpretation: 'area',
  affine: [DEGREE, 0, -120 - 3.5 * DEGREE, 0, -DEGREE, 40 + 1.5 * DEGREE]
};
export const GEOID_GRID = {
  width: 3,
  height: 2,
  origin: [-120 - 3 * DEGREE, 40 - 2 * DEGREE],
  spacing: [3 * DEGREE, 4 * DEGREE]
} as const;

function coefficients(...linearTerms: number[]): number[] {
  return [...linearTerms, ...Array<number>(20 - linearTerms.length).fill(0)];
}

// An exact linear-fractional camera with optical depth depending on both longitude and height.
// GDAL's source is a crop, so its LINE_OFF and SAMP_OFF have the corresponding image origin removed.
export const CAMERA: RPC00BModel = {
  groundOffset: [-120, 40, 100],
  groundScale: [DEGREE, DEGREE, 32],
  imageOffset: [IMAGE_ORIGIN[0] + 3.5, IMAGE_ORIGIN[1] + 4],
  imageScale: [1, 1],
  lineNumerator: coefficients(0, 0.2, -1.2, 0.35),
  sampleNumerator: coefficients(0, 2, 0.125, 0.4),
  lineDenominator: coefficients(1, 1 / 32, 0, -1 / 16),
  sampleDenominator: coefficients(1, 1 / 32, 0, -1 / 16)
};

/** A camera whose in-image point is independent of ground and height. */
export function constantCamera(column: number, row: number): RPC00BModel {
  return {
    ...CAMERA,
    imageOffset: [IMAGE_ORIGIN[0] + row, IMAGE_ORIGIN[1] + column],
    lineNumerator: coefficients(0),
    sampleNumerator: coefficients(0),
    lineDenominator: coefficients(1),
    sampleDenominator: coefficients(1)
  };
}

export const IMAGE = Float32Array.from({length: IMAGE_WIDTH * IMAGE_HEIGHT}, (_, index) => {
  const column = index % IMAGE_WIDTH;
  const row = Math.floor(index / IMAGE_WIDTH);
  return column ** 2 + 10 * row ** 2 + 3 * column * row + 2 * column;
});
export const ELEVATION = Float32Array.from(
  {length: ELEVATION_GRID.width * ELEVATION_GRID.height},
  (_, index) =>
    100 +
    8 * ((index % ELEVATION_GRID.width) - 3.5) +
    4 * (1.5 - Math.floor(index / ELEVATION_GRID.width))
);
export const METHODS = ['nearest', 'bilinear', 'cubic'] as const;
type Method = (typeof METHODS)[number];

/** Binary64 Keys convolution via the distance polynomial, independent of the factored GPU weights. */
function cubicWeight(distance: number): number {
  const magnitude = Math.abs(distance);
  if (magnitude < 1) return (1.5 * magnitude - 2.5) * magnitude ** 2 + 1;
  if (magnitude < 2) return ((-0.5 * magnitude + 2.5) * magnitude - 4) * magnitude + 2;
  return 0;
}

export function sampleRasterReference(
  values: ArrayLike<number>,
  validity: ArrayLike<number> | undefined,
  width: number,
  height: number,
  column: number,
  row: number,
  method: Method
): number {
  if (!(column >= -0.5 && column < width - 0.5 && row >= -0.5 && row < height - 0.5)) return NaN;
  function read(sampleColumn: number, sampleRow: number): number {
    if (sampleColumn < 0 || sampleRow < 0 || sampleColumn >= width || sampleRow >= height)
      return NaN;
    const index = sampleRow * width + sampleColumn;
    return (!validity || validity[index] !== 0) && Number.isFinite(values[index])
      ? values[index]
      : NaN;
  }
  if (method === 'nearest') return read(Math.floor(column + 0.5), Math.floor(row + 0.5));
  const weight =
    method === 'cubic' ? cubicWeight : (distance: number) => Math.max(0, 1 - Math.abs(distance));
  const radius = method === 'cubic' ? 2 : 1;
  let sum = 0;
  let weightSum = 0;
  for (
    let sampleRow = Math.floor(row) - radius + 1;
    sampleRow <= Math.floor(row) + radius;
    sampleRow++
  ) {
    for (
      let sampleColumn = Math.floor(column) - radius + 1;
      sampleColumn <= Math.floor(column) + radius;
      sampleColumn++
    ) {
      const tapWeight = weight(sampleColumn - column) * weight(sampleRow - row);
      if (tapWeight === 0) continue;
      const value = read(sampleColumn, sampleRow);
      if (!Number.isFinite(value) || (method === 'cubic' && Math.abs(value) > 2 ** 122)) return NaN;
      sum += tapWeight * value;
      weightSum += tapWeight;
    }
  }
  return sum / weightSum;
}

export function sampleCameraReference(
  longitude: number,
  latitude: number,
  height: number,
  method: Method,
  imageValidity?: Uint32Array,
  image: Float32Array = IMAGE
): number {
  const elevation = (height - 100) / 32;
  const depth = 1 + longitude / 32 - elevation / 16;
  const column = 4 + (2 * longitude + latitude / 8 + 0.4 * elevation) / depth;
  const row = 3.5 + (0.2 * longitude - 1.2 * latitude + 0.35 * elevation) / depth;
  return sampleRasterReference(
    image,
    imageValidity,
    IMAGE_WIDTH,
    IMAGE_HEIGHT,
    column,
    row,
    method
  );
}

type FixtureOptions = {
  elevation?: Float32Array;
  elevationValidity?: Uint32Array;
  imageValidity?: Uint32Array;
  image?: Float32Array;
  undulation?: (longitude: number, latitude: number) => number;
};

export function computeFixtureReference(method: Method, options: FixtureOptions = {}): number[] {
  return Array.from({length: 24}, (_, index) => {
    const longitude = (index % 8) - 3;
    const latitude = 1 - Math.floor(index / 8);
    // The DEM's northwest center is (-3.5, 1.5); its row axis points south.
    const height = sampleRasterReference(
      options.elevation ?? ELEVATION,
      options.elevationValidity,
      8,
      4,
      longitude + 3.5,
      1.5 - latitude,
      'bilinear'
    );
    return sampleCameraReference(
      longitude,
      latitude,
      height + (options.undulation?.(longitude, latitude) ?? 0),
      method,
      options.imageValidity,
      options.image
    );
  });
}

/**
 * GDAL 3.12.4 GDALWarp application API (gdalwarp) on the synthetic image and DEM above.
 * Arguments: -rpc -to RPC_DEM=dem.tif -to RPC_DEM_APPLY_VDATUM_SHIFT=FALSE -t_srs EPSG:4326
 * -te -120.00341796875 39.99853515625 -119.99560546875 40.00146484375 -ts 8 3 -et 0
 * -r <near|bilinear|cubic> -dstnodata -9999 -wo XSCALE=1 -wo YSCALE=1
 * For the positive-shift run the GDAL DEM values were H + 12. The GPU starts with H and a geoid
 * of +12 m, so the fixture distinguishes a reversed or skipped correction without a PROJ grid file.
 * GDAL clips/falls back to bilinear near image edges; compare full stencils plus outside cells
 * for higher-order methods. The separate strict reference covers all edge and nodata decisions.
 */
export const GDAL_WARP = [
  {
    nearest: [
      -9999, 40, 60, 88, 192, 242, -9999, -9999, -9999, 90, 116, 232, 280, 336, -9999, -9999, -9999,
      160, 192, 334, 388, 450, -9999, -9999
    ],
    bilinear: [
      -9999, 30.95121956, 61.58586502, 111.92353058, 173.28018188, 236.97251892, -9999, -9999,
      -9999, 85.32257843, 129.85333252, 191, 262.69439697, 342.56362915, -9999, -9999, -9999,
      168.56799316, 222.74711609, 294.03955078, 375.05175781, 468.16110229, -9999, -9999
    ],
    cubic: [
      -9999, 30.95121956, 61.34656143, 109.55168152, 170.77944946, 236.97251892, -9999, -9999,
      -9999, 85.32257843, 128.09078979, 188.5, 260.93261719, 342.56362915, -9999, -9999, -9999,
      168.56799316, 220.19477844, 291.61300659, 374.13348389, 468.16110229, -9999, -9999
    ]
  },
  {
    nearest: [
      -9999, 40, 60, 88, 192, -9999, -9999, -9999, -9999, 90, 116, 232, 280, 336, -9999, -9999,
      -9999, 160, 288, 334, 388, 450, -9999, -9999
    ],
    bilinear: [
      -9999, 33.79999924, 68.72620392, 121.54801178, 185.83126831, -9999, -9999, -9999, -9999,
      92.1404953, 141.20289612, 205.38513184, 280.3059082, 358.8883667, -9999, -9999, -9999,
      182.27868652, 239.49740601, 313.81463623, 399.86688232, 494.73538208, -9999, -9999
    ],
    cubic: [
      -9999, 33.79999924, 67.5291214, 118.85879517, 183.71156311, -9999, -9999, -9999, -9999,
      92.1404953, 138.93887329, 202.9357605, 279.39108276, 358.8883667, -9999, -9999, -9999,
      182.27868652, 236.85171509, 312.23812866, 399.10375977, 494.73538208, -9999, -9999
    ]
  }
] as const;

export function sharesGDALStencil(method: Method, index: number, frozenValue: number): boolean {
  const column = index % 8;
  return method === 'nearest' || frozenValue === -9999 || (column >= 2 && column <= 4);
}
