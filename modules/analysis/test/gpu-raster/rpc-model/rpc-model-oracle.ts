// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  RPC00BGround,
  RPC00BLineSample,
  RPC00BModel
} from '../../../src/raster-analysis/rpc-model/rpc-model-parameters';

export function makeRPCCoefficients(nonzero: Readonly<Record<number, number>>): number[] {
  return Array.from({length: 20}, (_, termIndex) => nonzero[termIndex] ?? 0);
}

export function makeUnitRPCModel(): RPC00BModel {
  return {
    groundOffset: [0, 0, 0],
    groundScale: [1, 1, 1],
    imageOffset: [0, 0],
    imageScale: [1, 1],
    lineNumerator: makeRPCCoefficients({2: 1}),
    lineDenominator: makeRPCCoefficients({0: 1}),
    sampleNumerator: makeRPCCoefficients({1: 1}),
    sampleDenominator: makeRPCCoefficients({0: 1})
  };
}

export const BASIS_POINT: RPC00BGround = [1 / 2, -3 / 4, 1 / 16];

// Hand-derived powers at BASIS_POINT in RPC00B order. Every value is distinct, including the
// terms at slots where RPC00A and RPC00B differ. No production term table is used here.
export const BASIS_VALUES = [
  1,
  1 / 2,
  -3 / 4,
  1 / 16,
  -3 / 8,
  1 / 32,
  -3 / 64,
  1 / 4,
  9 / 16,
  1 / 256,
  -3 / 128,
  1 / 8,
  9 / 32,
  1 / 512,
  -3 / 16,
  -27 / 64,
  -3 / 1024,
  1 / 64,
  9 / 256,
  1 / 4096
];

export const PINHOLE_MODEL: RPC00BModel = {
  groundOffset: [-120, 35, 512],
  groundScale: [1 / 8, 1 / 4, 128],
  imageOffset: [20000 + 1 / 2048, 20000 + 3 / 4096],
  imageScale: [40000, 40000],
  lineNumerator: makeRPCCoefficients({0: 1 / 2, 2: 1 / 8192, 3: -1 / 8}),
  lineDenominator: makeRPCCoefficients({0: 1, 3: -1 / 4}),
  sampleNumerator: makeRPCCoefficients({0: 1 / 2, 1: -1 / 4096, 3: -1 / 8}),
  sampleDenominator: makeRPCCoefficients({0: 1, 3: -1 / 4})
};

export const PINHOLE_IMAGE_ORIGIN: RPC00BLineSample = [40000, 40000];

export const LINEAR_PRECISION_MODEL: RPC00BModel = {
  ...makeUnitRPCModel(),
  imageScale: [32768, 64],
  imageOffset: [15424, 12336],
  lineNumerator: makeRPCCoefficients({0: 2 ** -26, 2: 1}),
  sampleNumerator: makeRPCCoefficients({0: 2 ** -27, 1: 1})
};

export const LINEAR_PRECISION_IMAGE_ORIGIN: RPC00BLineSample = [40000, 12352];
export const LINEAR_PRECISION_POINTS: readonly RPC00BGround[] = [
  [1 / 4, 3 / 4, 0],
  [1 / 4 + 2 ** -14, 3 / 4 + 2 ** -17, 0]
];

// GDAL 3.12.4 ground-to-image points captured using Rasterio 1.5.1 RPCTransformer.rowcol
// with op=float and no DEM. The method returns [line, sample] in GDAL's corner convention.
// The independent pinhole check uses depth = 1 - height/4 and displacements
// (40000 / 8192) * latitude / depth and -(40000 / 4096) * longitude / depth.
// The displacements from the first point are [-625/224, -625/112] and [625/576, 625/96].
export const PINHOLE_GDAL_POINTS: ReadonlyArray<{
  ground: RPC00BGround;
  normalized: RPC00BGround;
  corner: RPC00BLineSample;
}> = [
  {
    ground: [-120, 35, 512],
    normalized: [0, 0, 0],
    corner: [40000.50048828125, 40000.500732421875]
  },
  {
    ground: [-119.9375, 34.875, 576],
    normalized: [1 / 2, -1 / 2, 1 / 2],
    corner: [39997.710309709822, 39994.92037527902]
  },
  {
    ground: [-120.09375, 35.0625, 448],
    normalized: [-3 / 4, 1 / 4, -1 / 2],
    corner: [40001.585557725695, 40007.011149088539]
  }
];

export const DENOMINATOR_MODEL: RPC00BModel = {
  ...makeUnitRPCModel(),
  lineNumerator: makeRPCCoefficients({0: 2}),
  lineDenominator: makeRPCCoefficients({0: 1, 1: 1}),
  sampleNumerator: makeRPCCoefficients({0: -3}),
  sampleDenominator: makeRPCCoefficients({0: 1, 2: -1})
};

export const NEAR_DENOMINATOR_ROOT = -1 + 2 ** -22;

export const EXACT_POLE_MODEL: RPC00BModel = {
  ...makeUnitRPCModel(),
  lineNumerator: makeRPCCoefficients({0: 1}),
  lineDenominator: makeRPCCoefficients({0: 1, 1: -7, 2: 6})
};
export const EXACT_POLE_POINT: RPC00BGround = [1 / 4, 1 / 8, 0];

const POLE_COEFFICIENT_DISPLACEMENT = 2 ** -25;
export const ROUNDED_POLE_MODEL: RPC00BModel = {
  ...makeUnitRPCModel(),
  lineNumerator: makeRPCCoefficients({0: POLE_COEFFICIENT_DISPLACEMENT}),
  lineDenominator: makeRPCCoefficients({
    0: 1,
    1: -(1 + POLE_COEFFICIENT_DISPLACEMENT),
    2: POLE_COEFFICIENT_DISPLACEMENT
  }),
  sampleNumerator: makeRPCCoefficients({0: 1})
};
export const ROUNDED_POLE_POINT: RPC00BGround = [1, 1, 0];
export const ROUNDED_POLE_CONTROL_POINT: RPC00BGround = [3 / 4, 1, 0];

export const RELATIVE_TOLERANCE_MODEL: RPC00BModel = {
  ...makeUnitRPCModel(),
  lineNumerator: makeRPCCoefficients({0: 1}),
  lineDenominator: makeRPCCoefficients({0: 1, 1: -1})
};
export const RELATIVE_TOLERANCE_POINT: RPC00BGround = [1 - 3 * 2 ** -21, 0, 0];
