// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {PansharpenOracleScene} from './pansharpen-oracle';

/** Each two-element source PAN footprint averages to the equal-weight MS intensity. */
export const DEGRADED_PAN_SCENE: PansharpenOracleScene = {
  width: 2,
  height: 2,
  panchromatic: {
    id: 'pan',
    values: [
      [2, 8],
      [6, 8],
      [6, 10],
      [8, 10]
    ].map(([left, right]) => (left + right) / 2)
  },
  multispectral: [
    {id: 'blue', values: [2, 4, 5, 6]},
    {id: 'green', values: [4, 6, 7, 8]},
    {id: 'red', values: [6, 8, 9, 10]},
    {id: 'nir', values: [8, 10, 11, 12]}
  ],
  reference: [
    {id: 'blue', values: [2, 4, 5, 6]},
    {id: 'green', values: [4, 6, 7, 8]},
    {id: 'red', values: [6, 8, 9, 10]},
    {id: 'nir', values: [8, 10, 11, 12]}
  ]
};

export const BROVEY_SCENE: PansharpenOracleScene = {
  width: 2,
  height: 1,
  panchromatic: {id: 'pan', values: [8, 9]},
  multispectral: [
    {id: 'red', values: [2, -2]},
    {id: 'nir', values: [6, 2]}
  ]
};

export const MASKED_HPF_SCENE: PansharpenOracleScene = {
  width: 4,
  height: 1,
  panchromatic: {id: 'pan', values: [0, 6, 99, 12], validity: [1, 2, 0, 1]},
  multispectral: [
    {id: 'red', values: [10, 10, 10, 10]},
    {id: 'nir', values: [20, 20, 20, 20]}
  ],
  boxFilterSize: 3
};

export const GRAM_SCHMIDT_SCENE: PansharpenOracleScene = {
  width: 5,
  height: 1,
  panchromatic: {id: 'pan', values: [14, 12, 10, 8, 9999]},
  multispectral: [
    {id: 'red', values: [0, 2, 4, 6, 1000]},
    {id: 'nir', values: [2, 2, 2, 2, 9000], validity: [1, 1, 1, 1, 0]}
  ]
};

/** Varying real and imaginary components yield a nonzero quaternion covariance with zero trace. */
export const QUATERNION_SCENE: PansharpenOracleScene = {
  width: 2,
  height: 1,
  boxFilterSize: 1,
  panchromatic: {id: 'pan', values: [9, 15]},
  multispectral: [
    {id: 'blue', values: [4, 2]},
    {id: 'green', values: [3, 3]},
    {id: 'red', values: [3, 3]},
    {id: 'nir', values: [3, 3]}
  ],
  reference: [
    {id: 'blue', values: [3, 3]},
    {id: 'green', values: [5, 1]},
    {id: 'red', values: [3, 3]},
    {id: 'nir', values: [3, 3]}
  ]
};

export const CONSTANT_PAN_SCENE: PansharpenOracleScene = {
  width: 3,
  height: 2,
  panchromatic: {id: 'pan', values: [10, 10, 10, 10, 10, 10]},
  multispectral: [
    {id: 'blue', values: [0, 0, 0, 0, 0, 0]},
    {id: 'green', values: [2, 2, 2, 2, 2, 2]},
    {id: 'red', values: [4, 4, 4, 4, 4, 4]},
    {id: 'nir', values: [6, 6, 6, 6, 6, 6]}
  ],
  reference: [
    {id: 'blue', values: [0, 0, 0, 0, 0, 0]},
    {id: 'green', values: [2, 2, 2, 2, 2, 2]},
    {id: 'red', values: [4, 4, 4, 4, 4, 4]},
    {id: 'nir', values: [6, 6, 6, 6, 6, 6]}
  ]
};

export const SPECTRAL_ANGLE_SCENE: PansharpenOracleScene = {
  width: 5,
  height: 1,
  boxFilterSize: 1,
  panchromatic: {id: 'pan', values: [5, 5, 5, 5, 5]},
  multispectral: [
    {id: 'red', values: [2, 2, 0, 4, 1]},
    {id: 'nir', values: [0, 0, 0, 4, 1]}
  ],
  reference: [
    {id: 'red', values: [0, -6, 3, 9, 1], validity: [1, 1, 1, 0, 1]},
    {id: 'nir', values: [6, 0, 3, 9, 1]}
  ]
};

export const NARROW_PAN_CONTRAST_SCENE: PansharpenOracleScene = {
  width: 2,
  height: 1,
  panchromatic: {id: 'pan', values: [1, 1 + 2 ** -23]},
  multispectral: [
    {id: 'red', values: [1, 3]},
    {id: 'nir', values: [1, 3]}
  ]
};

export const UNEQUAL_WEIGHT_CANCELLATION_SCENE: PansharpenOracleScene = {
  width: 2,
  height: 1,
  panchromatic: {id: 'pan', values: [1, 1]},
  multispectral: [
    {id: 'red', values: [6, 6]},
    {id: 'nir', values: [-1, -1 + 2 ** -24]}
  ]
};

export const LARGE_IHS_INTENSITY_SCENE: PansharpenOracleScene = {
  width: 1,
  height: 1,
  panchromatic: {id: 'pan', values: [2 ** 60]},
  multispectral: [
    {id: 'red', values: [2 ** 60]},
    {id: 'nir', values: [1]}
  ]
};

export const MAXIMUM_BOX_CONSTANT_SCENE: PansharpenOracleScene = {
  width: 17,
  height: 17,
  boxFilterSize: 17,
  panchromatic: {id: 'pan', values: new Array<number>(17 * 17).fill(65535)},
  multispectral: [
    {id: 'red', values: new Array<number>(17 * 17).fill(1)},
    {id: 'nir', values: new Array<number>(17 * 17).fill(2)}
  ]
};

export const SMALL_ERROR_SCENE: PansharpenOracleScene = {
  width: 1,
  height: 1,
  boxFilterSize: 1,
  panchromatic: {id: 'pan', values: [1]},
  multispectral: [
    {id: 'red', values: [2 ** -79]},
    {id: 'nir', values: [2 ** -79]}
  ],
  reference: [
    {id: 'red', values: [2 ** -80]},
    {id: 'nir', values: [2 ** -80]}
  ]
};

export const NATIVE_CALIBRATION_SCENE: PansharpenOracleScene = {
  width: 1,
  height: 1,
  panchromatic: {id: 'pan', values: [16777217], format: 'uint32', scale: 1, offset: -16777216},
  multispectral: [
    {id: 'red', values: [1]},
    {id: 'nir', values: [1]}
  ]
};

export const NARROW_QUALITY_CONTRAST_SCENE: PansharpenOracleScene = {
  width: 2,
  height: 1,
  boxFilterSize: 1,
  panchromatic: {id: 'pan', values: [1, 1]},
  multispectral: [
    {id: 'red', values: [6, 6 + 2 ** -21]},
    ...['blue', 'green', 'nir'].map(id => ({id, values: [0, 0]}))
  ],
  reference: [
    {id: 'red', values: [10, 10]},
    ...['blue', 'green', 'nir'].map(id => ({id, values: [0, 0]}))
  ]
};

export const NARROW_INTENSITY_CONTRAST_SCENE: PansharpenOracleScene = {
  width: 2,
  height: 1,
  panchromatic: {id: 'pan', values: [1, 0]},
  multispectral: [
    {id: 'red', values: [2 ** 24, 2 ** 24]},
    {id: 'nir', values: [0, 1]}
  ]
};

export const CANCELLING_REFERENCE_SCENE: PansharpenOracleScene = {
  width: 4,
  height: 1,
  boxFilterSize: 1,
  panchromatic: {id: 'pan', values: [1, 1, 1, 1]},
  multispectral: [
    {id: 'red', values: [2 ** 26, -(2 ** 26), 2, 2]},
    {id: 'nir', values: [1, 1, 1, 1]}
  ],
  reference: [
    {id: 'red', values: [2 ** 26, -(2 ** 26), 1, 1]},
    {id: 'nir', values: [1, 1, 1, 1]}
  ]
};

const CANCELLING_QUALITY_BAND_IDS = ['blue', 'green', 'red', 'nir'];

/** The small terms arrive before the final large term cancels the first. */
export const CANCELLING_WINDOW_QUALITY_SCENE: PansharpenOracleScene = {
  ...CANCELLING_REFERENCE_SCENE,
  multispectral: CANCELLING_QUALITY_BAND_IDS.map(id => ({
    id,
    values: [2 ** 26, 2, 2, -(2 ** 26)]
  })),
  reference: CANCELLING_QUALITY_BAND_IDS.map(id => ({
    id,
    values: [2 ** 26, 1, 1, -(2 ** 26)]
  }))
};

export const SMALL_IHS_PAN_SCENE: PansharpenOracleScene = {
  width: 1,
  height: 1,
  panchromatic: {id: 'pan', values: [1]},
  multispectral: [
    {id: 'red', values: [2 ** 26]},
    {id: 'nir', values: [0]}
  ]
};

export const BROVEY_RATIO_OVERFLOW_SCENE: PansharpenOracleScene = {
  width: 2,
  height: 1,
  panchromatic: {id: 'pan', values: [2 ** 80, 8]},
  multispectral: [
    {id: 'red', values: [2 ** -80, 2]},
    {id: 'nir', values: [2 ** -80, 2]}
  ]
};

export const CANCELLING_PAN_BOX_SCENE: PansharpenOracleScene = {
  width: 3,
  height: 1,
  boxFilterSize: 3,
  panchromatic: {id: 'pan', values: [2 ** 26, 1, -(2 ** 26)]},
  multispectral: [
    {id: 'red', values: [0, 0, 0]},
    {id: 'nir', values: [0, 0, 0]}
  ]
};

export const INTENSITY_VARIANCE_UNDERFLOW_SCENE: PansharpenOracleScene = {
  width: 2,
  height: 1,
  panchromatic: {id: 'pan', values: [1, 0]},
  multispectral: [
    {id: 'red', values: [0, 2 ** -80]},
    {id: 'nir', values: [0, 2 ** -80]}
  ]
};

export const IHS_OUTPUT_OVERFLOW_SCENE: PansharpenOracleScene = {
  width: 1,
  height: 1,
  panchromatic: {id: 'pan', values: [2 ** 127]},
  multispectral: [
    {id: 'red', values: [2 ** 127]},
    {id: 'nir', values: [0]}
  ],
  reference: [
    {id: 'red', values: [1]},
    {id: 'nir', values: [1]}
  ]
};

/** Two equal 32 × 32 blocks. Only the first reproduces the reference texture. */
export function makeQ4BlockScene(maskedEdge = false): PansharpenOracleScene {
  const width = maskedEdge ? 65 : 64;
  const height = 32;
  const cells = Array.from({length: width * height}, (_, cell) => cell % width);
  const bandIds = ['blue', 'green', 'red', 'nir'];
  const alternating = (column: number) => (column % 2 === 0 ? 9 : 11);
  return {
    width,
    height,
    boxFilterSize: 1,
    panchromatic: {id: 'pan', values: cells.map(() => 12)},
    multispectral: bandIds.map(id => ({
      id,
      values: cells.map(column => (column < 32 ? alternating(column) : 10))
    })),
    reference: bandIds.map((id, index) => ({
      id,
      values: cells.map(column => (column === 64 ? 20 : alternating(column))),
      // One missing reference band excludes the entire pair in the middle block.
      ...(maskedEdge && index === 0
        ? {validity: cells.map(column => Number(column < 32 || column >= 64))}
        : {})
    }))
  };
}
