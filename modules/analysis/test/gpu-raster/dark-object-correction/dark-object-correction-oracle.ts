// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Synthetic 5 × 2 cells in packed raster order. Values are independent of scene data. */
export const HAZE_GRID = {
  width: 5,
  height: 2,
  affine: [20, 0, 500000, 0, -20, 4100000] as const,
  pixelInterpretation: 'area' as const
};
export const DARK_PIXELS = [0, 2, 0, 1, 1, 0, 0, 1, 0, 0];
export const OTHER_DARK_PIXELS = [0, 0, 0, 9, 1, 0, 0, 1, 0, 0];
export const UNUSABLE_DARK_PIXELS = [0, 0, 0, 0, 1, 0, 0, 1, 0, 0];
export const NBR_EPSILON = 1e-6;
export const FLOAT32_MAXIMUM = (2 - 2 ** -23) * 2 ** 127;

// The dark cell at index 1 has known clear reflectance zero. Index 3 is a brighter candidate.
// The masked cell at index 4 would underestimate haze if admitted. Index 7 is native DN nodata.
export const NEAR_INFRARED = injectHaze(
  [0.28, 0, 0.45, 0.025, -0.12, -0.03, 1.12, 0.18, 0.14, 0.21],
  0.08
);
export const SHORTWAVE_INFRARED = injectHaze(
  [0.12, 0, 0.23, 0.009, -0.08, -0.01, 0.71, 0.13, 0.08, 0.15],
  0.04
);

function injectHaze(clear: readonly number[], haze: number) {
  const quantification = 10000;
  const radiometricOffset = -1000;
  const sourceValidity = [1, 7, 1, 1, 0, 1, 1, 1, 1, 1];
  const hazy = clear.map(value => value + haze);
  const digitalNumbers = hazy.map((value, index) =>
    index === 7 ? 0 : Math.round(value * quantification) - radiometricOffset
  );
  const calibrated = digitalNumbers.map((value, index) =>
    value === 0 || !sourceValidity[index] ? NaN : (value + radiometricOffset) / quantification
  );
  return {
    clear,
    haze,
    quantification,
    radiometricOffset,
    sourceValidity,
    digitalNumbers,
    calibrated
  };
}

/** Evaluates the sorted dark tail and the residuals in binary64. Null marks missing values. */
export function computeDarkObjectOracle(
  calibrated: readonly number[],
  mask: readonly number[],
  validity?: readonly number[]
) {
  const eligible = calibrated.map((value, index) =>
    Number.isFinite(value) && (validity === undefined || validity[index] !== 0) ? value : null
  );
  const dark = eligible.flatMap((value, index) => (value === null || !mask[index] ? [] : [value]));
  dark.sort((first, second) => first - second);
  const pathReflectance = dark.length === 0 ? null : dark[0] > 0 ? dark[0] : 0;
  const values = eligible.map(value => {
    if (value === null || pathReflectance === null) return null;
    const residual = value - pathReflectance;
    // If either operand is already at the limit, a tiny additional negative contribution
    // can disappear even in binary64. The exact residual still lies outside float32 range.
    const exceedsFiniteLimit =
      value < 0 &&
      pathReflectance > 0 &&
      (value === -FLOAT32_MAXIMUM || pathReflectance === FLOAT32_MAXIMUM);
    return Math.abs(residual) <= FLOAT32_MAXIMUM && !exceedsFiniteLimit ? residual : null;
  });
  return {pathReflectance, values, validity: values.map(value => Number(value !== null))};
}

export function computeBurnRatioOracle(
  nearInfrared: readonly (number | null)[],
  shortwaveInfrared: readonly (number | null)[]
) {
  return nearInfrared.map((near, index) => {
    const short = shortwaveInfrared[index];
    if (near === null || short === null || Math.abs(near + short) <= NBR_EPSILON) return null;
    return (near - short) / (near + short);
  });
}
