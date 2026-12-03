// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const SMALL_SAMPLE_INPUT = {
  predictors: Float32Array.of(-1, 1, -1, 1, -1, 1, -1, 1, 1),
  response: Float32Array.of(0, 6, -2, 4, 5, 11, 1, 7, 100),
  regimes: Uint32Array.of(0, 0, 0, 0, 1, 1, 1, 1, 0),
  mask: Uint32Array.of(1, 1, 1, 1, 1, 1, 1, 1, 0)
};

export const SMALL_SAMPLE_MODEL = {predictorCount: 1, regimeCount: 2, common: [false, true]};
export const SMALL_SAMPLE_COEFFICIENT_COUNT = 3;

export function getSmallSampleOracle(smallSample: boolean | undefined) {
  // The two intercepts are 2 and 6, with a common slope of 3. The eight retained residuals
  // are [1, 1, -1, -1, 2, 2, -2, -2]. The squared residuals are constant within each
  // regime and each regime's x sums to zero, so X'X and X' diag(residual²) X are diagonal.
  // Their diagonals are [4, 4, 8] and [4, 16, 20], respectively. HC1 uses n=8, k=3.
  const correction = smallSample ? 8 / (8 - 3) : 1;
  const covariance = [4 / 4 ** 2, 0, 0, 0, 16 / 4 ** 2, 0, 0, 0, 20 / 8 ** 2].map(
    value => value * correction
  );
  // The joint test has one contrast, the difference between the intercepts.
  return {covariance, wald: (6 - 2) ** 2 / (covariance[0] + covariance[4])};
}
