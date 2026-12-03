// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Unit-spaced planar fixes with a fourfold jump in bridge residual. */
export const CHANGE_TRACK = {
  x: [0, 1, 0, 1, 0, 4, 0, 4, 0, 4],
  y: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  times: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
};

/**
 * Closed-form MLE and profile BIC for nine unit-spaced, error-free fixes. The prediction is
 * the midpoint of its adjacent fixes. The bridge variance is half the motion variance,
 * so at the profile optimum the motion variance is the mean squared residual. At the
 * optimum the quadratic log-density term sums to the residual count for either model.
 */
export function scoreNineFixWindow(x: readonly number[], first: number) {
  const squaredResiduals = [1, 3, 5, 7].map(offset => {
    const row = first + offset;
    return (x[row] - (x[row - 1] + x[row + 1]) / 2) ** 2;
  });
  const mean = (values: readonly number[]) =>
    values.reduce((total, value) => total + value, 0) / values.length;
  const pooled = mean(squaredResiduals);
  return [
    {changePoint: 0xffffffff, before: pooled, after: pooled, bic: 8 * Math.log(pooled)},
    ...[1, 2, 3].map(countBefore => {
      const before = mean(squaredResiduals.slice(0, countBefore));
      const countAfter = 4 - countBefore;
      const after = mean(squaredResiduals.slice(countBefore));
      return {
        changePoint: first + 2 * countBefore,
        before,
        after,
        bic: 2 * (countBefore * Math.log(before) + countAfter * Math.log(after)) + Math.log(9)
      };
    })
  ].reduce((best, candidate) => (candidate.bic < best.bic ? candidate : best));
}

/** Unit-duration midpoint quadrature for the two equal-weight regimes of the nine-fix track. */
export function getChangeTrackDensity(cellCenterX: number): number {
  const density = (mean: number, variance: number) =>
    Math.exp(-((cellCenterX - mean) ** 2) / (2 * variance)) / (2 * Math.PI * variance);
  return (density(0.5, 0.25) + density(2, 4)) / 2;
}

const POSITIVE_ORIGIN = 0x10000000fffffffen;
const NEGATIVE_ORIGIN = -0x1000000000000003n;
const TIME_VALUES = [
  POSITIVE_ORIGIN,
  POSITIVE_ORIGIN + 1n,
  POSITIVE_ORIGIN + 4n,
  NEGATIVE_ORIGIN,
  NEGATIVE_ORIGIN + 1n,
  NEGATIVE_ORIGIN + 4n,
  -(2n ** 32n),
  0n,
  2n ** 32n
];

export const WORD_TIME_LINES = {
  positions: Float32Array.of(0, 0, 2, 0, 8, 0, 0, 0, 6, 0, 8, 0, 0, 0, 4, 0, 8, 0),
  lineOffsets: Uint32Array.of(0, 3, 3, 6, 9),
  timestamps: Uint32Array.from(
    TIME_VALUES.flatMap(time => [Number(time & 0xffffffffn), Number((time >> 32n) & 0xffffffffn)])
  ),
  relativeTimes: Float32Array.of(0, 1, 4, 0, 1, 4, 0, 2 ** 32, 2 ** 33),
  // The synchronized chord positions are x = 2, 2 and 4. The third line's low words are all zero.
  importance: [Infinity, 0, Infinity, Infinity, 4, Infinity, Infinity, 0, Infinity]
};
