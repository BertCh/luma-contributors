// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Reference values for scipy.stats.norm.sf(z), kept as data so the test needs no SciPy install.
export const SCIPY_NORMAL_SURVIVAL = [
  [-2, 0.9772498680518208],
  [-1, 0.8413447460685429],
  [0, 0.5],
  [1, 0.15865525393145707],
  [2, 0.022750131948179195],
  [3, 0.0013498980316300933],
  [5, 2.866515718791933e-7],
  [8, 6.22096057427174e-16],
  [10, 7.61985302416047e-24]
] as const;

const FLOAT32_MAXIMUM = Math.fround((2 - 2 ** -23) * 2 ** 127);
const FLOAT32_TOP_SPACING = 2 ** 104;
export const FLOAT32_MINIMUM_NORMAL = 2 ** -126;
const ONE_ULP_ABOVE_ONE = 2 ** -23;

/** Independent binary64 quadrature of the Gaussian density over its small tail. */
export function normalSurvivalReference(standardized: number): number {
  const lower = Math.abs(standardized);
  if (lower >= 16) return standardized < 0 ? 1 : 0;
  if (lower === 0) return 0.5;
  const intervalCount = 4096;
  const step = (16 - lower) / intervalCount;
  const density = (position: number) =>
    Math.exp((-position * position) / 2) / Math.sqrt(2 * Math.PI);
  let sum = density(lower) + density(16);
  for (let index = 1; index < intervalCount; index++) {
    sum += (index % 2 === 0 ? 2 : 4) * density(lower + index * step);
  }
  const smallTail = (sum * step) / 3;
  return standardized < 0 ? 1 - smallTail : smallTail;
}

export function exceedanceReference(
  mean: number,
  variance: number,
  threshold: number,
  valid = true
): number {
  if (
    !valid ||
    !Number.isFinite(mean) ||
    !Number.isFinite(variance) ||
    !Number.isFinite(threshold) ||
    (variance !== 0 && variance < FLOAT32_MINIMUM_NORMAL)
  ) {
    return NaN;
  }
  return variance === 0
    ? Number(mean > threshold)
    : normalSurvivalReference((threshold - mean) / Math.sqrt(variance));
}

export type ChangeCell = {
  beforeMean: number;
  beforeVariance: number;
  afterMean: number;
  afterVariance: number;
  covariance: number;
  covarianceValid?: boolean;
};

export function changeReference(cell: ChangeCell, useCovariance: boolean) {
  const {beforeMean, beforeVariance, afterMean, afterVariance} = cell;
  const covariance = useCovariance ? cell.covariance : 0;
  const inputs = [beforeMean, beforeVariance, afterMean, afterVariance, covariance];
  const invalid = {difference: NaN, variance: NaN, pValue: NaN, validity: 0};
  if (
    !inputs.every(Number.isFinite) ||
    (beforeVariance !== 0 && beforeVariance < FLOAT32_MINIMUM_NORMAL) ||
    (afterVariance !== 0 && afterVariance < FLOAT32_MINIMUM_NORMAL) ||
    (useCovariance && cell.covarianceValid === false) ||
    covariance * covariance > beforeVariance * afterVariance
  ) {
    return invalid;
  }
  // Binary32 inputs, but all arithmetic below uses JS binary64.
  const difference = afterMean - beforeMean;
  const variance = beforeVariance + afterVariance - 2 * covariance;
  const roundedVariance = Math.fround(variance);
  if (
    !Number.isFinite(Math.fround(difference)) ||
    !Number.isFinite(roundedVariance) ||
    roundedVariance === FLOAT32_MAXIMUM ||
    (roundedVariance !== 0 && roundedVariance < FLOAT32_MINIMUM_NORMAL)
  ) {
    return invalid;
  }
  const pValue =
    variance === 0
      ? Number(difference === 0)
      : 2 * normalSurvivalReference(Math.abs(difference) / Math.sqrt(variance));
  return {difference, variance, pValue, validity: 1};
}

export const COVARIANCE_FEASIBILITY_CELLS = [
  {
    beforeMean: 0,
    afterMean: 2 ** -11,
    beforeVariance: 1 - ONE_ULP_ABOVE_ONE,
    afterVariance: 1 + ONE_ULP_ABOVE_ONE,
    covariance: 1
  },
  {
    beforeMean: 0,
    afterMean: 2 ** -11,
    beforeVariance: 1 - ONE_ULP_ABOVE_ONE,
    afterVariance: 1 + ONE_ULP_ABOVE_ONE,
    covariance: 1 - 2 ** -24
  }
] as const satisfies readonly ChangeCell[];

export const CHANGE_RANGE_CELLS = [
  {
    beforeMean: 0,
    afterMean: 1,
    beforeVariance: FLOAT32_MAXIMUM,
    afterVariance: (3 * FLOAT32_TOP_SPACING) / 8,
    covariance: -FLOAT32_TOP_SPACING / 8
  },
  {
    beforeMean: 0,
    afterMean: 1,
    beforeVariance: FLOAT32_MAXIMUM - FLOAT32_TOP_SPACING,
    afterVariance: FLOAT32_TOP_SPACING / 8,
    covariance: -FLOAT32_TOP_SPACING / 8
  }
] as const satisfies readonly ChangeCell[];

export const CHANGE_TAIL_CELLS = [14, 14.2, 14.3].map(standardized => ({
  beforeMean: 0,
  afterMean: Math.fround(standardized),
  beforeVariance: 1,
  afterVariance: 0,
  covariance: 0
}));

export const CHANGE_CELLS: readonly ChangeCell[] = [
  {beforeMean: 1, afterMean: 3, beforeVariance: 1, afterVariance: 3, covariance: 0},
  {beforeMean: 1, afterMean: 4, beforeVariance: 1, afterVariance: 4, covariance: 1},
  {beforeMean: 4, afterMean: 1, beforeVariance: 1, afterVariance: 4, covariance: -2},
  {beforeMean: 1, afterMean: 3, beforeVariance: 1, afterVariance: 4, covariance: 2},
  {beforeMean: 2, afterMean: 2, beforeVariance: 4, afterVariance: 4, covariance: 4},
  {beforeMean: 2, afterMean: 3, beforeVariance: 4, afterVariance: 4, covariance: 4},
  {
    beforeMean: 0,
    afterMean: 2 ** -11,
    beforeVariance: 1,
    afterVariance: 1 + 2 ** -23,
    covariance: 1
  },
  {beforeMean: 1, afterMean: 4, beforeVariance: 1, afterVariance: 4, covariance: 2 + 2 ** -22},
  {beforeMean: 1, afterMean: 4, beforeVariance: 0, afterVariance: 4, covariance: 1},
  {beforeMean: 3, afterMean: 3, beforeVariance: 0, afterVariance: 0, covariance: 0},
  {beforeMean: 3, afterMean: 2, beforeVariance: 0, afterVariance: 0, covariance: -0},
  {beforeMean: 1, afterMean: NaN, beforeVariance: 1, afterVariance: 4, covariance: 0},
  {beforeMean: 1, afterMean: 4, beforeVariance: 1, afterVariance: -1, covariance: 0},
  {
    beforeMean: 1,
    afterMean: 4,
    beforeVariance: 1,
    afterVariance: 4,
    covariance: 0,
    covarianceValid: false
  },
  {beforeMean: 1, afterMean: 4, beforeVariance: 1, afterVariance: 4, covariance: Infinity},
  {
    beforeMean: 3,
    afterMean: 4,
    beforeVariance: FLOAT32_MAXIMUM,
    afterVariance: FLOAT32_MAXIMUM,
    covariance: FLOAT32_MAXIMUM
  },
  {beforeMean: 3, afterMean: 4, beforeVariance: 2 ** -120, afterVariance: 2 ** 120, covariance: 1},
  {
    beforeMean: -FLOAT32_MAXIMUM,
    afterMean: FLOAT32_MAXIMUM,
    beforeVariance: 1,
    afterVariance: 1,
    covariance: 0
  },
  ...COVARIANCE_FEASIBILITY_CELLS,
  ...CHANGE_RANGE_CELLS,
  ...CHANGE_TAIL_CELLS
];
