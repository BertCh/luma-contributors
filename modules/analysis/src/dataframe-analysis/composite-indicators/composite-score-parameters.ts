// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateOption,
  validateRequirement
} from '../../analysis-core/kernels/analysis-validation-error';

/** Largest indicator (column) count supported by `GPUCompositeScore`. */
export const GPU_COMPOSITE_SCORE_MAXIMUM_INDICATOR_COUNT = 16;

/** Leave 26 exponent bits for multiplying a weight by a small scaled indicator. */
const MINIMUM_NONZERO_COMPOSITE_WEIGHT_MAGNITUDE = 2 ** -100;

/** Number of float32 elements in a `GPUCompositeScore` parameter view. */
export const GPU_COMPOSITE_SCORE_PARAMETER_LENGTH =
  4 + 2 * GPU_COMPOSITE_SCORE_MAXIMUM_INDICATOR_COUNT;

/** Float32 values per indicator in the `columnStatistics` output: `[minimum, maximum, mean, standardDeviation]`. */
export const GPU_COMPOSITE_SCORE_COLUMN_STATISTICS_STRIDE = 4;

/** Float32 slots of the `principalComponentSummary` output. */
export const GPU_COMPOSITE_SCORE_PRINCIPAL_COMPONENT_SUMMARY = {
  /** Largest eigenvalue of the correlation matrix (Rayleigh quotient of the final vector). */
  EIGENVALUE: 0,
  /** Eigenvalue divided by the trace (the number of non-constant indicators). */
  EXPLAINED_VARIANCE_RATIO: 1,
  /** Norm of `C v - lambda v` for the final unit vector `v`; small when converged. */
  RESIDUAL: 2
} as const;

/** Number of float32 elements in the `principalComponentSummary` output. */
export const GPU_COMPOSITE_SCORE_PRINCIPAL_COMPONENT_SUMMARY_LENGTH = 3;

/** Largest number of Jacobi sweeps of the eigen decomposition of the correlation matrix. */
export const GPU_COMPOSITE_SCORE_JACOBI_MAXIMUM_SWEEPS = 24;

/**
 * The Jacobi sweeps stop when the off-diagonal Frobenius norm is at most this fraction of the
 * diagonal norm: the float32 resolution of a correlation matrix.
 */
export const GPU_COMPOSITE_SCORE_JACOBI_TOLERANCE = 1e-7;

/**
 * Power steps applied to the Jacobi eigenvector. They start at the answer and only damp the
 * float32 rounding that the rotations leave in the other eigen-directions.
 */
export const GPU_COMPOSITE_SCORE_POLISH_STEPS = 4;

/**
 * The loadings count as summing to zero when the absolute value of their sum is at most this
 * fraction of the sum of their absolute values.
 */
export const GPU_COMPOSITE_SCORE_ZERO_SUM_TOLERANCE = 1e-5;

/**
 * Two loadings tie for the largest magnitude when they differ by at most this fraction of it.
 * The first of the tied loadings decides the sign of zero-sum loadings.
 */
export const GPU_COMPOSITE_SCORE_LOADING_TIE_TOLERANCE = 1e-4;

/** Scaler codes stored in parameter slot 0. */
export const GPU_COMPOSITE_SCORE_SCALER = {
  /** `(x - min) / (max - min)`, 0 for a constant column. */
  'min-max': 0,
  /** `(x - mean) / std` with the population standard deviation, 0 for a constant column. */
  'z-score': 1,
  /** Percentile rank `averageRank / (n - 1)` in `[0, 1]`, ties averaged. Needs `enableRank`. */
  rank: 2
} as const;

/** Aggregation codes stored in parameter slot 1. */
export const GPU_COMPOSITE_SCORE_AGGREGATION = {
  /** `sum(w * s) / sum(|w|)`. */
  'weighted-sum': 0,
  /** `exp(sum(w * ln(s + epsilon)) / sum(w))` over non-negative weights. */
  'weighted-geometric-mean': 1,
  /** Projection on the first principal component of the correlation matrix. Needs `enablePrincipalComponent`. */
  'principal-component': 2
} as const;

/** Scaler names accepted by {@link getGPUCompositeScoreParameterValues}. */
export type GPUCompositeScoreScaler = keyof typeof GPU_COMPOSITE_SCORE_SCALER;

/** Aggregation names accepted by {@link getGPUCompositeScoreParameterValues}. */
export type GPUCompositeScoreAggregation = keyof typeof GPU_COMPOSITE_SCORE_AGGREGATION;

/** CPU description of the per-frame parameters of `GPUCompositeScore`. */
export type GPUCompositeScoreSettings = {
  /** Per-indicator scaler. Defaults to `'min-max'`. */
  scaler?: GPUCompositeScoreScaler;
  /** How scaled indicators combine into the score. Defaults to `'weighted-sum'`. */
  aggregation?: GPUCompositeScoreAggregation;
  /**
   * One weight per indicator (at most 16). Missing trailing weights are 0. A negative weight
   * penalizes an indicator in `'weighted-sum'`; `'weighted-geometric-mean'` refuses negative
   * weights (a weighted geometric mean needs `w >= 0`): use `directions` to flip an indicator.
   * A nonzero weight must be finite with a float32 magnitude of at least 2^-100.
   */
  weights: ArrayLike<number>;
  /**
   * One direction per indicator: a negative value means "higher is worse" and flips the scaled
   * value (`1 - s` for min-max and rank, `-s` for z-scores). Defaults to all `+1`.
   */
  directions?: ArrayLike<number>;
  /** Positive shift added before the logarithm of the geometric mean. Defaults to `1e-6`. */
  epsilon?: number;
};

/**
 * Packs per-frame `GPUCompositeScore` parameters.
 *
 * Layout (float32): `[scaler, aggregation, epsilon, 0, weights[16], directions[16]]`, where each
 * direction is stored as `+1` or `-1`. Every value can change between encodings without rebuilding
 * the graph.
 *
 * @param settings Scaler, aggregation, weights and directions.
 * @param target Optional destination of at least {@link GPU_COMPOSITE_SCORE_PARAMETER_LENGTH} elements.
 * @throws If a mode is unrecognized, either array length is outside the integer range [0, 16],
 * a packed weight is non-finite or too small, a geometric-mean weight is negative,
 * epsilon is not finite and positive in float32, or `target` is too short.
 * Validation leaves `target` unchanged.
 */
export function getGPUCompositeScoreParameterValues(
  settings: GPUCompositeScoreSettings,
  target: Float32Array = new Float32Array(GPU_COMPOSITE_SCORE_PARAMETER_LENGTH)
): Float32Array {
  const id = 'composite-score';
  const maximum = GPU_COMPOSITE_SCORE_MAXIMUM_INDICATOR_COUNT;
  validateRequirement(
    id,
    target.length >= GPU_COMPOSITE_SCORE_PARAMETER_LENGTH,
    `target must hold at least ${GPU_COMPOSITE_SCORE_PARAMETER_LENGTH} float32 elements`
  );
  const {weights, directions} = settings;
  const weightCount = weights.length;
  const directionCount = directions ? directions.length : 0;
  for (const [name, length] of [
    ['weights.length', weightCount],
    ['directions.length', directionCount]
  ] as const) {
    validateRequirement(
      id,
      Number.isInteger(length) && length >= 0 && length <= maximum,
      `${name} must be a nonnegative integer at most ${maximum}`
    );
  }
  const epsilonValue = settings.epsilon ?? 1e-6;
  const epsilon = typeof epsilonValue === 'number' ? Math.fround(epsilonValue) : NaN;
  validateRequirement(
    id,
    Number.isFinite(epsilon) && epsilon > 0,
    'epsilon must be finite and positive in float32'
  );
  const scaler = settings.scaler ?? 'min-max';
  const aggregation = settings.aggregation ?? 'weighted-sum';
  validateOption(id, 'scaler', scaler, Object.keys(GPU_COMPOSITE_SCORE_SCALER));
  validateOption(id, 'aggregation', aggregation, Object.keys(GPU_COMPOSITE_SCORE_AGGREGATION));
  const packed = new Float32Array(GPU_COMPOSITE_SCORE_PARAMETER_LENGTH);
  packed[0] = GPU_COMPOSITE_SCORE_SCALER[scaler];
  packed[1] = GPU_COMPOSITE_SCORE_AGGREGATION[aggregation];
  packed[2] = epsilon;
  for (let column = 0; column < maximum; column++) {
    const weight = column < weightCount ? weights[column] : 0;
    const packedWeight = typeof weight === 'number' ? Math.fround(weight) : NaN;
    validateRequirement(
      id,
      Number.isFinite(packedWeight),
      `weights[${column}] must be finite in float32`
    );
    validateRequirement(
      id,
      aggregation !== 'weighted-geometric-mean' || weight >= 0,
      `weights[${column}] must be non-negative for weighted-geometric-mean`
    );
    validateRequirement(
      id,
      weight === 0 || packedWeight !== 0,
      `weights[${column}] must remain nonzero in float32 when supplied as nonzero`
    );
    validateRequirement(
      id,
      weight === 0 || Math.abs(packedWeight) >= MINIMUM_NONZERO_COMPOSITE_WEIGHT_MAGNITUDE,
      `weights[${column}] must be zero or have a float32 magnitude of at least 2^-100`
    );
    packed[4 + column] = packedWeight;
    const direction = directions && column < directionCount ? directions[column] : 1;
    packed[4 + maximum + column] = direction < 0 ? -1 : 1;
  }
  target.set(packed);
  return target;
}
