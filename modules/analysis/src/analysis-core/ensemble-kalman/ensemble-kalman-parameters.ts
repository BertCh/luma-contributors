// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateFiniteNumber} from '../kernels/gpu-contributor-utils';

export const ENSEMBLE_KALMAN_ID = 'ensemble-kalman-filter';

/** Bounds the dense ensemble-space matrix and its eigenvector workspace. */
export const MAXIMUM_ENSEMBLE_KALMAN_MEMBER_COUNT = 64;
/** Bounds the reference-tier observation scan in each local analysis and the global solve. */
export const MAXIMUM_ENSEMBLE_KALMAN_OBSERVATION_COUNT = 128;
/** Bounds grid dispatch and the packed cell-by-member addressing range. */
export const MAXIMUM_ENSEMBLE_KALMAN_CELL_COUNT = 1_048_576;
/** Bounds complete cyclic Jacobi sweeps in each local analysis. */
export const MAXIMUM_ENSEMBLE_KALMAN_ITERATIONS = 32;

export const DEFAULT_ENSEMBLE_KALMAN_ITERATIONS = 16;
export const ENSEMBLE_KALMAN_EIGEN_TOLERANCE = 1e-6;
export const ENSEMBLE_KALMAN_PARAMETER_COUNT = 2;

/** Cells sharing one dispatch and a bounded reusable local-transform workspace. @internal */
export const ENSEMBLE_KALMAN_TILE_CELL_COUNT = 256;

/** @internal Named status destinations emitted together. */
export const ENSEMBLE_KALMAN_STATUS_FIELDS = [
  'approximation',
  'complete',
  'converged',
  'invalidCount',
  'iterationCount',
  'iterationLimitReached',
  'unresolvedCount'
] as const;

export type GPUEnsembleKalmanFilterParameters = {
  /** Prior covariance multiplier. Its square root scales anomalies about the mean. Defaults to 1. */
  inflation?: number;
  /** Inclusive LETKF cut-off in grid cells. Zero uses only collocated observations. Defaults to 0. */
  localizationRadius?: number;
};

/** Pack [inflation, localizationRadius] for a float32 parameter view or GPUParameterBuffer. */
export function getGPUEnsembleKalmanFilterParameterValues(
  parameters: GPUEnsembleKalmanFilterParameters = {}
): Float32Array {
  const {inflation = 1, localizationRadius = 0} = parameters;
  validateFiniteNumber(ENSEMBLE_KALMAN_ID, 'inflation', inflation, 1);
  validateFiniteNumber(ENSEMBLE_KALMAN_ID, 'localizationRadius', localizationRadius, 0);
  return Float32Array.of(inflation, localizationRadius);
}
