// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber
} from '../../../analysis-core/kernels/gpu-contributor-utils';

export const GLOBAL_POISSON_GLM_ID = 'global-poisson-glm';
export const GLOBAL_POISSON_GLM_OPERATION = 'GPUGlobalPoissonGLM';

export const GPU_GLOBAL_POISSON_GLM_PARAMETER_COUNT = 1;
export const GLOBAL_POISSON_GLM_DEFAULT_MAXIMUM_ITERATIONS = 64;

/** Bounds the shader's serial information solve to nine columns, including the intercept. */
export const GPU_GLOBAL_POISSON_GLM_MAXIMUM_PREDICTOR_COUNT = 8;
/** Keeps row counts exact in binary32 and the largest input binding at 32 MiB. */
export const GPU_GLOBAL_POISSON_GLM_MAXIMUM_ROW_COUNT = 2 ** 20;
/** Bounds the number of graph nodes in the unrolled Fisher scoring loop. */
export const GPU_GLOBAL_POISSON_GLM_MAXIMUM_ITERATIONS = 128;
/** Bounds the CPU twin's dense information solve to 65 columns. */
export const CPU_GLOBAL_POISSON_GLM_MAXIMUM_PREDICTOR_COUNT = 64;

// Together the value and row limits keep scores and information sums in the f32 normal range
// at their upper end. The offset cap also keeps the initial GPU log mean within [-60, 60].
export const GLOBAL_POISSON_GLM_MAXIMUM_RESPONSE = 2 ** 24;
export const GLOBAL_POISSON_GLM_MAXIMUM_ABSOLUTE_PREDICTOR = 1024;
export const GLOBAL_POISSON_GLM_MAXIMUM_ABSOLUTE_OFFSET = 20;
export const GLOBAL_POISSON_GLM_MAXIMUM_ABSOLUTE_LOG_MEAN = 60;
export const GPU_GLOBAL_POISSON_GLM_MINIMUM_PIVOT_RATIO = 1e-6;
// Smallest normal binary32 value. Subnormal information diagonals are not portable.
export const GPU_GLOBAL_POISSON_GLM_MINIMUM_INFORMATION_DIAGONAL = 2 ** -126;
export const GLOBAL_POISSON_GLM_MINIMUM_TOLERANCE = 1e-7;
export const GLOBAL_POISSON_GLM_MAXIMUM_TOLERANCE = 1e-3;

export const GLOBAL_POISSON_GLM_STATUS = {
  OK: 0,
  NO_USABLE_ROWS: 1,
  ZERO_RESPONSE: 2,
  RANK_DEFICIENT: 3,
  NUMERICAL_FAILURE: 4,
  INVALID_PARAMETERS: 5,
  /** The CPU's float32 coefficients cannot reproduce the admitted log means within tolerance. */
  COEFFICIENT_PRECISION_LOSS: 6,
  /** An admitted nonzero GPU column has a zero or subnormal information diagonal. */
  INFORMATION_UNDERFLOW: 7
} as const;

export type GlobalPoissonGLMStatusCode =
  (typeof GLOBAL_POISSON_GLM_STATUS)[keyof typeof GLOBAL_POISSON_GLM_STATUS];

export type GlobalPoissonGLMOptions = {
  /** Number of supplied design columns, excluding the implicit intercept. */
  predictorCount: number;
  /** Maximum coefficient updates, including zero. Defaults to 64. */
  maximumIterations?: number;
};

/** Packs the per-frame maximum undamped log-mean change for convergence. Defaults to 1e-5. */
export function getGPUGlobalPoissonGLMParameterValues(tolerance = 1e-5): Float32Array {
  validateFiniteNumber(
    GLOBAL_POISSON_GLM_ID,
    'tolerance',
    tolerance,
    Math.fround(GLOBAL_POISSON_GLM_MINIMUM_TOLERANCE),
    Math.fround(GLOBAL_POISSON_GLM_MAXIMUM_TOLERANCE)
  );
  return Float32Array.of(tolerance);
}

/** @internal */
export function validateGlobalPoissonGLMOptions(
  id: string,
  {
    predictorCount,
    maximumIterations = GLOBAL_POISSON_GLM_DEFAULT_MAXIMUM_ITERATIONS
  }: GlobalPoissonGLMOptions,
  rowCount: number,
  gpu: boolean
): void {
  validateCapacity(
    id,
    'predictorCount',
    predictorCount,
    0,
    gpu
      ? GPU_GLOBAL_POISSON_GLM_MAXIMUM_PREDICTOR_COUNT
      : CPU_GLOBAL_POISSON_GLM_MAXIMUM_PREDICTOR_COUNT
  );
  validateCapacity(
    id,
    'maximumIterations',
    maximumIterations,
    0,
    gpu ? GPU_GLOBAL_POISSON_GLM_MAXIMUM_ITERATIONS : 0xffffffff
  );
  validateCapacity(
    id,
    'response.length',
    rowCount,
    1,
    gpu
      ? GPU_GLOBAL_POISSON_GLM_MAXIMUM_ROW_COUNT
      : Math.floor(0xffffffff / Math.max(1, predictorCount))
  );
}
