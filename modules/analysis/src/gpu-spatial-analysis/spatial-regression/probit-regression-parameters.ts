// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getGPUProbitConvergenceThreshold} from './probit-convergence';

/** One float32 element for the effective per-coefficient convergence threshold. */
export const GPU_PROBIT_REGRESSION_PARAMETER_LENGTH = 1;

/** Per-frame settings for a resident GPUProbitRegression fit. */
export type GPUProbitRegressionSettings = {
  /** Relative step tolerance in (0, 1e-2]. Defaults to 1e-5. */
  tolerance?: number;
};

/**
 * Packs a caller-owned float32 GPUParameterBuffer for GPUProbitRegression. The request is
 * validated before rounding. The encoded threshold is capped at 1e-5 and floored at 2^-126.
 */
export function getGPUProbitRegressionParameterValues(
  settings: GPUProbitRegressionSettings = {}
): Float32Array {
  return Float32Array.of(getGPUProbitConvergenceThreshold('probit-regression', settings.tolerance));
}
