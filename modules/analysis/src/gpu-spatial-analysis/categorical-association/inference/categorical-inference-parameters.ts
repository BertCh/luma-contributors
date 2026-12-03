// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity} from '../../../analysis-core/kernels/gpu-contributor-utils';

export const LOCAL_CATEGORY_CONFIGURATION_ID = 'GPULocalCategoryConfiguration';
export const COLOCATION_QUOTIENT_INFERENCE_ID = 'GPUColocationQuotientInference';

/** Bounds the per-draw shuffle and the number of terms in an integer colocation sum. */
export const GPU_COLOCATION_INFERENCE_MAXIMUM_ROWS = 64;
/** Bounds the induced edge list to 496 unordered edges per invocation. */
export const GPU_LOCAL_CONFIGURATION_MAXIMUM_ROWS = 32;
/** Bounds the per-draw category matrix and the local join table. */
export const GPU_CATEGORICAL_INFERENCE_MAXIMUM_CATEGORIES = 8;
/** Bounds the serial reduction and each local configuration's Monte Carlo work. */
export const GPU_CATEGORICAL_INFERENCE_MAXIMUM_PERMUTATIONS = 255;
export const GPU_CATEGORICAL_INFERENCE_PARAMETER_LENGTH = 2;

/** Packs the per-frame CounterRandomStream key [seed, scenario]. */
export function getGPUCategoricalInferenceParameterValues(seed = 0, scenario = 0): Uint32Array {
  validateCapacity('categorical-inference', 'seed', seed, 0, 0xffffffff);
  validateCapacity('categorical-inference', 'scenario', scenario, 0, 0xffffffff);
  return Uint32Array.of(seed, scenario);
}
