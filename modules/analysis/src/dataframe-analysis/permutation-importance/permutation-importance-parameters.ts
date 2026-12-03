// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity} from '../../analysis-core/kernels/gpu-contributor-utils';
import {PHILOX_PURPOSES} from '../../analysis-core/kernels/philox-random';

export const PERMUTATION_IMPORTANCE_ID = 'GPUPermutationImportance';
/** Bounds the packed per-row sort and score scratch. */
export const GPU_PERMUTATION_IMPORTANCE_MAXIMUM_ROW_COUNT = 1_048_576;
/** Bounds the built-in linear predictor's per-row dot product. */
export const GPU_PERMUTATION_IMPORTANCE_MAXIMUM_FEATURE_COUNT = 256;
/** Bounds the per-feature summary passes over the repeated scores. */
export const GPU_PERMUTATION_IMPORTANCE_MAXIMUM_REPEAT_COUNT = 64;
/** Bounds the number of permuted row evaluations, exclusive of model-specific prediction work. */
export const GPU_PERMUTATION_IMPORTANCE_MAXIMUM_WORK = 16_777_216;

// Both consumers order rows by Philox keys. Fitting uses counter word 2 = 0;
// importance reserves counter word 2 = featureIndex + 1, making the substreams disjoint.
export const PERMUTATION_IMPORTANCE_ORDER_PURPOSE = PHILOX_PURPOSES.fittingMinibatchOrder.id;

/** MSE, MAE, or classification error (one minus accuracy), all oriented as losses. */
export type GPUPermutationImportanceMetric = 'mse' | 'mae' | 'accuracy';

/** Packs the per-frame [seedLow, seedHigh] uint32 words without float truncation. */
export function getGPUPermutationImportanceParameterValues(
  seed: readonly [number, number]
): Uint32Array {
  validateCapacity(PERMUTATION_IMPORTANCE_ID, 'seed[0]', seed[0], 0, 0xffffffff);
  validateCapacity(PERMUTATION_IMPORTANCE_ID, 'seed[1]', seed[1], 0, 0xffffffff);
  return Uint32Array.of(seed[0], seed[1]);
}
