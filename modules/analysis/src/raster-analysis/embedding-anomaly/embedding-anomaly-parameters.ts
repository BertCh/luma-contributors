// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** One float32 word, read once per Mahalanobis factorization. */
export const GPU_RASTER_EMBEDDING_ANOMALY_PARAMETER_LENGTH = 1;

/** Per-frame settings for the Mahalanobis route. */
export type GPURasterEmbeddingAnomalySettings = {
  /** Nonnegative diagonal addition to the covariance, in covariance units. Defaults to zero. */
  ridgeLambda?: number;
};

/** Packs `[ridgeLambda]` for a caller-owned float32 GPUParameterBuffer. */
export function getGPURasterEmbeddingAnomalyParameterValues(
  settings: GPURasterEmbeddingAnomalySettings = {},
  values = new Float32Array(GPU_RASTER_EMBEDDING_ANOMALY_PARAMETER_LENGTH)
): Float32Array {
  const id = 'raster-embedding-anomaly';
  const ridgeLambda = settings.ridgeLambda ?? 0;
  validateRequirement(id, values.length >= 1, 'parameter values must hold at least 1 float32 word');
  validateFiniteNumber(id, 'ridgeLambda', ridgeLambda, 0);
  validateRequirement(id, ridgeLambda >= 0, 'ridgeLambda must be nonnegative before rounding');
  values[0] = ridgeLambda;
  return values;
}
