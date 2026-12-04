// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateFiniteNumber} from '../../analysis-core/kernels/gpu-contributor-utils';
import {SEGMENT_WORKGROUP_SIZE} from '../../analysis-core/kernels/sorted-segment-sums';

/** Up to one full tree of row tiles, keeping the reduction to at most two dispatches. */
export const GPU_EMBEDDING_MIXTURE_MAXIMUM_ROW_COUNT = SEGMENT_WORKGROUP_SIZE ** 2;
/** Bounds the per-row density calculation and matches the raster embedding covariance cap. */
export const GPU_EMBEDDING_MIXTURE_MAXIMUM_DIMENSIONS = 128;
/** Bounds the per-row private score arrays and component loops. */
export const GPU_EMBEDDING_MIXTURE_MAXIMUM_COMPONENT_COUNT = 16;
/** Every encoded EM update adds a bounded set of commands. */
export const GPU_EMBEDDING_MIXTURE_MAXIMUM_ITERATIONS = 64;
/** Bounds the number of row/component/dimension terms visited in one sweep. */
export const GPU_EMBEDDING_MIXTURE_MAXIMUM_SWEEP_TERMS = 2 ** 24;

/** These bounds leave float32 headroom for the squared and summed standardized residuals. */
export const EMBEDDING_MIXTURE_MAXIMUM_ABSOLUTE_VALUE = 2 ** 30;
export const EMBEDDING_MIXTURE_MINIMUM_VARIANCE = 2 ** -32;
export const EMBEDDING_MIXTURE_MAXIMUM_INITIAL_VARIANCE = 2 ** 63;
export const EMBEDDING_MIXTURE_MAXIMUM_REGULARIZATION = 2 ** 60;
/** Positive initial weights stay normal after normalization by up to 16. */
export const EMBEDDING_MIXTURE_MINIMUM_POSITIVE_WEIGHT = 2 ** -120;
/** Effective mass threshold (sum of posterior probabilities), at one float32 unit roundoff. */
export const EMBEDDING_MIXTURE_MINIMUM_MASS = 2 ** -24;
export const EMBEDDING_MIXTURE_PARAMETER_COUNT = 2;

/** Mutable fit settings, in squared embedding units and mean log-likelihood units respectively. */
export type GPUEmbeddingMixtureParameters = {
  /** Additive diagonal regularization, default 1e-6. */
  regularization?: number;
  /** Absolute change threshold on mean log likelihood, default 1e-4. Zero disables early stop. */
  tolerance?: number;
};

/** Packs `[regularization, tolerance]` for a float32 GPUParameterBuffer of length two. */
export function getGPUEmbeddingMixtureParameterValues({
  regularization = 1e-6,
  tolerance = 1e-4
}: GPUEmbeddingMixtureParameters = {}): Float32Array {
  const id = 'getGPUEmbeddingMixtureParameterValues';
  validateFiniteNumber(
    id,
    'regularization',
    regularization,
    EMBEDDING_MIXTURE_MINIMUM_VARIANCE,
    EMBEDDING_MIXTURE_MAXIMUM_REGULARIZATION
  );
  validateFiniteNumber(id, 'tolerance', tolerance, 0);
  return Float32Array.of(regularization, tolerance);
}
