// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateFiniteNumber,
  validateOption
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const SPATIAL_INTERACTION_GLM_FAMILIES = ['poisson', 'negative-binomial'] as const;
export type SpatialInteractionGLMFamily = (typeof SPATIAL_INTERACTION_GLM_FAMILIES)[number];

export type SpatialInteractionGLMParameters = {
  /** Largest undamped log-mean change for convergence, in [1e-7, 1e-3]. Default 1e-5. */
  tolerance?: number;
  /** Fixed NB2 dispersion in Var(Y) = mean + dispersion * mean². Use zero for Poisson. */
  dispersion?: number;
};

export const GPU_SPATIAL_INTERACTION_GLM_PARAMETER_COUNT = 2;
export const SPATIAL_INTERACTION_GLM_ID = 'spatial-interaction-glm';
export const SPATIAL_INTERACTION_GLM_DEFAULT_MAXIMUM_ITERATIONS = 64;
// Keeps the dispersion nonnegative and normal in f32 and dispersion * exp(60) finite.
export const SPATIAL_INTERACTION_GLM_MINIMUM_DISPERSION = 1e-8;
export const SPATIAL_INTERACTION_GLM_MAXIMUM_DISPERSION = 1e6;
// Float32 resolution and the scale of the undamped log-mean change guide this range.
export const SPATIAL_INTERACTION_GLM_MINIMUM_TOLERANCE = 1e-7;
// A recession direction for either count family forces an undamped change of at least one.
export const SPATIAL_INTERACTION_GLM_MAXIMUM_TOLERANCE = 1e-3;
export const SPATIAL_INTERACTION_GLM_MAXIMUM_ABSOLUTE_LOG_MEAN = 60;
// At 2^20 pairs, n * exp(60) * 1024^2 < 2^127, so Fisher sums stay finite.
export const SPATIAL_INTERACTION_GLM_MAXIMUM_ABSOLUTE_COVARIATE = 1024;

/** Packs [tolerance, dispersion] for a caller-owned GPUParameterBuffer. */
export function getGPUSpatialInteractionGLMParameterValues(
  family: SpatialInteractionGLMFamily,
  {tolerance = 1e-5, dispersion = 0}: SpatialInteractionGLMParameters = {}
): Float32Array {
  validateOption(SPATIAL_INTERACTION_GLM_ID, 'family', family, SPATIAL_INTERACTION_GLM_FAMILIES);
  validateFiniteNumber(
    SPATIAL_INTERACTION_GLM_ID,
    'tolerance',
    tolerance,
    Math.fround(SPATIAL_INTERACTION_GLM_MINIMUM_TOLERANCE),
    Math.fround(SPATIAL_INTERACTION_GLM_MAXIMUM_TOLERANCE)
  );
  const overdispersed = family === 'negative-binomial';
  validateFiniteNumber(
    SPATIAL_INTERACTION_GLM_ID,
    'dispersion',
    dispersion,
    overdispersed ? Math.fround(SPATIAL_INTERACTION_GLM_MINIMUM_DISPERSION) : 0,
    overdispersed ? SPATIAL_INTERACTION_GLM_MAXIMUM_DISPERSION : 0
  );
  return new Float32Array([tolerance, dispersion]);
}
