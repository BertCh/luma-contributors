// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Reference-tier cap for the two per-candidate dense entity matrices. */
export const GPU_PANEL_ERROR_RANDOM_EFFECTS_MAXIMUM_ENTITY_COUNT = 16;
/** Bounds the time-mean and within-period GLS work in each profile evaluation. */
export const GPU_PANEL_ERROR_RANDOM_EFFECTS_MAXIMUM_PERIOD_COUNT = 16;
/** Bounds the dense coefficient solve and optional sandwich matrix, including the intercept. */
export const GPU_PANEL_ERROR_RANDOM_EFFECTS_MAXIMUM_PREDICTOR_COUNT = 7;
/** Each refinement adds a bounded grid of 289 dense profile evaluations. */
export const GPU_PANEL_ERROR_RANDOM_EFFECTS_MAXIMUM_ITERATIONS = 8;

export const PANEL_ERROR_RANDOM_EFFECTS_ID =
  'spatial-panel-error-random-effects-maximum-likelihood';
export const PANEL_ERROR_RANDOM_EFFECTS_GRID_SIDE = 17;
/** Bounds centered GLS moments and RSS before their float32 reductions. */
export const PANEL_ERROR_RANDOM_EFFECTS_MAXIMUM_CENTERED_MAGNITUDE = 1e17;

export const GPU_PANEL_ERROR_RANDOM_EFFECTS_PARAMETER_LENGTH = 3;
export const PANEL_ERROR_RANDOM_EFFECTS_STATUS_FIELDS = [
  'code',
  'converged',
  'iterationCount',
  'iterationLimitReached',
  'approximation'
] as const;

export function validatePanelErrorRandomEffectsDimensions(
  id: string,
  entityCount: number,
  periodCount: number,
  predictorCount: number,
  maximumIterations: number
): void {
  validateCapacity(
    id,
    'weights entityCount',
    entityCount,
    2,
    GPU_PANEL_ERROR_RANDOM_EFFECTS_MAXIMUM_ENTITY_COUNT
  );
  validateCapacity(
    id,
    'periodCount',
    periodCount,
    2,
    GPU_PANEL_ERROR_RANDOM_EFFECTS_MAXIMUM_PERIOD_COUNT
  );
  validateCapacity(
    id,
    'predictorCount',
    predictorCount,
    1,
    GPU_PANEL_ERROR_RANDOM_EFFECTS_MAXIMUM_PREDICTOR_COUNT
  );
  validateCapacity(
    id,
    'maximumIterations',
    maximumIterations,
    1,
    GPU_PANEL_ERROR_RANDOM_EFFECTS_MAXIMUM_ITERATIONS
  );
  validateRequirement(
    id,
    entityCount * periodCount > predictorCount + 1,
    'response rowCount must exceed predictorCount + 1'
  );
}

export type GPUSpatialPanelErrorRandomEffectsParameters = {
  /** Maximum |lambda| times the largest weight row sum. Zero fixes lambda to zero. Default 0.9. */
  maximumScaledLambda?: number;
  /** Upper bound on random-effect variance / innovation variance. Zero fixes it to zero. Default 32. */
  maximumVarianceRatio?: number;
  /** Maximum grid spacing on both the scaled-lambda and log(1 + T * ratio) axes. Default 0.001. */
  tolerance?: number;
};

/** Packs the per-frame profile bounds and grid tolerance, in the documented order. */
export function getGPUSpatialPanelErrorRandomEffectsParameterValues(
  options: GPUSpatialPanelErrorRandomEffectsParameters = {}
): Float32Array {
  const {maximumScaledLambda = 0.9, maximumVarianceRatio = 32, tolerance = 0.001} = options;
  const id = PANEL_ERROR_RANDOM_EFFECTS_ID;
  validateFiniteNumber(id, 'maximumScaledLambda', maximumScaledLambda);
  validateFiniteNumber(id, 'maximumVarianceRatio', maximumVarianceRatio);
  validateFiniteNumber(id, 'tolerance', tolerance);
  validateRequirement(
    id,
    maximumScaledLambda >= 0 && maximumScaledLambda <= 0.95,
    'maximumScaledLambda must be in [0, 0.95]'
  );
  validateRequirement(
    id,
    maximumVarianceRatio >= 0 && maximumVarianceRatio <= 64,
    'maximumVarianceRatio must be in [0, 64]'
  );
  validateRequirement(
    id,
    Math.fround(tolerance) >= Math.fround(1e-6) && Math.fround(tolerance) <= 1,
    'tolerance must round to a float32 in [1e-6, 1]'
  );
  return Float32Array.of(maximumScaledLambda, maximumVarianceRatio, tolerance);
}

export const GPU_PANEL_ERROR_RANDOM_EFFECTS_SUMMARY = Object.freeze({
  lambda: 0,
  varianceRatio: 1,
  innovationVariance: 2,
  randomEffectVariance: 3,
  logLikelihood: 4,
  boundary: 5
} as const);

export const GPU_PANEL_ERROR_RANDOM_EFFECTS_SUMMARY_LENGTH = 6;

export const GPU_PANEL_ERROR_RANDOM_EFFECTS_STATUS = Object.freeze({
  OK: 0,
  INVALID_INPUT: 1,
  NUMERICAL_FAILURE: 2,
  INCOMPLETE_WEIGHTS: 3
} as const);
