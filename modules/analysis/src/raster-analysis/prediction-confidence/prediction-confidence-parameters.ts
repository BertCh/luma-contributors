// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const PREDICTION_CONFIDENCE_ID = 'raster-prediction-confidence';
/** Per-thread class probabilities and vote counts are kept in private arrays. */
export const MAXIMUM_CLASS_COUNT = 32;
/** Per-thread member losses for an ensemble log-sum-exp are kept in private arrays. */
export const MAXIMUM_MEMBER_COUNT = 16;
/** Six scratch words per cell must fit one baseline storage binding. Counts also remain exact. */
export const MAXIMUM_CELL_COUNT = 2 ** 22;
/** The canonical member-major class stack must fit one baseline storage binding. */
export const MAXIMUM_INPUT_VALUE_COUNT = 2 ** 25;
/** The final calibration dispatch folds the complete, bounded reliability table. */
export const MAXIMUM_BIN_COUNT = 64;
/** Each iteration declares a bounded hierarchy of paired objective evaluations. */
export const MAXIMUM_TEMPERATURE_ITERATIONS = 32;
export const DEFAULT_TEMPERATURE_ITERATIONS = 24;
/** Keeps scaled logit differences representable across the full finite float32 domain. */
export const MINIMUM_TEMPERATURE = 1 / 16;
export const MAXIMUM_TEMPERATURE = 16;
/** The narrowest supported bracket is wider than one float32 ULP at the upper temperature bound. */
export const MINIMUM_TEMPERATURE_TOLERANCE = 2 ** -16;
export const MAXIMUM_TEMPERATURE_TOLERANCE = 1;
export const TEMPERATURE_PARAMETER_COUNT = 3;
/** Allows rounding error in supplied distributions before normalizing their mass to one. */
export const PROBABILITY_SUM_TOLERANCE = 1e-4;

export type GPURasterPredictionConfidenceParameterOptions = {
  /** Inclusive lower temperature bound. Defaults to 1/16. */
  minimumTemperature?: number;
  /** Inclusive upper temperature bound. Defaults to 16. */
  maximumTemperature?: number;
  /** Absolute bracket-width stopping tolerance. Defaults to 0.001. */
  tolerance?: number;
};

/** Packs per-frame temperature settings for a float32 GPUParameterBuffer of length three. */
export function getGPURasterPredictionConfidenceParameterValues(
  options: GPURasterPredictionConfidenceParameterOptions = {}
): Float32Array {
  const {
    minimumTemperature = MINIMUM_TEMPERATURE,
    maximumTemperature = MAXIMUM_TEMPERATURE,
    tolerance = 0.001
  } = options;
  for (const [name, value] of [
    ['minimumTemperature', minimumTemperature],
    ['maximumTemperature', maximumTemperature]
  ] as const) {
    validateFiniteNumber(
      PREDICTION_CONFIDENCE_ID,
      name,
      value,
      MINIMUM_TEMPERATURE,
      MAXIMUM_TEMPERATURE
    );
  }
  validateRequirement(
    PREDICTION_CONFIDENCE_ID,
    Math.fround(minimumTemperature) <= Math.fround(maximumTemperature),
    'minimumTemperature must be at most maximumTemperature'
  );
  validateFiniteNumber(
    PREDICTION_CONFIDENCE_ID,
    'tolerance',
    tolerance,
    MINIMUM_TEMPERATURE_TOLERANCE,
    MAXIMUM_TEMPERATURE_TOLERANCE
  );
  return new Float32Array([minimumTemperature, maximumTemperature, tolerance]);
}
