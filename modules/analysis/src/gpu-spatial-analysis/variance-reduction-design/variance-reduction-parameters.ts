// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getPredictionCovarianceModelCode,
  validatePredictionCovariance,
  type GPUPredictionCovariance
} from '../spatial-interpolation/prediction-covariance';
import {
  validateFiniteNumber,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** The observation covariance is factored in one invocation using a private dense matrix. */
export const GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_DENSE_MATRIX_SIZE = 32;
/** Bounds the candidate argmax and the width of the cached conditional covariance. */
export const GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_CANDIDATE_COUNT = 128;
/** Bounds the fixed-order sum per candidate and the height of the cached covariance. */
export const GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_TARGET_COUNT = 256;
/** Bounds the number of unrolled greedy rounds. */
export const GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_ITERATIONS = 32;
/** Number of float32 rows in the per-frame covariance parameter view. */
export const GPU_KRIGING_VARIANCE_REDUCTION_PARAMETER_LENGTH = 8;

/** Below this fraction of prior observed variance, float32 covariance cancellation is unresolved. */
export const RELATIVE_CONDITIONAL_VARIANCE_TOLERANCE = 1e-6;
export const MINIMUM_NORMAL_FLOAT32 = 2 ** -126;

/**
 * Packs covariance and independent measurement error for a caller-owned GPUParameterBuffer.
 * The covariance nugget is shared by exactly coincident coordinates, as in GPULocalKriging.
 * Measurement error applies independently to each existing and proposed observation.
 */
export function getGPUKrigingVarianceReductionParameterValues(
  covariance: GPUPredictionCovariance,
  measurementErrorVariance = 0,
  destination = new Float32Array(GPU_KRIGING_VARIANCE_REDUCTION_PARAMETER_LENGTH)
): Float32Array {
  const id = 'getGPUKrigingVarianceReductionParameterValues';
  validateViewLength(
    id,
    'destination',
    destination,
    GPU_KRIGING_VARIANCE_REDUCTION_PARAMETER_LENGTH
  );
  validatePredictionCovariance(covariance, id);
  validateFiniteNumber(id, 'measurementErrorVariance', measurementErrorVariance, 0);
  validateRequirement(
    id,
    measurementErrorVariance === 0 || Math.fround(measurementErrorVariance) > 0,
    'measurementErrorVariance must be zero or positive after float32 encoding'
  );
  const nugget = covariance.nugget ?? 0;
  const scale = covariance.sill + nugget + measurementErrorVariance;
  validateFiniteNumber(
    id,
    'covariance.sill + covariance.nugget + measurementErrorVariance',
    scale,
    MINIMUM_NORMAL_FLOAT32
  );
  validateFiniteNumber(id, 'covariance.range', covariance.range, MINIMUM_NORMAL_FLOAT32);
  const errorFraction = measurementErrorVariance / scale;
  validateRequirement(
    id,
    measurementErrorVariance === 0 || Math.fround(errorFraction) >= MINIMUM_NORMAL_FLOAT32,
    'measurementErrorVariance must be a normal float32 fraction of the total observed variance when positive'
  );
  const nuggetFraction = Math.fround(nugget / scale);
  const sillFraction = Math.fround(covariance.sill / scale);
  validateRequirement(
    id,
    sillFraction + nuggetFraction > 0,
    'encoded latent variance (covariance.sill plus covariance.nugget) must be positive'
  );
  // Keep the shared per-frame covariance header and model-code positions. The two variances
  // in the structure are fractions of the observed prior variance. Encode the independent
  // error fraction on the host so shaders never need a reciprocal of the full variance scale.
  destination.set([
    scale,
    errorFraction,
    Number(measurementErrorVariance > 0),
    0,
    getPredictionCovarianceModelCode(covariance),
    nuggetFraction,
    sillFraction,
    covariance.range
  ]);
  return destination;
}
