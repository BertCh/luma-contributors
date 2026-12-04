// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';
import {
  getGPULocalKrigingParameterLength,
  getGPULocalKrigingParameterValues,
  validatePredictionCovariance,
  type GPUPredictionCovariance
} from '../prediction-covariance';

/** Bounds the private isotonic blocks and the aggregate local-kriging graph budget. */
export const GPU_INDICATOR_KRIGING_MAXIMUM_THRESHOLD_COUNT = 15;

// A packed binding may start up to 63 words before the logical view. Keep WGSL indices in u32.
const MAXIMUM_PACKED_WORD_COUNT = 0xffffffff - 63;
// WGSL float comparisons may flush subnormal operands to zero.
const MINIMUM_NORMAL_FLOAT32 = 2 ** -126;
export const INDICATOR_KRIGING_MODEL_WORD_COUNT = getGPULocalKrigingParameterLength(1, 1);

export function getIndicatorKrigingOutputLength(
  id: string,
  queryCount: number,
  thresholdCount: number
): number {
  validateCapacity(id, 'queries.length', queryCount, 0, MAXIMUM_PACKED_WORD_COUNT / 4);
  const length = queryCount * thresholdCount;
  validateCapacity(id, 'queries.length * thresholds.length', length, 0, MAXIMUM_PACKED_WORD_COUNT);
  return length;
}

export function validateIndicatorKrigingSampleCount(id: string, sampleCount: number): void {
  validateCapacity(id, 'positions.length', sampleCount, 0, MAXIMUM_PACKED_WORD_COUNT / 4);
}

/** Validate model-array sizes before copying any caller data. */
export function getIndicatorKrigingThresholdCount(
  id: string,
  thresholds: readonly number[] | Float32Array,
  covariance: readonly GPUPredictionCovariance[]
): number {
  validateCapacity(
    id,
    'thresholds.length',
    thresholds?.length,
    1,
    GPU_INDICATOR_KRIGING_MAXIMUM_THRESHOLD_COUNT
  );
  const thresholdCount = thresholds.length;
  validateRequirement(
    id,
    covariance?.length === thresholdCount,
    `covariance.length must equal thresholds.length (${thresholdCount})`
  );
  return thresholdCount;
}

/** Pack threshold words followed by one standard univariate local-kriging block per threshold. */
export function getIndicatorKrigingParameterValues(
  id: string,
  thresholds: readonly number[] | Float32Array,
  covariance: readonly GPUPredictionCovariance[]
): Float32Array {
  const thresholdCount = getIndicatorKrigingThresholdCount(id, thresholds, covariance);
  const values = new Float32Array(thresholdCount * (1 + INDICATOR_KRIGING_MODEL_WORD_COUNT));
  let precedingThreshold = -Infinity;
  for (let thresholdIndex = 0; thresholdIndex < thresholdCount; thresholdIndex++) {
    const threshold = thresholds[thresholdIndex];
    const thresholdName = `thresholds[${thresholdIndex}]`;
    validateFiniteNumber(id, thresholdName, threshold);
    values[thresholdIndex] = threshold;
    const encodedMagnitude = Math.abs(values[thresholdIndex]);
    validateRequirement(
      id,
      encodedMagnitude === 0 || encodedMagnitude >= MINIMUM_NORMAL_FLOAT32,
      `${thresholdName} must encode as zero or have float32 magnitude of at least 2^-126`
    );
    validateRequirement(
      id,
      threshold >= precedingThreshold,
      `${thresholdName} must be at least the preceding threshold`
    );
    precedingThreshold = threshold;

    const variogramName = `covariance[${thresholdIndex}]`;
    const source = covariance[thresholdIndex];
    validateRequirement(id, source != null, `${variogramName} must be a supplied variogram model`);
    const capturedCovariance = captureConstructionFields(source, [
      'model',
      'range',
      'sill',
      'nugget',
      'smoothness'
    ]);
    validatePredictionCovariance(capturedCovariance, id, variogramName);
    const totalSill = Math.fround(capturedCovariance.sill + (capturedCovariance.nugget ?? 0));
    const encodedTotalSill = Math.fround(
      Math.fround(capturedCovariance.sill) + Math.fround(capturedCovariance.nugget ?? 0)
    );
    validateRequirement(
      id,
      Number.isFinite(totalSill) &&
        Number.isFinite(encodedTotalSill) &&
        totalSill > 0 &&
        encodedTotalSill > 0,
      `${variogramName}.sill plus ${variogramName}.nugget must be positive and finite after float32 encoding`
    );
    const modelStart = thresholdCount + thresholdIndex * INDICATOR_KRIGING_MODEL_WORD_COUNT;
    getGPULocalKrigingParameterValues(
      {covariance: capturedCovariance},
      values.subarray(modelStart, modelStart + INDICATOR_KRIGING_MODEL_WORD_COUNT)
    );
  }
  return values;
}
