// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateFiniteNumber, validateRequirement} from '../kernels/gpu-contributor-utils';

/** A 2^20-cell cap keeps each row-scaled scratch plane at or below 4 MiB. */
export const GPU_ADAPTIVE_TIME_STEP_MAXIMUM_CELL_COUNT = 2 ** 20;
/** Limits the accepted-duration history and the number of possible physical steps per encoding. */
export const GPU_ADAPTIVE_TIME_STEP_MAXIMUM_STEP_COUNT = 256;
/** Limits the number of unrolled attempts, including retries, per encoding. */
export const GPU_ADAPTIVE_TIME_STEP_MAXIMUM_ITERATION_COUNT = 256;
/** Limits the number of halvings of a proposed time step before giving up on that step. */
export const GPU_ADAPTIVE_TIME_STEP_MAXIMUM_RETRY_COUNT = 8;
export const GPU_ADAPTIVE_TIME_STEP_PARAMETER_LENGTH = 4;

export const ADAPTIVE_TIME_STEP_OPERATION = 'GPUAdaptiveTimeStep';
// Subnormal durations can flush to zero in WGSL. A step must advance physical time.
export const MINIMUM_NORMAL_TIME_STEP = 2 ** -126;

export const TIME_STEP_PARAMETER_SLOT = {
  cellCrossingRate: 0,
  maximumTimeStep: 1,
  courantFactor: 2,
  errorTolerance: 3
} as const;

export const ADAPTIVE_TIME_STEP_STATUS_FIELDS = [
  'stepCount',
  'rejectionCount',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'retryLimitReached',
  'validity',
  'approximation'
] as const;

export type GPUAdaptiveTimeStepSettings = {
  /** Normal float32 signed velocity in cells per second, or zero. Positive moves toward increasing indices. */
  cellCrossingRate: number;
  /** Positive normal float32 cap on a proposed duration, in seconds. */
  maximumTimeStep: number;
  /** Courant safety factor in [smallest positive normal float32, 1]. Defaults to 1. */
  courantFactor?: number;
  /** Finite nonnegative absolute local error tolerance, in the units of the input field. */
  errorTolerance: number;
};

/** Packs controls for a float32 GPUParameterBuffer. Durations are expressed in seconds. */
export function getGPUAdaptiveTimeStepParameterValues(
  settings: GPUAdaptiveTimeStepSettings
): Float32Array {
  const {cellCrossingRate, maximumTimeStep, courantFactor = 1, errorTolerance} = settings;
  const operation = ADAPTIVE_TIME_STEP_OPERATION;
  validateFiniteNumber(operation, 'cellCrossingRate', cellCrossingRate);
  const rate = Math.fround(cellCrossingRate);
  validateRequirement(
    operation,
    rate === 0 || Math.abs(rate) >= MINIMUM_NORMAL_TIME_STEP,
    'cellCrossingRate must be zero or have normal float32 magnitude'
  );
  validateFiniteNumber(operation, 'maximumTimeStep', maximumTimeStep, MINIMUM_NORMAL_TIME_STEP);
  validateFiniteNumber(operation, 'courantFactor', courantFactor, MINIMUM_NORMAL_TIME_STEP, 1);
  validateFiniteNumber(operation, 'errorTolerance', errorTolerance, 0);
  const values = new Float32Array(GPU_ADAPTIVE_TIME_STEP_PARAMETER_LENGTH);
  values[TIME_STEP_PARAMETER_SLOT.cellCrossingRate] = rate;
  values[TIME_STEP_PARAMETER_SLOT.maximumTimeStep] = maximumTimeStep;
  values[TIME_STEP_PARAMETER_SLOT.courantFactor] = courantFactor;
  values[TIME_STEP_PARAMETER_SLOT.errorTolerance] = errorTolerance;
  return values;
}
