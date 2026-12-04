// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../gpu-contributor-utils';

export const POSE_LEAST_SQUARES_ID = 'pose-least-squares';
export const POSE_STEP_COMPONENT_COUNT = 6;
export const POSE_PARAMETER_COUNT = 4;
/** Bounds serial normal-equation accumulation and trial evaluation per pose. */
export const POSE_LEAST_SQUARES_MAXIMUM_OBSERVATIONS = 64;
/** Bounds the batch to 3 MiB of packed camera positions at the maximum observation count. */
export const POSE_LEAST_SQUARES_MAXIMUM_BATCH_COUNT = 4096;
/** Bounds the relative squared pivot of the diagonally equilibrated undamped Gram matrix. */
export const POSE_RANK_TOLERANCE = 1e-5;
/** Per-observation loss limit leaves six exponent bits for summing 64 GPU slots. */
export const POSE_MAXIMUM_OBSERVATION_LOSS = 2 ** 120;
/** Caps the scaled diagonal addition so its factor stays within a useful float32 range. */
export const POSE_MAXIMUM_DAMPING = 1e6;
export const POSE_DAMPING_RESTART = 1e-6;
export const FLOAT32_MINIMUM_NORMAL = 2 ** -126;

/** Per-batch output flags. Only accepted rows have nonzero steps. */
export const POSE_LEAST_SQUARES_FLAGS = Object.freeze({
  /** The current linearization and solve were usable. A rejected step can still be valid. */
  VALID: 1,
  ACCEPTED_STEP: 2,
  RANK_DEFICIENT: 4,
  /** A rejected proposal's next damping reached the caller's upper bound. */
  DAMPING_LIMIT_REACHED: 8,
  INVALID_INPUT: 16,
  NUMERICAL_FAILURE: 32,
  /** A proposed transform made at least one unmasked projection or the trial objective unusable. */
  TRIAL_INVALID: 64,
  /** Full-rank system with a zero computed gradient. No proposal was needed. */
  STATIONARY: 128
} as const);

export type PoseLeastSquaresShape = {
  batchCount: number;
  /** Fixed slots per batch row. Set mask to zero on padding. */
  observationCount: number;
};

export type PoseLeastSquaresParameters = {
  /** Huber transition radius in normalized image coordinates. Zero selects quadratic loss. */
  huberScale?: number;
  /** Strict lower bound for positive camera depth, in camera position units. */
  minimumDepth?: number;
  minimumDamping?: number;
  maximumDamping?: number;
};

export function validateGPUPoseLeastSquaresShape(id: string, shape: PoseLeastSquaresShape): void {
  validateCapacity(id, 'batchCount', shape.batchCount, 1, POSE_LEAST_SQUARES_MAXIMUM_BATCH_COUNT);
  validateCapacity(
    id,
    'observationCount',
    shape.observationCount,
    1,
    POSE_LEAST_SQUARES_MAXIMUM_OBSERVATIONS
  );
}

export function validateCPUPoseLeastSquaresShape(id: string, shape: PoseLeastSquaresShape): void {
  // The largest output has six words per pose and the largest input has three per slot.
  const maximumSlotCount = Math.floor(Number.MAX_SAFE_INTEGER / 3);
  validateCapacity(
    id,
    'batchCount',
    shape.batchCount,
    1,
    Math.floor(Number.MAX_SAFE_INTEGER / POSE_STEP_COMPONENT_COUNT)
  );
  validateCapacity(id, 'observationCount', shape.observationCount, 1, maximumSlotCount);
  validateCapacity(
    id,
    'batchCount * observationCount',
    shape.batchCount * shape.observationCount,
    1,
    maximumSlotCount
  );
}

/** Packs the per-frame words [huberScale, minimumDepth, minimumDamping, maximumDamping]. */
export function getGPUPoseLeastSquaresParameterValues(
  parameters: PoseLeastSquaresParameters = {}
): Float32Array {
  const {
    huberScale = 0,
    minimumDepth = 1e-6,
    minimumDamping = 0,
    maximumDamping = 1e3
  } = parameters;
  const id = POSE_LEAST_SQUARES_ID;
  validateFiniteNumber(id, 'huberScale', huberScale, 0);
  validateRequirement(
    id,
    Math.fround(huberScale) === 0 || Math.fround(huberScale) >= FLOAT32_MINIMUM_NORMAL,
    'huberScale must encode zero or a positive normal float32 value'
  );
  validateFiniteNumber(id, 'minimumDepth', minimumDepth, FLOAT32_MINIMUM_NORMAL);
  validateFiniteNumber(id, 'minimumDamping', minimumDamping, 0, POSE_MAXIMUM_DAMPING);
  validateFiniteNumber(id, 'maximumDamping', maximumDamping, 0, POSE_MAXIMUM_DAMPING);
  validateRequirement(
    id,
    Math.fround(minimumDamping) <= Math.fround(maximumDamping),
    'minimumDamping must be at most maximumDamping in float32'
  );
  return Float32Array.of(huberScale, minimumDepth, minimumDamping, maximumDamping);
}
