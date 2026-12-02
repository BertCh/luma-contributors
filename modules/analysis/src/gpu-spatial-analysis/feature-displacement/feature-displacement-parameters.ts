// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Four position/solver scales followed by a dimensionless separation-padding ratio. */
export const GPU_FEATURE_DISPLACEMENT_PARAMETER_LENGTH = 5;

// Keep squared distances and accumulated gradients in the normal float32 range.
export const MINIMUM_FEATURE_DISPLACEMENT_DISTANCE = 2 ** -20;
export const MAXIMUM_FEATURE_DISPLACEMENT_DISTANCE = 2 ** 30;
// Keep the linearized system positive definite and its diagonal representable.
export const MINIMUM_FEATURE_DISPLACEMENT_ANCHOR_WEIGHT = 2 ** -10;
export const MAXIMUM_FEATURE_DISPLACEMENT_ANCHOR_WEIGHT = 2 ** 10;
// A larger target is expressed in units of the requested separation.
export const MAXIMUM_FEATURE_DISPLACEMENT_PADDING_RATIO = 1;

export type GPUFeatureDisplacementParameters = {
  /** Strict Euclidean conflict threshold, in position units. */
  minimumSeparation: number;
  /** Maximum Euclidean movement from each original position, in position units. */
  maximumDisplacement: number;
  /** Relative penalty for original-position movement. Default 1/16. */
  anchorWeight?: number;
  /** Maximum last-iteration movement used to report numerical convergence. Default 2^-16. */
  movementTolerance?: number;
  /** Extra separation targeted for initially conflicting pairs, as a fraction of minimumSeparation. Default 1/16. */
  separationPaddingRatio?: number;
};

/** Packs validated values for a caller-owned float32 GPUParameterBuffer. */
export function getGPUFeatureDisplacementParameterValues(
  parameters: GPUFeatureDisplacementParameters
): Float32Array {
  const id = 'feature-displacement';
  const {
    minimumSeparation,
    maximumDisplacement,
    anchorWeight = 1 / 16,
    movementTolerance = 2 ** -16,
    separationPaddingRatio = 1 / 16
  } = parameters;
  validateFiniteNumber(
    id,
    'minimumSeparation',
    minimumSeparation,
    MINIMUM_FEATURE_DISPLACEMENT_DISTANCE,
    MAXIMUM_FEATURE_DISPLACEMENT_DISTANCE
  );
  validateFiniteNumber(
    id,
    'maximumDisplacement',
    maximumDisplacement,
    0,
    MAXIMUM_FEATURE_DISPLACEMENT_DISTANCE
  );
  validateRequirement(
    id,
    maximumDisplacement === 0 || maximumDisplacement >= MINIMUM_FEATURE_DISPLACEMENT_DISTANCE,
    `maximumDisplacement must be zero or in [${MINIMUM_FEATURE_DISPLACEMENT_DISTANCE}, ${MAXIMUM_FEATURE_DISPLACEMENT_DISTANCE}]`
  );
  validateFiniteNumber(
    id,
    'anchorWeight',
    anchorWeight,
    MINIMUM_FEATURE_DISPLACEMENT_ANCHOR_WEIGHT,
    MAXIMUM_FEATURE_DISPLACEMENT_ANCHOR_WEIGHT
  );
  validateFiniteNumber(
    id,
    'movementTolerance',
    movementTolerance,
    MINIMUM_FEATURE_DISPLACEMENT_DISTANCE,
    MAXIMUM_FEATURE_DISPLACEMENT_DISTANCE
  );
  validateFiniteNumber(
    id,
    'separationPaddingRatio',
    separationPaddingRatio,
    0,
    MAXIMUM_FEATURE_DISPLACEMENT_PADDING_RATIO
  );
  return new Float32Array([
    minimumSeparation,
    maximumDisplacement,
    anchorWeight,
    movementTolerance,
    separationPaddingRatio
  ]);
}
