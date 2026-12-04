// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateFiniteNumber} from '../../analysis-core/kernels/gpu-contributor-utils';

export const POINT_CLOUD_CLOTH_GROUND_ID = 'gpu-pointcloud-cloth-ground';
export const POINT_CLOUD_CLOTH_GROUND_OPERATION = 'GPUPointCloudClothGround';

/** Bounds the unrolled graph and its per-round reduction scratch. */
export const GPU_POINT_CLOUD_CLOTH_GROUND_MAXIMUM_ITERATIONS = 256;
/** Leaves headroom for the packed XYZ offsets, including an aligned binding prefix. */
export const POINT_CLOUD_CLOTH_GROUND_MAXIMUM_POINT_COUNT = Math.floor((0xffffffff - 64) / 3);
/** Four neighbor differences, one gravity step and a height must fit in finite float32. */
export const GPU_POINT_CLOUD_CLOTH_GROUND_MAXIMUM_ELEVATION_MAGNITUDE = 2 ** 120;
/** Prevents a positive gravity step from being flushed to zero as a float32 subnormal. */
export const MINIMUM_GRAVITY_STEP = 2 ** -100;
/** Four incident springs leave a nonnegative coefficient on the cell's own previous height. */
export const MAXIMUM_STIFFNESS = 0.25;

export const CLOTH_SETTINGS = {
  gravityStep: 0,
  stiffness: 1,
  convergenceTolerance: 2,
  threshold: 3
} as const;

/** Four float32 words: gravityStep, stiffness, convergenceTolerance, threshold. */
export const GPU_POINT_CLOUD_CLOTH_GROUND_PARAMETER_LENGTH = 4;

export type GPUPointCloudClothGroundSettings = {
  /** Free-fall displacement in elevation units per round, default 0.25. */
  gravityStep?: number;
  /** Dimensionless per-neighbor spring coefficient in [0, 0.25], default 0.1875. */
  stiffness?: number;
  /** Absolute movement tolerance in elevation units, default min(0.001, gravityStep / 2). */
  convergenceTolerance?: number;
  /** Inclusive vertical distance to the cloth in elevation units, default 0.5. */
  threshold?: number;
};

/** Packs settings for a caller-owned float32 GPUParameterBuffer. Repack to change a replay. */
export function getGPUPointCloudClothGroundParameterValues(
  settings: GPUPointCloudClothGroundSettings = {}
): Float32Array {
  const identifier = POINT_CLOUD_CLOTH_GROUND_ID;
  const elevationLimit = GPU_POINT_CLOUD_CLOTH_GROUND_MAXIMUM_ELEVATION_MAGNITUDE;
  const {gravityStep = 0.25, stiffness = 0.1875, threshold = 0.5} = settings;
  validateFiniteNumber(
    identifier,
    'gravityStep',
    gravityStep,
    MINIMUM_GRAVITY_STEP,
    elevationLimit
  );
  validateFiniteNumber(identifier, 'stiffness', stiffness, 0, MAXIMUM_STIFFNESS);
  const maximumTolerance = Math.fround(gravityStep) / 2;
  const {convergenceTolerance = Math.min(0.001, maximumTolerance)} = settings;
  validateFiniteNumber(
    identifier,
    'convergenceTolerance',
    convergenceTolerance,
    0,
    maximumTolerance
  );
  validateFiniteNumber(identifier, 'threshold', threshold, 0, elevationLimit);
  return Float32Array.of(gravityStep, stiffness, convergenceTolerance, threshold);
}
