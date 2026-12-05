// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPU_POSE_RIGIDITY_TOLERANCE} from '../../analysis-core/contracts/camera-geometry';
import {validateFiniteNumber} from '../../analysis-core/kernels/gpu-contributor-utils';

export const OBJECT_BOX_TRANSFORM_ID = 'gpu-object-box-transform';
// At most 128 MiB of v1 box words per packed binding on a default WebGPU device.
export const GPU_OBJECT_BOX_TRANSFORM_MAXIMUM_OBJECTS = 2 ** 21;
// Explicit merge uses bounded, ordered pair walks. This also bounds the prefix scan to one block.
export const GPU_OBJECT_BOX_TRANSFORM_MAXIMUM_MERGE_OBJECTS = 256;
export const GPU_OBJECT_BOX_TRANSFORM_PARAMETER_LENGTH = 1;
// Leaves a float32 rounding margin for Gram products and the determinant of near-unit bases.
export const MINIMUM_RIGIDITY_TOLERANCE = 2 ** -18;
// A larger error allowance would classify visibly scaled or sheared matrices as rigid.
export const MAXIMUM_RIGIDITY_TOLERANCE = 0.125;

/** Extra bits in the v1 flags word. The flags from the source record are preserved. */
export const GPU_OBJECT_BOX_TRANSFORM_FLAGS = {
  /** The pose's linear part exceeded the orthogonality or proper-determinant tolerance. */
  nonRigidTransform: 1 << 7,
  /** The pose index or words were unusable, or the pose collapsed a required direction. */
  invalidPose: 1 << 8,
  /** The combined support exceeded the v1 uint32 support field. */
  supportCountSaturated: 1 << 9,
  /** An envelope in the representative box's axes was fitted to multiple transformed boxes. */
  mergedApproximation: 1 << 10
} as const;

export type GPUObjectBoxTransformSettings = {
  /** Maximum float32 error in both Gram matrices and the determinant, in [2^-18, 0.125]. Defaults to 0.002. */
  rigidityTolerance?: number;
};

/** Packs the replayable float32 rigidity tolerance. */
export function getGPUObjectBoxTransformParameterValues(
  settings: GPUObjectBoxTransformSettings = {},
  id = OBJECT_BOX_TRANSFORM_ID
): Float32Array {
  const tolerance = settings.rigidityTolerance ?? GPU_POSE_RIGIDITY_TOLERANCE;
  validateFiniteNumber(
    id,
    'rigidityTolerance',
    tolerance,
    MINIMUM_RIGIDITY_TOLERANCE,
    MAXIMUM_RIGIDITY_TOLERANCE
  );
  return new Float32Array([tolerance]);
}
