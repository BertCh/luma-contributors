// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUSpatialContext} from '../../../analysis-core/contracts/spatial-context';
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort
} from '../../../analysis-core/contracts/status';
import {GPU_SPLAT_TRAINING_MAXIMUM_SPLATS} from '../splat-training-parameters';

export const SPLAT_TRAINING_PROJECTION_ID = 'gpu-splat-training-projection';
export const SPLAT_TRAINING_PROJECTION_ADJOINT_ID = 'gpu-splat-training-projection-adjoint';

/** Shares the projected training step's splat budget so outputs can be passed directly to it. */
export const GPU_SPLAT_TRAINING_PROJECTION_MAXIMUM_SPLATS = GPU_SPLAT_TRAINING_MAXIMUM_SPLATS;
/** World covariance as [xx, xy, xz, yy, yz, zz]. */
export const GPU_SPLAT_TRAINING_PROJECTION_COVARIANCE_LENGTH = 6;
/** Three world-mean gradients followed by the six unique world-covariance gradients. */
export const GPU_SPLAT_TRAINING_PROJECTION_GRADIENT_LENGTH = 9;
/** Three camera-axis rotation gradients, three translation gradients, and four intrinsics. */
export const GPU_SPLAT_TRAINING_PROJECTION_CAMERA_GRADIENT_LENGTH = 10;

// Work in a recentered scene. These bounds keep projection coordinates, its Jacobian and
// covariance-factor products representable before the tighter screen-space training checks.
export const PROJECTION_MAXIMUM_POSITION_MAGNITUDE = 2 ** 16;
export const PROJECTION_MAXIMUM_COVARIANCE_MAGNITUDE = 2 ** 20;
export const PROJECTION_MINIMUM_DEPTH = 2 ** -8;
export const PROJECTION_MAXIMUM_FOCAL_LENGTH = 2 ** 12;
export const PROJECTION_ROTATION_GRAM_TOLERANCE = 1e-4;
// A camera term below this limit cannot overflow when all 256 rows sum with the same sign.
export const PROJECTION_MAXIMUM_CAMERA_GRADIENT_MAGNITUDE = 2 ** 118;
// Upper bound on the row's intermediate-magnitude exponent, leaving float32 overflow headroom.
export const PROJECTION_MAXIMUM_PULLBACK_EXPONENT = 126;

export type GPUSplatTrainingProjectionStatus = Required<
  GPUCompletenessStatusPort & GPUInvalidStatusPort & GPUApproximationStatusPort
>;

/** The same scene/camera views are needed by the forward projection and its adjoint. */
export type SplatTrainingProjectionInput = {
  id?: string;
  /** One native scene-space centre [x, y, z] per splat. */
  positions: GraphDataView<'float32x3'>;
  /** Positive-definite world covariance, packed per splat as [xx, xy, xz, yy, yz, zz]. */
  covariances: GraphDataView<'float32'>;
  /** One perspective camera packed by getGPUSplatCameraParameterValues. */
  camera: GraphDataView<'float32'>;
  /** Native Cartesian scene coordinates. The camera operates in the same scene frame. */
  spatialContext?: GPUSpatialContext;
};
