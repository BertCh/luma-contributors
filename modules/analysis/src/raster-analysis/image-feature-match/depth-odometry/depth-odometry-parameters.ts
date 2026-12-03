// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateFiniteNumber} from '../../../analysis-core/kernels/gpu-contributor-utils';

export const DEPTH_ODOMETRY_ID = 'depth-odometry';
// One 16-word moment record per match at the largest tree level.
export const MAXIMUM_DEPTH_ODOMETRY_MATCH_COUNT = 4096;
// Keep pixel addressing exact and each packed image depth binding at most 64 MiB.
export const MAXIMUM_DEPTH_ODOMETRY_IMAGE_AXIS = 4096;
export const DEPTH_ODOMETRY_TRANSFORM_LENGTH = 12;
export const DEPTH_ODOMETRY_PARAMETER_COUNT = 9;
export const DEPTH_ODOMETRY_MOMENT_LENGTH = 16;
export const DEPTH_ODOMETRY_FIT_LENGTH = 14;

// Bounds keep lifted-point covariance and squared residuals in float32 range.
export const DEPTH_ODOMETRY_MAXIMUM_COORDINATE = 100000000;
export const DEPTH_ODOMETRY_MINIMUM_FOCAL_LENGTH = 0.0001;
export const DEPTH_ODOMETRY_MINIMUM_INLIER_RADIUS = 0.000001;
// Preserve the former 1e-5 threshold for two equally strong axes and a weak third axis.
// The determinant is now normalized by the cube of the Frobenius norm, about (sqrt(2))^3.
export const DEPTH_ODOMETRY_MINIMUM_VOLUME_RATIO = 1e-5 / (2 * Math.SQRT2);
// Minimum Frobenius norm of mean centered cross-covariance, in squared depth units.
// Refuse microscopic support before normalizing a covariance whose products can underflow.
export const DEPTH_ODOMETRY_MINIMUM_COVARIANCE_NORM = 1e-16;
// Gram-matrix tolerance for supplied pose rotations before correction to a rigid frame.
export const DEPTH_ODOMETRY_RIGID_TOLERANCE = 0.001;

export type GPUDepthOdometryIntrinsics = {
  focalLengthX: number;
  focalLengthY: number;
  principalPointX: number;
  principalPointY: number;
};

export type GPUDepthOdometryParameters = {
  first: GPUDepthOdometryIntrinsics;
  second: GPUDepthOdometryIntrinsics;
  /** 3D residual threshold in the shared depth units. Defaults to 0.05. */
  inlierRadius?: number;
};

/** Packs first intrinsics, second intrinsics and inlier radius for a caller-owned parameter view. */
export function getGPUDepthOdometryParameterValues(
  parameters: GPUDepthOdometryParameters
): Float32Array {
  const values = new Float32Array(DEPTH_ODOMETRY_PARAMETER_COUNT);
  for (const [frameIndex, frame] of (['first', 'second'] as const).entries()) {
    const keys = ['focalLengthX', 'focalLengthY', 'principalPointX', 'principalPointY'] as const;
    for (const [component, name] of keys.entries()) {
      const value = parameters[frame]?.[name];
      validateFiniteNumber(
        DEPTH_ODOMETRY_ID,
        `${frame}.${name}`,
        value,
        component < 2
          ? Math.fround(DEPTH_ODOMETRY_MINIMUM_FOCAL_LENGTH)
          : -DEPTH_ODOMETRY_MAXIMUM_COORDINATE,
        DEPTH_ODOMETRY_MAXIMUM_COORDINATE
      );
      values[4 * frameIndex + component] = value;
    }
  }
  const inlierRadius = parameters.inlierRadius ?? 0.05;
  validateFiniteNumber(
    DEPTH_ODOMETRY_ID,
    'inlierRadius',
    inlierRadius,
    Math.fround(DEPTH_ODOMETRY_MINIMUM_INLIER_RADIUS),
    DEPTH_ODOMETRY_MAXIMUM_COORDINATE
  );
  values[8] = inlierRadius;
  return values;
}
