// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateFiniteNumber,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';

export const POINT_CLOUD_SINKHORN_ID = 'point-cloud-sinkhorn';
export const POINT_CLOUD_SINKHORN_OPERATION = 'GPUPointCloudSinkhorn';

/** Caps stream length at 16 tiles per workgroup and bounds total pair work. */
export const GPU_POINT_CLOUD_SINKHORN_MAXIMUM_POINT_COUNT = 16384;
/** Caps the number of graph nodes emitted for a solve. */
export const GPU_POINT_CLOUD_SINKHORN_MAXIMUM_ITERATIONS = 1000;
/** Default number of complete row/column sweeps. */
export const GPU_POINT_CLOUD_SINKHORN_DEFAULT_MAXIMUM_ITERATIONS = 100;
/** Packed float32 rows: `[epsilon, tolerance, inverseEpsilon, 0]`. */
export const GPU_POINT_CLOUD_SINKHORN_PARAMETER_LENGTH = 4;
/** Default L1 tolerance for each marginal. */
export const GPU_POINT_CLOUD_SINKHORN_DEFAULT_TOLERANCE = 1e-4;

// Keep epsilon and its rounded reciprocal normal on devices that flush subnormals.
export const POINT_CLOUD_SINKHORN_MINIMUM_NORMAL = 2 ** -126;
export const POINT_CLOUD_SINKHORN_MAXIMUM_EPSILON = 2 ** 126;
// With two axes, C <= 2^99 and the unnormalized weighted tile cost sum stays below 2^114.
export const POINT_CLOUD_SINKHORN_MAXIMUM_COORDINATE = 2 ** 48;
// Nonzero differences must square to a normal float32 on every WebGPU device.
export const POINT_CLOUD_SINKHORN_MINIMUM_DISPLACEMENT = 2 ** -63;
// Caps cancellation in the float32 duals and guards the scaled-cost multiplication.
export const POINT_CLOUD_SINKHORN_MAXIMUM_SCALED_COST = 16384;

/** Finite log-mass value used for an exact zero input mass. */
export const GPU_POINT_CLOUD_SINKHORN_MASKED_LOG_MASS = Math.fround(-1e30);

/** Per-frame settings for the balanced point-cloud solve. */
export type GPUPointCloudSinkhornSettings = {
  /** Float32 regularization in [2^-126, 2^126], in squared position units. */
  epsilon: number;
  /** Absolute L1 tolerance for each marginal, in (0, 2] as a normal float32. Defaults to 1e-4. */
  tolerance?: number;
};

/** Packs a caller-owned float32 parameter view, such as a `GPUParameterBuffer`. */
export function getGPUPointCloudSinkhornParameterValues(
  settings: GPUPointCloudSinkhornSettings,
  destination = new Float32Array(GPU_POINT_CLOUD_SINKHORN_PARAMETER_LENGTH)
): Float32Array {
  const epsilon = settings.epsilon;
  const tolerance = settings.tolerance ?? GPU_POINT_CLOUD_SINKHORN_DEFAULT_TOLERANCE;
  validateFiniteNumber(
    POINT_CLOUD_SINKHORN_ID,
    'epsilon',
    epsilon,
    POINT_CLOUD_SINKHORN_MINIMUM_NORMAL,
    POINT_CLOUD_SINKHORN_MAXIMUM_EPSILON
  );
  validateFiniteNumber(
    POINT_CLOUD_SINKHORN_ID,
    'tolerance',
    tolerance,
    POINT_CLOUD_SINKHORN_MINIMUM_NORMAL,
    2
  );
  validateRequirement(
    POINT_CLOUD_SINKHORN_ID,
    destination.length >= GPU_POINT_CLOUD_SINKHORN_PARAMETER_LENGTH,
    `destination must hold at least ${GPU_POINT_CLOUD_SINKHORN_PARAMETER_LENGTH} float32 rows`
  );
  destination[0] = epsilon;
  destination[1] = tolerance;
  destination[2] = Math.fround(1 / Math.fround(epsilon));
  destination[3] = 0;
  return destination;
}
