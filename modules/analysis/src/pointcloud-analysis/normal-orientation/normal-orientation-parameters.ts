// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Leave room for three float32 lanes per point in uint32 WGSL indexing. */
export const GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_POINT_COUNT = 0x3fffffff;

/** Keep padded dispatch indices and the reserved missing-edge word outside the slot range. */
export const GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_SLOT_COUNT = 0x7fffffff;

/** Thirty halvings suffice for the maximum point count in the signed forest. */
export const GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_ITERATIONS = 30;

/** Cap the automatic pair grid at 1,048,576 edge words (4 MiB of edge scratch). */
export const GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_AUTOMATIC_POINT_COUNT = 1024;

/** Bounds the exact sum of three squared differences below 2^126. */
export const NORMAL_ORIENTATION_MAXIMUM_ABSOLUTE_COORDINATE = 2 ** 61;
const MINIMUM_NONZERO_RADIUS = 2 ** -62;
const MAXIMUM_FINITE_RADIUS = 2 ** 63;

/** One float32 row containing the inclusive radius, in position units. */
export const GPU_POINT_CLOUD_NORMAL_ORIENTATION_PARAMETER_LENGTH = 1;

export type GPUPointCloudNormalOrientationSettings = {
  /** Automatic-forest edge cutoff. Accepts zero, [2^-62, 2^63], or +Infinity (the default). */
  radius?: number;
};

/** Packs the automatic radius for a caller-owned GPUParameterBuffer. */
export function getGPUPointCloudNormalOrientationParameterValues(
  settings: GPUPointCloudNormalOrientationSettings = {}
): Float32Array {
  const {radius = Infinity} = settings;
  validateRequirement(
    'gpu-pointcloud-normal-orientation',
    radius === 0 ||
      radius === Infinity ||
      (typeof radius === 'number' &&
        radius >= MINIMUM_NONZERO_RADIUS &&
        radius <= MAXIMUM_FINITE_RADIUS),
    'radius must be zero, in [2^-62, 2^63], or +Infinity'
  );
  return Float32Array.of(radius);
}

/** Decode the optional per-frame radius once. NONE is reserved for invalid parameter data. */
export const NORMAL_ORIENTATION_RADIUS_WGSL = /* wgsl */ `
fn getRadiusWord() -> u32 {
  let radiusBits = parameters[parametersOffset];
  if ((radiusBits & LOW_BITS) == 0u) { return 0u; }
  if (radiusBits == 0x7f800000u) { return radiusBits; }
  if (radiusBits < bitcast<u32>(f32(${MINIMUM_NONZERO_RADIUS.toExponential()})) ||
      radiusBits > bitcast<u32>(f32(${MAXIMUM_FINITE_RADIUS.toExponential()}))) { return NONE; }
  return radiusBits;
}`;

export const NORMAL_ORIENTATION_STATUS_FIELDS = [
  'complete',
  'converged',
  'iterationCount',
  'iterationLimitReached',
  'candidateOverflow',
  'inputIncomplete'
] as const;

/** Number of pointer doublings needed before the first round can commit its signed links. */
export function getNormalOrientationDepth(pointCount: number): number {
  return Math.ceil(Math.log2(Math.max(1, pointCount)));
}
