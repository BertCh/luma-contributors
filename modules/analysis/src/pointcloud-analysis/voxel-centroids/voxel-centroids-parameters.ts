// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Packed float32 parameter words: origin X/Y/Z and voxel size. */
export const GPU_POINT_CLOUD_VOXEL_CENTROIDS_PARAMETER_LENGTH = 4;

export const POINT_CLOUD_VOXEL_CENTROIDS_ID = 'gpu-pointcloud-voxel-centroids';

// GPU float32 arithmetic may flush a subnormal divisor to zero.
const MINIMUM_NORMAL_FLOAT32 = 2 ** -126;

export type GPUPointCloudVoxelCentroidsSettings = {
  /** Local coordinate of the minimum corner of voxel [0, 0, 0]. Defaults to [0, 0, 0]. */
  origin?: readonly [number, number, number];
  /** Common voxel edge length, in the same units as positions. */
  voxelSize: number;
};

/** Pack grid parameters for a caller-owned float32 GPUParameterBuffer. */
export function getGPUPointCloudVoxelCentroidsParameterValues(
  inputSettings: GPUPointCloudVoxelCentroidsSettings
): Float32Array {
  const settings = captureConstructionFields(inputSettings, ['origin', 'voxelSize']);
  const origin = settings.origin === undefined ? [0, 0, 0] : settings.origin;
  validateRequirement(
    POINT_CLOUD_VOXEL_CENTROIDS_ID,
    Array.isArray(origin) && origin.length === 3,
    'origin must have exactly three coordinates'
  );
  const packedOrigin = [origin[0], origin[1], origin[2]].map(value =>
    typeof value === 'number' ? Math.fround(value) : NaN
  );
  validateRequirement(
    POINT_CLOUD_VOXEL_CENTROIDS_ID,
    packedOrigin.every(Number.isFinite),
    'origin coordinates must be finite in float32'
  );
  const voxelSize = typeof settings.voxelSize === 'number' ? Math.fround(settings.voxelSize) : NaN;
  validateRequirement(
    POINT_CLOUD_VOXEL_CENTROIDS_ID,
    Number.isFinite(voxelSize) && voxelSize >= MINIMUM_NORMAL_FLOAT32,
    'voxelSize must be a positive normal finite float32'
  );
  return Float32Array.of(...packedOrigin, voxelSize);
}
