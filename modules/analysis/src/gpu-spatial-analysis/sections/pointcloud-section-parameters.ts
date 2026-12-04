// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateFiniteNumber} from '../../analysis-core/kernels/gpu-contributor-utils';

export const POINT_CLOUD_SECTION_ID = 'pointcloud-section';

/** Number of float32 words in the section's per-frame parameter view. */
export const GPU_POINT_CLOUD_SECTION_PARAMETER_LENGTH = 1;

// With at most 4095 segments and 2^20 points, even an all-candidate frame fits a uint32 count.
export const GPU_POINT_CLOUD_SECTION_MAXIMUM_POINT_COUNT = 2 ** 20;
export const GPU_POINT_CLOUD_SECTION_MAXIMUM_VERTEX_COUNT = 4096;
// Each candidate stores two rows and the source XY in a single 128 MiB binding.
export const GPU_POINT_CLOUD_SECTION_MAXIMUM_CANDIDATE_CAPACITY = 2 ** 23;
// The degree-six exact comparison of distances fits in the shared 1152-bit integer at this scale.
export const POINT_CLOUD_SECTION_MAXIMUM_COORDINATE = 2 ** 40;
// A normal squared length is needed by the shared float32 chainage prefix, even with flush-to-zero.
export const POINT_CLOUD_SECTION_MINIMUM_SEGMENT_STEP = 2 ** -63;
// Larger than the diagonal of the supported XY square, while keeping radius arithmetic finite.
export const GPU_POINT_CLOUD_SECTION_MAXIMUM_HALF_WIDTH = 2 ** 62;

/** Settings encoded in the per-frame parameters view. */
export type GPUPointCloudSectionSettings = {
  /** Inclusive horizontal distance from the finite alignment, in native position units. */
  halfWidth: number;
};

/** Packs the one-word `[halfWidth]` layout for a float32 GPUParameterBuffer. */
export function getGPUPointCloudSectionParameterValues(
  settings: GPUPointCloudSectionSettings
): Float32Array {
  const {halfWidth} = settings;
  validateFiniteNumber(
    POINT_CLOUD_SECTION_ID,
    'halfWidth',
    halfWidth,
    0,
    GPU_POINT_CLOUD_SECTION_MAXIMUM_HALF_WIDTH
  );
  return Float32Array.of(halfWidth);
}
