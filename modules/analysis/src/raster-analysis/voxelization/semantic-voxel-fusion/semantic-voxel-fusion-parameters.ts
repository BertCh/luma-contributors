// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../../../analysis-core/kernels/gpu-contributor-utils';

export const SEMANTIC_VOXEL_FUSION_ID = 'semantic-voxel-fusion';

/** One float32 reset word in the optional frame settings view. */
export const GPU_SEMANTIC_VOXEL_FUSION_PARAMETER_LENGTH = 1;
/** Bounds the per-pixel vector loops while accommodating common embedding widths. */
export const GPU_SEMANTIC_VOXEL_FUSION_MAXIMUM_FEATURE_COUNT = 1024;
/** Bounds per-frame point scratch and the number of terms in each fixed-point sum. */
export const GPU_SEMANTIC_VOXEL_FUSION_MAXIMUM_PIXEL_COUNT = 2 ** 22;
/** Bounds each dense matrix and the fixed-point accumulation binding. */
export const GPU_SEMANTIC_VOXEL_FUSION_MAXIMUM_BINDING_BYTES = 32 * 1024 * 1024;
/** Positive weight floor, leaving enough precision for the shared fixed-point accumulator. */
export const GPU_SEMANTIC_VOXEL_FUSION_MINIMUM_WEIGHT = 2 ** -16;
/** Bounds the per-frame weight sum and the magnitude of weighted components. */
export const GPU_SEMANTIC_VOXEL_FUSION_MAXIMUM_WEIGHT = 2 ** 16;
/** Bounds weighted products and convex combinations of signed feature components. */
export const GPU_SEMANTIC_VOXEL_FUSION_MAXIMUM_ABSOLUTE_FEATURE = 2 ** 16;

export type GPUSemanticVoxelFusionSettings = {
  /** Start a new semantic volume on this submission, if global inputs pass. Defaults to false. */
  reset?: boolean;
};

/** Packs one float32 reset word for a caller-owned GPUParameterBuffer. */
export function getGPUSemanticVoxelFusionParameterValues(
  settings: GPUSemanticVoxelFusionSettings = {}
): Float32Array {
  const reset = settings.reset;
  validateRequirement(
    SEMANTIC_VOXEL_FUSION_ID,
    reset === undefined || typeof reset === 'boolean',
    'reset must be a boolean'
  );
  return new Float32Array([reset ? 1 : 0]);
}
