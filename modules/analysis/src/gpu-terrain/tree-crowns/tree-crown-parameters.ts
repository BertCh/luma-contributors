// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const TREE_CROWNS_ID = 'pointcloud-tree-crowns';

/** The recipe inherits the reference FIFO watershed heap's 16,384-cell limit. */
export const GPU_POINT_CLOUD_TREE_CROWNS_MAXIMUM_CELL_COUNT = 16384;

/** Number of float32 values in the recipe's per-submission parameter view. */
export const GPU_POINT_CLOUD_TREE_CROWNS_PARAMETER_LENGTH = 3;

export const TREE_CROWN_PARAMETER_INDEX = {minimumHeight: 0, radius: 1, minimumDrop: 2} as const;
/** Internal uint32 plane. Surfaces reads the leading class word through a one-row view. */
export const CROWN_POINT_PARAMETER_INDEX = {groundClass: 0, minimumHeightBits: 1} as const;
export const CROWN_POINT_PARAMETER_LENGTH = 2;

export type GPUPointCloudTreeCrownsSettings = {
  /** Inclusive raw canopy and point height cutoff in metres. Defaults to 2. */
  minimumHeight?: number;
  /** Positive summit search radius in metres. */
  radius: number;
  /** Minimum drop on the summit disc's boundary ring, in metres. Defaults to zero. */
  minimumDrop?: number;
};

/** Packs [minimumHeight, radius, minimumDrop]. Upload to the recipe's parameters view. */
export function getGPUPointCloudTreeCrownsParameterValues(
  settings: GPUPointCloudTreeCrownsSettings
): Float32Array {
  const {minimumHeight = 2, radius, minimumDrop = 0} = settings;
  for (const [name, value] of [
    ['minimumHeight', minimumHeight],
    ['radius', radius],
    ['minimumDrop', minimumDrop]
  ] as const) {
    validateFiniteNumber(TREE_CROWNS_ID, name, value, 0);
    if (name !== 'minimumDrop') {
      validateRequirement(
        TREE_CROWNS_ID,
        Math.fround(value) > 0,
        `${name} must be positive in float32`
      );
    }
  }
  return Float32Array.of(minimumHeight, radius, minimumDrop);
}
