// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateFiniteNumber} from '@luma-contributors/analysis/analysis-core';

export const GPU_WINDING_NUMBER_DEFAULT_THRESHOLD = 0.5;
/** A fixed maximum number of angle evaluations per query in each dispatch. */
export const GPU_WINDING_NUMBER_TILE_SIZE = 64;
/** Bounds the number of ordered dispatches in the exhaustive computation. */
export const GPU_WINDING_NUMBER_MAXIMUM_TILE_BUDGET = 256;
/** Default work per query is at most 4,096 angle evaluations. */
export const GPU_WINDING_NUMBER_DEFAULT_TILE_BUDGET = 64;
/** Caps the mesh triangle count or the packed ring edge count. */
export const GPU_WINDING_NUMBER_MAXIMUM_PRIMITIVE_COUNT =
  GPU_WINDING_NUMBER_TILE_SIZE * GPU_WINDING_NUMBER_MAXIMUM_TILE_BUDGET;
/** Caps accumulation storage and independent query threads per dispatch. */
export const GPU_WINDING_NUMBER_MAXIMUM_QUERY_COUNT = 65_536;
/** Caps the resident indexed mesh positions and their storage binding. */
export const GPU_WINDING_NUMBER_MAXIMUM_MESH_POSITION_COUNT = 1_048_576;

/** Packs one signed winding threshold for a caller-owned float32 GPUParameterBuffer. */
export function getGPUWindingNumberParameterValues(
  threshold: number = GPU_WINDING_NUMBER_DEFAULT_THRESHOLD,
  id: string = 'winding-number'
): Float32Array {
  validateFiniteNumber(id, 'threshold', threshold);
  return new Float32Array([threshold]);
}
