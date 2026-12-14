// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Matches the splat voxel grid axis limit and keeps half-integer cell centers exact. */
export const GPU_VOLUME_VOXELIZATION_MAXIMUM_AXIS_CELLS = 8192;
/** Combined byte limit for the caller's packed occupancy and dense density volumes. */
export const GPU_VOLUME_VOXELIZATION_MAXIMUM_VOLUME_BYTES = 32 * 1024 * 1024;
/** Bounds per-feature footprint passes and their sort and scan declarations. */
export const GPU_VOLUME_VOXELIZATION_MAXIMUM_FEATURES = 32;
/** Bounds individual geometry planes, temporary bindings and invalid-row counts. */
export const GPU_VOLUME_VOXELIZATION_MAXIMUM_GEOMETRY_ROWS = 1024 * 1024;
/** Bounds transient sort storage and per-frame raster crossing work, per footprint. */
export const GPU_VOLUME_VOXELIZATION_MAXIMUM_CROSSINGS = 1024 * 1024;
/** Caps the number of triangle-box or triangle-column candidates visited in one submission. */
export const GPU_VOLUME_VOXELIZATION_MAXIMUM_CANDIDATES = 32 * 1024 * 1024;
/** Tile-local coordinate bound, in voxel units, for float32 geometry predicates. */
export const GPU_VOLUME_VOXELIZATION_MAXIMUM_LOCAL_COORDINATE = 2 ** 20;

export type GPUVolumeVoxelizationPlacement = {
  /** Minimum corner of cell (0, 0, 0), in local Cartesian coordinates. */
  origin: readonly [number, number, number];
  /** Cubic voxel edge length in the same units as the input positions. */
  voxelSize: number;
};

export type GPUVolumeVoxelizationGrid = {
  /** Cell counts along x, y and z. */
  dimensions: readonly [number, number, number];
  /** Four float32 words from getGPUVolumeVoxelizationParameterValues. */
  parameters: GraphDataView<'float32'>;
};

/** Packs [originX, originY, originZ, voxelSize] for a caller-owned GPUParameterBuffer. */
export function getGPUVolumeVoxelizationParameterValues(
  placement: GPUVolumeVoxelizationPlacement
): Float32Array {
  const id = 'getGPUVolumeVoxelizationParameterValues';
  validateRequirement(id, placement != null, 'placement must be given');
  const {origin, voxelSize} = placement;
  validateRequirement(id, origin?.length === 3, 'origin must have exactly 3 coordinates');
  const coordinates = [origin[0], origin[1], origin[2]];
  for (const [axis, coordinate] of coordinates.entries()) {
    validateFiniteNumber(id, `origin[${axis}]`, coordinate);
  }
  // Subnormals may be flushed to zero in WGSL.
  validateFiniteNumber(id, 'voxelSize', voxelSize, 2 ** -126);
  return new Float32Array([...coordinates, voxelSize]);
}
