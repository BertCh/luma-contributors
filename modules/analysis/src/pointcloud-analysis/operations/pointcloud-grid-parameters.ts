// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  validateFiniteNumber,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Origin X/Y/Z and positive cell size; dimensions and row direction remain graph topology. */
export const GPU_POINT_CLOUD_GRID_PARAMETER_LENGTH = 4;

export type GPUPointCloudGridSettings = {
  /** Grid corner at the minimum coordinates in the local point-cloud frame, with omitted Z packed as zero. */
  origin: readonly [number, number] | readonly [number, number, number];
  /** Positive cell width along each grid axis, in local point-cloud coordinate units. */
  cellSize: number;
};

/** Pack a runtime local-grid affine for raster or 3D point-cloud contributors. */
export function getGPUPointCloudGridParameterValues(
  settings: GPUPointCloudGridSettings
): Float32Array {
  const identifier = 'gpu-pointcloud-grid';
  const inputOrigin = settings.origin;
  const cellSize = settings.cellSize;
  const length = Array.isArray(inputOrigin) ? inputOrigin.length : 0;
  const origin =
    (length === 2 || length === 3) &&
    Object.hasOwn(inputOrigin, 0) &&
    Object.hasOwn(inputOrigin, 1) &&
    (length === 2 || Object.hasOwn(inputOrigin, 2))
      ? Array.from({length}, (_, axis) => inputOrigin[axis])
      : undefined;
  validateRequirement(
    identifier,
    origin !== undefined,
    'origin must hold two or three populated coordinates'
  );
  origin.forEach((value, axis) => validateFiniteNumber(identifier, `origin[${axis}]`, value));
  validateFiniteNumber(identifier, 'cellSize', cellSize);
  validateRequirement(
    identifier,
    Math.fround(cellSize) > 0,
    'cellSize must be positive in float32'
  );
  return Float32Array.of(origin[0], origin[1], origin[2] ?? 0, cellSize);
}

/** Validate optional borrowed grid parameters once at contributor construction. */
export function validatePointCloudGridParameters(
  id: string,
  view?: GraphDataView<'float32'>
): void {
  if (!view) return;
  validateSinglePackedView(view, ['float32'], `${id} gridParameters`);
  validateViewLength(id, 'gridParameters', view, GPU_POINT_CLOUD_GRID_PARAMETER_LENGTH);
}
