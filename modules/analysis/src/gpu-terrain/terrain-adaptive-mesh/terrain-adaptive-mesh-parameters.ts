// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const TERRAIN_ADAPTIVE_MESH_STATUS_WORDS = [
  'count',
  'requiredCount',
  'vertexCount',
  'requiredVertexCount',
  'overflow',
  'complete',
  'validity',
  'approximation',
  'invalidCount',
  'iterationCount'
] as const;

export const TERRAIN_ADAPTIVE_MESH_OPERATION = 'GPUTerrainAdaptiveMesh';
/** Limits the binary triangle hierarchy to 20 split levels and a 16 MiB binding per scan plane. */
export const TERRAIN_ADAPTIVE_MESH_MAXIMUM_SPLIT_LEVELS = 20;
export const GPU_TERRAIN_ADAPTIVE_MESH_MAXIMUM_GRID_SIZE =
  2 ** (TERRAIN_ADAPTIVE_MESH_MAXIMUM_SPLIT_LEVELS / 2) + 1;
/** Six binary64 raster affine coefficients (two words each) followed by the vertical tolerance. */
export const GPU_TERRAIN_ADAPTIVE_MESH_PARAMETER_LENGTH = 13;
export const TERRAIN_ADAPTIVE_MESH_TOLERANCE_INDEX = GPU_TERRAIN_ADAPTIVE_MESH_PARAMETER_LENGTH - 1;
export const TERRAIN_ADAPTIVE_MESH_MAXIMUM_FLOAT32 = 3.4028234663852886e38;
// Leaves headroom for two products, translation, and all sample positions at the maximum grid size.
export const TERRAIN_ADAPTIVE_MESH_MAXIMUM_AFFINE_COEFFICIENT = Math.fround(1e30);
// Each axis is normalized independently before checking the determinant.
export const TERRAIN_ADAPTIVE_MESH_MINIMUM_NORMALIZED_DETERMINANT = 2 ** -20;
export const TERRAIN_ADAPTIVE_MESH_MINIMUM_NORMAL = 2 ** -126;

/** Validates grid topology and captures the original affine coefficients. */
export function getTerrainAdaptiveMeshAffine(id: string, grid: GPURasterMetadata): number[] {
  validateRequirement(id, grid != null, 'grid must supply raster metadata');
  const sourceAffine = grid.affine;
  validateRequirement(
    id,
    Array.isArray(sourceAffine) && sourceAffine.length === 6,
    'grid affine must be six finite values'
  );
  const coefficients = Array.from({length: 6}, (_, index) => sourceAffine[index]);
  validateRequirement(
    id,
    coefficients.every(Number.isFinite),
    'grid affine must be six finite values'
  );
  const maximum = GPU_TERRAIN_ADAPTIVE_MESH_MAXIMUM_GRID_SIZE;
  validateCapacity(id, 'grid.width', grid.width, 2, maximum);
  validateCapacity(id, 'grid.height', grid.height, 2, maximum);
  validateRequirement(
    id,
    grid.width === grid.height && Number.isInteger(Math.log2(grid.width - 1)),
    `grid.width and grid.height must be equal and of the form 2^k + 1 (2 to ${maximum})`
  );
  validateRequirement(
    id,
    grid.pixelInterpretation === 'area' || grid.pixelInterpretation === 'point',
    'grid.pixelInterpretation must be area or point'
  );
  coefficients.forEach((value, index) =>
    validateFiniteNumber(
      id,
      `grid.affine[${index}]`,
      value,
      -TERRAIN_ADAPTIVE_MESH_MAXIMUM_AFFINE_COEFFICIENT,
      TERRAIN_ADAPTIVE_MESH_MAXIMUM_AFFINE_COEFFICIENT
    )
  );
  const [columnX, rowX, , columnY, rowY] = coefficients;
  const columnScale = Math.max(Math.abs(columnX), Math.abs(columnY));
  const rowScale = Math.max(Math.abs(rowX), Math.abs(rowY));
  const determinant =
    (columnX / columnScale) * (rowY / rowScale) - (columnY / columnScale) * (rowX / rowScale);
  validateRequirement(
    id,
    Math.fround(columnScale) >= TERRAIN_ADAPTIVE_MESH_MINIMUM_NORMAL &&
      Math.fround(rowScale) >= TERRAIN_ADAPTIVE_MESH_MINIMUM_NORMAL &&
      Math.abs(determinant) >= TERRAIN_ADAPTIVE_MESH_MINIMUM_NORMALIZED_DETERMINANT,
    `grid.affine must have normal float32 axes and absolute normalized determinant at least ${TERRAIN_ADAPTIVE_MESH_MINIMUM_NORMALIZED_DETERMINANT}`
  );
  return coefficients;
}

/** The graph and packer use the same low-word-first binary64 encoding. */
export function getTerrainAdaptiveMeshAffineWords(affine: readonly number[]): Uint32Array {
  const words = new Uint32Array(TERRAIN_ADAPTIVE_MESH_TOLERANCE_INDEX);
  const coefficient = new DataView(new ArrayBuffer(Float64Array.BYTES_PER_ELEMENT));
  affine.forEach((value, index) => {
    coefficient.setFloat64(0, value, true);
    words[2 * index] = coefficient.getUint32(0, true);
    words[2 * index + 1] = coefficient.getUint32(4, true);
  });
  return words;
}

/** Packs the declared grid affine and maxError (in elevation units) for GPUParameterBuffer. */
export function getGPUTerrainAdaptiveMeshParameterValues(
  grid: GPURasterMetadata,
  maxError: number
): Float32Array {
  const id = TERRAIN_ADAPTIVE_MESH_OPERATION;
  const values = new Float32Array(GPU_TERRAIN_ADAPTIVE_MESH_PARAMETER_LENGTH);
  const words = new Uint32Array(values.buffer);
  words.set(getTerrainAdaptiveMeshAffineWords(getTerrainAdaptiveMeshAffine(id, grid)));
  validateFiniteNumber(id, 'maxError', maxError, 0, TERRAIN_ADAPTIVE_MESH_MAXIMUM_FLOAT32);
  validateRequirement(id, maxError >= 0, 'maxError must be nonnegative');
  const toleranceIndex = TERRAIN_ADAPTIVE_MESH_TOLERANCE_INDEX;
  values[toleranceIndex] = maxError;
  // Round down so the decoded float32 tolerance never exceeds the requested number.
  if (values[toleranceIndex] > maxError) words[toleranceIndex] -= 1;
  return values;
}
