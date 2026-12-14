// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Prepare caller-owned tile means; downsampling returns representative positions instead. */
export function computePointCloudVoxelMeans(
  positions: Float32Array,
  voxelSize: number,
  gridSize: readonly [number, number, number],
  origin: readonly [number, number, number] = [0, 0, 0]
): Float32Array {
  const identifier = 'computePointCloudVoxelMeans';
  validateRequirement(
    identifier,
    positions.length % 3 === 0,
    'positions must contain complete XYZ triples'
  );
  const cellSize = Math.fround(voxelSize);
  validateRequirement(
    identifier,
    cellSize > 0 && Number.isFinite(cellSize),
    'voxelSize must be positive and finite in float32'
  );
  const gridOrigin = [Math.fround(origin[0]), Math.fround(origin[1]), Math.fround(origin[2])];
  for (let axis = 0; axis < 3; axis++) {
    validateRequirement(
      identifier,
      Number.isSafeInteger(gridSize[axis]) && gridSize[axis] > 0,
      `gridSize[${axis}] must be a positive safe integer`
    );
    validateRequirement(
      identifier,
      Number.isFinite(gridOrigin[axis]),
      `origin[${axis}] must be finite in float32`
    );
  }
  const voxelCount = gridSize[0] * gridSize[1] * gridSize[2];
  validateRequirement(
    identifier,
    Number.isSafeInteger(voxelCount) && voxelCount < 0xffffffff,
    'gridSize total cell count must be a safe integer below 4294967295'
  );
  const means = new Float64Array(voxelCount * 3);
  const counts = new Uint32Array(voxelCount);
  // Round both subtraction and division as in the GPU grid calculation.
  const cellIndex = (value: number, offset: number) =>
    Math.floor(Math.fround(Math.fround(value - offset) / cellSize));
  const [width, height, depth] = gridSize;
  for (let offset = 0; offset < positions.length; offset += 3) {
    const column = cellIndex(positions[offset], gridOrigin[0]);
    const row = cellIndex(positions[offset + 1], gridOrigin[1]);
    const layer = cellIndex(positions[offset + 2], gridOrigin[2]);
    if (!(column >= 0 && column < width && row >= 0 && row < height && layer >= 0 && layer < depth))
      continue;
    const voxel = (layer * height + row) * width + column;
    const count = ++counts[voxel];
    for (let axis = 0; axis < 3; axis++)
      means[voxel * 3 + axis] += (positions[offset + axis] - means[voxel * 3 + axis]) / count;
  }
  return new Float32Array(means);
}
