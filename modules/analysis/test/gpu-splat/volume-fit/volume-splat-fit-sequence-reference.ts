// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  evaluateGaussianSum,
  getReferenceVoxelCentre,
  type ReferenceGaussian,
  type ReferenceVolume
} from './volume-splat-fit-reference';

type Point = ReferenceGaussian['centre'];

function getSceneVoxelCentre(
  voxel: number,
  dimensions: ReferenceVolume['dimensions'],
  origin: Point,
  cellSize: number
): Point {
  const [column, row, layer] = getReferenceVoxelCentre(voxel, dimensions);
  return [
    origin[0] + cellSize * column,
    origin[1] + cellSize * row,
    origin[2] + cellSize * layer
  ];
}

export function sampleAnalyticVolume(
  dimensions: ReferenceVolume['dimensions'],
  gaussians: readonly ReferenceGaussian[],
  origin: Point,
  cellSize: number
): Float32Array {
  return Float32Array.from({length: dimensions[0] * dimensions[1] * dimensions[2]}, (_, voxel) =>
    evaluateGaussianSum(getSceneVoxelCentre(voxel, dimensions, origin, cellSize), gaussians)
  );
}

/** Float64 residuals summed directly over voxels, independently of tile reduction. */
export function measureFrameError(
  {dimensions, values, validity}: ReferenceVolume,
  gaussians: readonly ReferenceGaussian[],
  origin: Point = [0, 0, 0],
  cellSize = 1
) {
  let peak = 0;
  let maximumAbsoluteError = 0;
  let sumOfSquares = 0;
  let validCount = 0;
  for (const [voxel, observed] of values.entries()) {
    if (
      validity?.[voxel] === 0 ||
      (observed !== 0 && !(observed >= 2 ** -126 && observed <= Math.fround(1e30)))
    ) {
      continue;
    }
    const predicted = evaluateGaussianSum(
      getSceneVoxelCentre(voxel, dimensions, origin, cellSize),
      gaussians
    );
    const error = Math.abs(observed - predicted);
    validCount++;
    peak = Math.max(peak, observed);
    maximumAbsoluteError = Math.max(maximumAbsoluteError, error);
    sumOfSquares += error ** 2;
  }
  const rootMeanSquaredError = Math.sqrt(sumOfSquares / validCount);
  return {
    maximumAbsoluteError: validCount === 0 ? NaN : maximumAbsoluteError,
    rootMeanSquaredError,
    peakSignalToNoiseRatio:
      rootMeanSquaredError === 0 ? Infinity : 20 * Math.log10(peak / rootMeanSquaredError),
    validCount
  };
}
