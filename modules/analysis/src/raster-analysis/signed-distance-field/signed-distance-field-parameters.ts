// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  resolveGPURasterContext,
  type GPURasterContextOptions
} from '../../analysis-core/contracts/raster-grid';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement,
  validateStatusFields
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateParameterTarget} from '../raster-band-utils';

/** Number of float32 words in the signed-distance parameters. */
export const GPU_SIGNED_DISTANCE_FIELD_PARAMETER_LENGTH = 8;

/** Keeps each dense float32 or uint32 output binding at or below 16 MiB. */
export const GPU_SIGNED_DISTANCE_FIELD_MAXIMUM_CELL_COUNT = 2 ** 22;

/** Caps the complete binary edge hierarchy at 17 levels. */
export const GPU_SIGNED_DISTANCE_FIELD_MAXIMUM_VERTEX_COUNT = 2 ** 16;

/** Keeps pairwise coordinate differences and products within the normal float32 upper range. */
export const GPU_SIGNED_DISTANCE_FIELD_MAXIMUM_COORDINATE = 2 ** 60;

// WGSL arithmetic can flush subnormal float32 values to zero.
const MINIMUM_NORMAL_FLOAT32 = 2 ** -126;

export type GPUSignedDistanceFieldSettings = Omit<GPURasterContextOptions, 'grid'> & {
  /** Distance clamp in grid units. Accepts zero, a positive normal float32, or Infinity (default). */
  maximumDistance?: number;
};

/**
 * Packs `[originX, originY, columnX, rowX, columnY, rowY, determinant, maximumDistance]`
 * for the signed-distance field. Origins are relative to `localOrigin`, subtracted in
 * float64 before packing. Grid size and pixel interpretation must match the contributor.
 * Uniform ground scaling gives Euclidean distance in grid units for any supported affine.
 * Word 6 records the determinant for inspection. Replay checks the packed axes directly.
 */
export function getGPUSignedDistanceFieldParameterValues(
  settings: GPUSignedDistanceFieldSettings,
  grid: GPURasterContextOptions['grid'],
  target: Float32Array = new Float32Array(GPU_SIGNED_DISTANCE_FIELD_PARAMETER_LENGTH)
): Float32Array {
  const id = 'signed-distance-field';
  validateParameterTarget(id, target, GPU_SIGNED_DISTANCE_FIELD_PARAMETER_LENGTH);
  const {parameterValues} = resolveSignedDistanceFieldRasterContext(id, grid, settings);
  const maximumDistance = settings.maximumDistance ?? Infinity;
  const packedDistance = typeof maximumDistance === 'number' ? Math.fround(maximumDistance) : NaN;
  validateRequirement(
    id,
    maximumDistance === Infinity ||
      maximumDistance === 0 ||
      (packedDistance >= MINIMUM_NORMAL_FLOAT32 && Number.isFinite(packedDistance)),
    'maximumDistance must be zero, a positive normal float32, or Infinity'
  );
  parameterValues[7] = packedDistance;
  target.set(parameterValues);
  return target;
}

/** @internal */
export function resolveSignedDistanceFieldRasterContext(
  id: string,
  grid: GPURasterContextOptions['grid'],
  settings: GPUSignedDistanceFieldSettings
) {
  validateRequirement(
    id,
    (settings.cellSizeMode ?? 'uniform') === 'uniform',
    'cellSizeMode must be uniform'
  );
  const raster = resolveGPURasterContext(id, {
    grid,
    cellSizeMode: 'uniform',
    localOrigin: settings.localOrigin
  });
  validateCapacity(
    id,
    'grid cells',
    raster.cellCount,
    1,
    GPU_SIGNED_DISTANCE_FIELD_MAXIMUM_CELL_COUNT
  );
  const [originX, originY, columnX, rowX, columnY, rowY] = raster.parameterValues;
  validateRequirement(
    id,
    raster.parameterValues
      .subarray(0, 6)
      .every(value => value === 0 || Math.abs(value) >= MINIMUM_NORMAL_FLOAT32),
    'grid.affine relative to localOrigin must use normal float32 coefficients or zero'
  );
  const pixelShift = grid.pixelInterpretation === 'area' ? 0.5 : 0;
  for (const column of [pixelShift, grid.width - 1 + pixelShift]) {
    for (const row of [pixelShift, grid.height - 1 + pixelShift]) {
      validateRequirement(
        id,
        Math.abs(sumCornerCoordinate(originX, column * columnX, row * rowX)) <=
          GPU_SIGNED_DISTANCE_FIELD_MAXIMUM_COORDINATE &&
          Math.abs(sumCornerCoordinate(originY, column * columnY, row * rowY)) <=
            GPU_SIGNED_DISTANCE_FIELD_MAXIMUM_COORDINATE,
        `grid sample coordinates relative to localOrigin must be within ±${GPU_SIGNED_DISTANCE_FIELD_MAXIMUM_COORDINATE}`
      );
    }
  }
  return raster;
}

// The products of packed axes and pixel coordinates are exact in float64. Add the largest
// terms first so opposing terms can cancel before the smaller term is added.
function sumCornerCoordinate(origin: number, column: number, row: number): number {
  const [first, second, third] = [origin, column, row].sort(
    (left, right) => Math.abs(right) - Math.abs(left)
  );
  return first + second + third;
}

/** Validates requested status words without evaluating unsupported getters. @internal */
export function captureSignedDistanceFieldStatus<Value>(id: string, status: {complete: Value}) {
  const requirement = 'output.status supports only complete';
  validateRequirement(id, status !== null && typeof status === 'object', requirement);
  validateStatusFields(id, status, ['complete'], () => requirement);
  return captureConstructionFields(status, ['complete']);
}
