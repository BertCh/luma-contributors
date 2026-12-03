// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {resolveGPURasterContext} from '../../analysis-core/contracts/raster-grid';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const GPU_POINT_CLOUD_GROUND_HEIGHT_ID = 'gpu-pointcloud-ground-height';

/** Local origin (2), forward axes (4), inverse axes (4), scale, offset and raw nodata. */
export const GPU_POINT_CLOUD_GEOID_PARAMETER_LENGTH = 13;

/** Numeric metadata to upload with each frame's geoid affine. */
export type GPUPointCloudGeoidCalibration = Pick<
  GPURasterBufferBand<'float32'>,
  'scale' | 'offset' | 'noDataValue'
>;

// Keeps sample-center indices and the half-pixel offset exactly addressable in float32.
const MAXIMUM_GEOID_AXIS_LENGTH = 1 << 23;

export function validatePointCloudGeoidGrid(id: string, grid: GPURasterMetadata): number {
  validateCapacity(id, 'geoid.grid.width', grid.width, 1, MAXIMUM_GEOID_AXIS_LENGTH);
  validateCapacity(id, 'geoid.grid.height', grid.height, 1, MAXIMUM_GEOID_AXIS_LENGTH);
  // The shared raster sampler flattens row * width + column in signed arithmetic.
  validateCapacity(id, 'geoid.grid cell count', grid.width * grid.height, 1, 0x7fffffff);
  return grid.width * grid.height;
}

/**
 * Packs the geoid affine for GPUPointCloudGroundHeight. Supply sampling coordinates relative to
 * localOrigin in the grid's CRS. Pass the band as calibration to use its scale, offset and nodata
 * values. Defaults are 1, 0 and no numeric sentinel. Repack for any changes to these values or the
 * affine or origin. Keep the shape and pixel interpretation fixed.
 */
export function getGPUPointCloudGeoidParameterValues(
  grid: GPURasterMetadata,
  localOrigin?: readonly [number, number],
  calibration?: GPUPointCloudGeoidCalibration
): Float32Array {
  const id = GPU_POINT_CLOUD_GROUND_HEIGHT_ID;
  validatePointCloudGeoidGrid(id, grid);
  return packPointCloudGeoidParameters(id, grid, localOrigin, calibration);
}

/** Validates and packs parameters after the grid dimensions have been checked. @internal */
export function packPointCloudGeoidParameters(
  id: string,
  grid: GPURasterMetadata,
  localOrigin?: readonly [number, number],
  calibration: GPUPointCloudGeoidCalibration = {}
): Float32Array {
  const {scale = 1, offset = 0, noDataValue} = calibration;
  validateFiniteNumber(id, 'geoid.band.scale', scale);
  validateFiniteNumber(id, 'geoid.band.offset', offset);
  if (noDataValue !== undefined) validateFiniteNumber(id, 'geoid.band.noDataValue', noDataValue);
  const {parameterValues} = resolveGPURasterContext(`${id} geoid`, {grid, localOrigin});
  const [originX, originY, columnX, rowX, columnY, rowY] = parameterValues;
  const determinant = columnX * rowY - rowX * columnY;
  const values = Float32Array.of(
    originX,
    originY,
    columnX,
    rowX,
    columnY,
    rowY,
    rowY / determinant,
    -rowX / determinant,
    -columnY / determinant,
    columnX / determinant,
    scale,
    offset,
    noDataValue ?? NaN
  );
  const inverseDeterminant = values[6] * values[9] - values[7] * values[8];
  validateRequirement(
    id,
    values.subarray(6, 10).every(Number.isFinite) && inverseDeterminant !== 0,
    'geoid.grid.affine must have a finite invertible float32 inverse'
  );
  return values;
}
