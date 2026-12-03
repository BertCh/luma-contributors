// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  CONTOUR_PLACEMENT_LENGTH,
  getContourDeterminants,
  writeContourPlacement
} from '../isolines/contour-placement';
import {validateParameterTarget, validateRasterGrid} from '../raster-band-utils';

/** Word offset of the raw uint32 nodata class after the float32 cell area. @internal */
export const MASK_POLYGON_NODATA_WORD = CONTOUR_PLACEMENT_LENGTH + 1;

/** Length of the packed placement, cell area and nodata parameters. */
export const GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH = MASK_POLYGON_NODATA_WORD + 1;

export type GPURasterMaskPolygonsSettings = {
  /** Float64 origin subtracted from the affine before packing positions. Defaults to [0, 0]. */
  localOrigin?: readonly [number, number];
  /** Additional raw uint32 class to exclude. The reserved class 0xffffffff is always excluded. */
  noDataValue?: number;
};

const FLOAT32_MINIMUM_NORMAL = 2 ** -126;
const FLOAT32_ROUNDING_BOUND = 8 * 2 ** -24;

/** Packs the affine, square-CRS-unit cell area and raw uint32 nodata word for a GPUParameterBuffer. */
export function getGPURasterMaskPolygonsParameterValues(
  settings: GPURasterMaskPolygonsSettings,
  grid: GPURasterMetadata,
  destination: Float32Array = new Float32Array(GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH)
): Float32Array {
  const id = 'getGPURasterMaskPolygonsParameterValues';
  validateParameterTarget(id, destination, GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH);
  const {noDataValue = 0xffffffff} = settings;
  validateCapacity(id, 'noDataValue', noDataValue, 0);
  const cellCount = validateRasterGrid(id, grid);
  const {area, packedDeterminant} = validateMaskPolygonAffine(id, grid, cellCount);
  const packed = new Float32Array(GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH);
  writeContourPlacement(id, packed, 0, grid, settings.localOrigin);
  const [anchorX, anchorY, columnX, rowX, columnY, rowY] = packed;
  const columnDistance = Math.max(packed[6] + 0.5, grid.width - packed[6] + 0.5);
  const rowDistance = Math.max(packed[7] + 0.5, grid.height - packed[7] + 0.5);
  const maximumX =
    Math.abs(anchorX) + Math.abs(columnX) * columnDistance + Math.abs(rowX) * rowDistance;
  const maximumY =
    Math.abs(anchorY) + Math.abs(columnY) * columnDistance + Math.abs(rowY) * rowDistance;
  const errorX = maximumX * FLOAT32_ROUNDING_BOUND + 8 * FLOAT32_MINIMUM_NORMAL;
  const errorY = maximumY * FLOAT32_ROUNDING_BOUND + 8 * FLOAT32_MINIMUM_NORMAL;
  // Bound roundoff in lattice units. Every output edge stays in the same grid-edge corridor
  // even when its two endpoints are rounded independently. Leave room for near-corner turns.
  const columnError =
    (Math.abs(rowY) * errorX + Math.abs(rowX) * errorY) / Math.abs(packedDeterminant);
  const rowError =
    (Math.abs(columnY) * errorX + Math.abs(columnX) * errorY) / Math.abs(packedDeterminant);
  validateRequirement(
    id,
    Number.isFinite(Math.fround(maximumX * (1 + FLOAT32_ROUNDING_BOUND))) &&
      Number.isFinite(Math.fround(maximumY * (1 + FLOAT32_ROUNDING_BOUND))) &&
      Math.max(columnError, rowError) < 1 / 16,
    'grid.affine relative to localOrigin must be finite and resolve cell edges within 1/16 cell in float32'
  );
  packed[CONTOUR_PLACEMENT_LENGTH] = area;
  destination.set(packed);
  // The classification kernel reads this word directly as u32, including bit patterns that
  // would be NaNs or subnormals if loaded as float32.
  const words = new Uint32Array(destination.buffer, destination.byteOffset, destination.length);
  words[MASK_POLYGON_NODATA_WORD] = noDataValue;
  return destination;
}

/** Validates the class polygonizer's area and pixel conventions. @internal */
export function validateMaskPolygonAffine(id: string, grid: GPURasterMetadata, cellCount: number) {
  const {determinant, packedDeterminant} = getContourDeterminants(id, grid);
  const [columnX, rowX, , columnY, rowY] = grid.affine;
  // Multiplication may flush a subnormal coefficient before applying the lattice distance.
  validateRequirement(
    id,
    [columnX, rowX, columnY, rowY].every(
      axis => axis === 0 || Math.abs(Math.fround(axis)) >= FLOAT32_MINIMUM_NORMAL
    ),
    'grid.affine nonzero axis coefficients must be normal float32 values after packing'
  );
  validateRequirement(
    id,
    grid.pixelInterpretation === 'area' || grid.pixelInterpretation === 'point',
    'grid.pixelInterpretation must be area or point'
  );
  const area = Math.fround(Math.abs(determinant));
  validateRequirement(
    id,
    area >= FLOAT32_MINIMUM_NORMAL && Number.isFinite(Math.fround(area * cellCount)),
    'grid.affine must produce a normal float32 cell area and a finite total float32 raster area'
  );
  return {area, packedDeterminant};
}
