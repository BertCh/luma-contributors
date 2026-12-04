// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateFiniteNumber,
  validateMaximumCount,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {snapshotRasterGrid, validateRasterGrid} from '../../raster-band-utils';

export const SPATIAL_SUPER_RESOLUTION_ID = 'gpu-raster-spatial-super-resolution';

/** Odd refinement keeps source centers on the finer lattice for both pixel interpretations. */
export const GPU_RASTER_SPATIAL_SUPER_RESOLUTION_FACTOR = 3;

/** Eight phase gains followed by the maximum absolute residual, in source units. */
export const GPU_RASTER_SPATIAL_SUPER_RESOLUTION_PARAMETER_LENGTH = 9;

// Storage slices may start up to 63 scalar words before the first logical cell.
const MAXIMUM_REFINED_CELL_COUNT = 0xffffffff - 63;
const MAXIMUM_FLOAT32 = 3.4028234663852886e38;
const MINIMUM_NORMAL_FLOAT32 = 2 ** -126;

export type GPURasterSpatialSuperResolutionSettings = {
  /**
   * Eight signed gains in [-1, 1], each encoded as zero or a normal float32. Read the 3 by 3
   * phase grid in row-major order, skipping its center. Phase coordinates are (-1, 0, +1)
   * fine cells from the nearest source center.
   */
  coefficients: ArrayLike<number>;
  /** Maximum absolute correction in source units. Zero selects the bilinear baseline. */
  maximumAbsoluteResidual: number;
};

/** Packs settings for a caller-owned float32 GPUParameterBuffer. */
export function getGPURasterSpatialSuperResolutionParameterValues({
  coefficients,
  maximumAbsoluteResidual
}: GPURasterSpatialSuperResolutionSettings): Float32Array {
  const id = SPATIAL_SUPER_RESOLUTION_ID;
  const coefficientCount = GPU_RASTER_SPATIAL_SUPER_RESOLUTION_PARAMETER_LENGTH - 1;
  validateRequirement(
    id,
    coefficients?.length === coefficientCount,
    `coefficients must contain exactly ${coefficientCount} phase gains`
  );
  const parameters = new Float32Array(GPU_RASTER_SPATIAL_SUPER_RESOLUTION_PARAMETER_LENGTH);
  for (let index = 0; index < coefficientCount; index++) {
    const coefficient = coefficients[index];
    validateFiniteNumber(id, `coefficients[${index}]`, coefficient, -1, 1);
    const encoded = Math.fround(coefficient);
    validateRequirement(
      id,
      encoded === 0 || Math.abs(encoded) >= MINIMUM_NORMAL_FLOAT32,
      `coefficients[${index}] must encode as zero or have magnitude at least 2^-126`
    );
    parameters[index] = encoded;
  }
  validateFiniteNumber(id, 'maximumAbsoluteResidual', maximumAbsoluteResidual, 0, MAXIMUM_FLOAT32);
  validateRequirement(
    id,
    maximumAbsoluteResidual === 0 || maximumAbsoluteResidual >= MINIMUM_NORMAL_FLOAT32,
    'maximumAbsoluteResidual must be zero or at least the smallest normal float32 (2^-126)'
  );
  parameters[coefficientCount] = maximumAbsoluteResidual;
  return parameters;
}

/** Returns the refined lattice for sizing caller-owned output views. */
export function getGPURasterSpatialSuperResolutionGrid(
  grid: GPURasterMetadata
): Readonly<GPURasterMetadata> {
  return resolveSpatialSuperResolutionGrid(SPATIAL_SUPER_RESOLUTION_ID, grid).outputGrid;
}

/** Snapshots and validates the shape shared by the public grid helper and the producer. @internal */
export function resolveSpatialSuperResolutionGrid(id: string, grid: GPURasterMetadata) {
  validateRequirement(id, grid != null, 'grid must supply raster metadata');
  const fields = captureConstructionFields(grid, [
    'width',
    'height',
    'affine',
    'pixelInterpretation',
    'coordinateReferenceSystem'
  ]);
  validateRequirement(
    id,
    Array.isArray(fields.affine),
    'grid.affine must contain six finite values'
  );
  const sourceGrid = snapshotRasterGrid(fields);
  const sourceCellCount = validateRasterGrid(id, sourceGrid);
  validateRequirement(
    id,
    sourceGrid.pixelInterpretation === 'area' || sourceGrid.pixelInterpretation === 'point',
    "grid.pixelInterpretation must be 'area' or 'point'"
  );
  const factor = GPU_RASTER_SPATIAL_SUPER_RESOLUTION_FACTOR;
  const point = sourceGrid.pixelInterpretation === 'point';
  const anchorInset = Number(point);
  const width = (sourceGrid.width - anchorInset) * factor + anchorInset;
  const height = (sourceGrid.height - anchorInset) * factor + anchorInset;
  const outputCellCount = width * height;
  validateMaximumCount(
    id,
    'refined grid cell count',
    outputCellCount,
    MAXIMUM_REFINED_CELL_COUNT,
    'MAXIMUM_REFINED_CELL_COUNT'
  );
  const [columnX, rowX, originX, columnY, rowY, originY] = sourceGrid.affine;
  const refinedAffine = Object.freeze([
    columnX / factor,
    rowX / factor,
    originX,
    columnY / factor,
    rowY / factor,
    originY
  ] as const);
  const determinant = columnX * rowY - rowX * columnY;
  const refinedDeterminant =
    refinedAffine[0] * refinedAffine[4] - refinedAffine[1] * refinedAffine[3];
  validateRequirement(
    id,
    Number.isFinite(determinant) &&
      determinant !== 0 &&
      Number.isFinite(refinedDeterminant) &&
      refinedDeterminant !== 0,
    'grid.affine must have finite nonzero determinants before and after refinement'
  );
  const outputGrid = Object.freeze({...sourceGrid, width, height, affine: refinedAffine});
  return {sourceGrid, sourceCellCount, outputGrid, outputCellCount};
}
