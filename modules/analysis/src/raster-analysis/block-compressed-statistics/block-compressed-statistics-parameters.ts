// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {resolveGPURasterContext} from '../../analysis-core/contracts/raster-grid';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {resolveRasterBlockCodecLayout} from '../block-codec/block-codec-parameters';
import {validateImageObjectDetectionCRS} from '../object-detection/object-detection-parameters';
import {snapshotRasterGrid} from '../raster-grid/raster-construction-snapshot';

export const BLOCK_COMPRESSED_STATISTICS_ID = 'raster-block-compressed-statistics';
export const BLOCK_COMPRESSED_STATISTICS_OPERATION = 'GPURasterBlockCompressedStatistics';

/** The focal scan reads at most 17 × 17 cells per output. */
export const GPU_RASTER_BLOCK_COMPRESSED_STATISTICS_MAXIMUM_RADIUS = 8;
/** Keeps every intermediate membership count and sample axis index exactly representable in f32. */
export const GPU_RASTER_BLOCK_COMPRESSED_STATISTICS_MAXIMUM_COUNT = 0x1000000;
/** Eight float32 words in the shared raster affine parameter layout. */
export const GPU_RASTER_BLOCK_COMPRESSED_STATISTICS_PARAMETER_LENGTH = 8;

/** Leaves headroom for rounded affine subtraction and numerator products over the footprint. */
const MAXIMUM_BILINEAR_AFFINE_INTERMEDIATE = 2 ** 127;

/** @internal Capture the grid and validate its codec layout for either graph interface. */
export function resolveBlockCompressedStatisticsGrid(id: string, source: GPURasterMetadata) {
  validateRequirement(
    id,
    source !== null && typeof source === 'object',
    'grid must be raster metadata'
  );
  const captured = captureConstructionFields(source, [
    'width',
    'height',
    'affine',
    'pixelInterpretation',
    'coordinateReferenceSystem'
  ]);
  validateRequirement(
    id,
    Array.isArray(captured.affine) &&
      captured.affine.length === 6 &&
      captured.affine.every(Number.isFinite),
    'grid.affine must contain six finite numbers'
  );
  const grid = snapshotRasterGrid(captured);
  const layout = resolveRasterBlockCodecLayout(id, grid.width, grid.height);
  validateRequirement(
    id,
    grid.pixelInterpretation === 'area' || grid.pixelInterpretation === 'point',
    'grid.pixelInterpretation must be area or point'
  );
  return {grid, layout};
}

/** Pack the grid affine for bilinear queries in the supplied planar spatial context. */
export function getGPURasterBlockCompressedStatisticsParameterValues(
  grid: GPURasterMetadata,
  spatialContext?: GPUSpatialContext
): Float32Array {
  const snapshot = resolveBlockCompressedStatisticsGrid(BLOCK_COMPRESSED_STATISTICS_ID, grid);
  return resolveBlockCompressedStatisticsParameters(
    BLOCK_COMPRESSED_STATISTICS_ID,
    snapshot.grid,
    spatialContext
  );
}

/** @internal */
export function resolveBlockCompressedStatisticsParameters(
  id: string,
  grid: GPURasterMetadata,
  spatialContext: GPUSpatialContext | undefined
): Float32Array {
  const {frame} = resolveGPUSpatialContext(`${id} spatialContext`, spatialContext);
  validateRequirement(
    id,
    frame?.precision !== 'float64-split',
    'spatialContext.frame.precision must support packed float32 positions'
  );
  validateImageObjectDetectionCRS(
    id,
    grid.coordinateReferenceSystem,
    frame?.crs ? frame : undefined
  );
  const maximumCount = GPU_RASTER_BLOCK_COMPRESSED_STATISTICS_MAXIMUM_COUNT;
  validateCapacity(id, 'grid.width', grid.width, 1, maximumCount);
  validateCapacity(id, 'grid.height', grid.height, 1, maximumCount);
  const relative =
    frame?.anchor === 'relative-origin' ||
    (frame?.precision === 'float32-origin-relative' && frame.anchor !== 'projection-center');
  const {parameterValues} = resolveGPURasterContext(id, {
    grid,
    localOrigin: relative ? frame?.origin : undefined
  });
  const [, , columnX, rowX, columnY, rowY] = parameterValues.map(Math.abs);
  const worldDeltaX = columnX * grid.width + rowX * grid.height;
  const worldDeltaY = columnY * grid.width + rowY * grid.height;
  const columnNumerator = rowY * worldDeltaX + rowX * worldDeltaY;
  const rowNumerator = columnX * worldDeltaY + columnY * worldDeltaX;
  validateRequirement(
    id,
    Math.max(worldDeltaX, worldDeltaY, columnNumerator, rowNumerator) <=
      MAXIMUM_BILINEAR_AFFINE_INTERMEDIATE,
    'grid.affine must bound bilinear inverse intermediates by 2^127 over the raster footprint'
  );
  return parameterValues;
}
