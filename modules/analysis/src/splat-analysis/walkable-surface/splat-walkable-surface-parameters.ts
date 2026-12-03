// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateFiniteNumber,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  snapshotRasterGrid,
  validateRasterGrid
} from '../../analysis-core/graph-support/raster-grid-metadata';
import {
  GPU_SPLAT_DEFAULT_MINIMUM_ALPHA,
  GPU_SPLAT_DEFAULT_SUPPORT_SIGMA
} from '../operations/splat-limits';

export const SPLAT_WALKABLE_SURFACE_ID = 'gpu-splat-walkable-surface';

/** Number of packed frame words consumed by the contributor. */
export const GPU_SPLAT_WALKABLE_SURFACE_PARAMETER_LENGTH = 8;
/** Number of packed affine and vertical lattice words. */
export const GPU_SPLAT_WALKABLE_SURFACE_LATTICE_PARAMETER_LENGTH = 7;
/** Caps the per-column layer scans and the per-footprint vertical scatter. */
export const GPU_SPLAT_WALKABLE_SURFACE_MAXIMUM_LAYERS = 64;
/** Caps each splat's horizontal candidate footprint at 17 by 17 pixel centers. */
export const GPU_SPLAT_WALKABLE_SURFACE_MAXIMUM_REACH_CELLS = 8;
/** Caps the three-word-per-layer raster accumulator at 48 MiB. */
export const GPU_SPLAT_WALKABLE_SURFACE_MAXIMUM_VOXELS = 4_194_304;
/** Caps the 16-word prepared scene binding at 64 MiB. */
export const GPU_SPLAT_WALKABLE_SURFACE_MAXIMUM_SCENE_ROWS = 1_048_576;
/** Caps capsule dispatches even when the scene is empty. */
export const GPU_SPLAT_WALKABLE_SURFACE_MAXIMUM_CAPSULES = 65_536;
/** Explicit exhaustive capsule testing uses at most this many independent pairs. */
export const GPU_SPLAT_WALKABLE_SURFACE_MAXIMUM_COLLISION_PAIRS = 262_144;
/** Keeps workgroup counts bounded and float32 pixel-index error small after localization. */
export const MAXIMUM_RASTER_AXIS = 4096;
export const MAXIMUM_LOCAL_METERS = 65_536;
export const MINIMUM_CELL_METERS = 2 ** -10;
export const MAXIMUM_CELL_METERS = 1024;
export const MINIMUM_RADIUS_METERS = 2 ** -14;
export const MINIMUM_AXIS_RATIO = 2 ** -10;
export const MAXIMUM_SUPPORT_SIGMA = 16;
export const MINIMUM_SUPPORT_SIGMA = 2 ** -8;
export const MAXIMUM_SLOPE_DEGREES = 85;
export const MINIMUM_NORMAL_COSINE = Math.fround(Math.cos((MAXIMUM_SLOPE_DEGREES * Math.PI) / 180));
export const MINIMUM_SLOWNESS = 2 ** -20;
export const MAXIMUM_SLOWNESS = 2 ** 20;

export const MINIMUM_NORMAL_OPACITY = 2 ** -126;
export const WALKABLE_VOXEL_WORD_COUNT = 3;
export const PREPARED_SPLAT_WORD_COUNT = 16;

export type GPUSplatWalkableSurfaceSettings = {
  /** Mahalanobis radius of the occupied confidence ellipsoid. Defaults to 3. */
  sigmaLevel?: number;
  /** Rows with lower opacity are excluded from both results. Zero or normal float32 in [0, 1]. Defaults to 1/255. */
  minimumOpacity?: number;
  /** Maximum tilt from +Z, in degrees. Defaults to 45. */
  maximumSlopeDegrees?: number;
  /** Maximum difference between selected elevations of adjacent cells, in meters. Defaults to 0.25. */
  maximumStepHeight?: number;
  /** Minimum vertical air gap above a floor, in meters. Defaults to 1.8. */
  minimumHeadroom?: number;
  /** Seconds per meter on a level floor. Defaults to 1. */
  flatSlowness?: number;
  /** Optional lowest eligible floor elevation, in meters. Defaults to -65536. */
  minimumFloorElevation?: number;
  /** Optional highest eligible floor elevation, in meters. Defaults to 65536. */
  maximumFloorElevation?: number;
};

/** Packs frame settings for a float32 GPUParameterBuffer. Lattice settings use a separate view. */
export function getGPUSplatWalkableSurfaceParameterValues(
  settings: GPUSplatWalkableSurfaceSettings = {}
): Float32Array {
  return packSplatWalkableSurfaceParameters(SPLAT_WALKABLE_SURFACE_ID, settings);
}

export function packSplatWalkableSurfaceParameters(
  id: string,
  {
    sigmaLevel = GPU_SPLAT_DEFAULT_SUPPORT_SIGMA,
    minimumOpacity = GPU_SPLAT_DEFAULT_MINIMUM_ALPHA,
    maximumSlopeDegrees = 45,
    maximumStepHeight = 0.25,
    minimumHeadroom = 1.8,
    flatSlowness = 1,
    minimumFloorElevation = -MAXIMUM_LOCAL_METERS,
    maximumFloorElevation = MAXIMUM_LOCAL_METERS
  }: GPUSplatWalkableSurfaceSettings
): Float32Array {
  validateFiniteNumber(id, 'sigmaLevel', sigmaLevel, MINIMUM_SUPPORT_SIGMA, MAXIMUM_SUPPORT_SIGMA);
  validateFiniteNumber(id, 'minimumOpacity', minimumOpacity, 0, 1);
  validateRequirement(
    id,
    minimumOpacity === 0 || Math.fround(minimumOpacity) >= MINIMUM_NORMAL_OPACITY,
    'minimumOpacity must be zero or a normal float32 value after packing'
  );
  validateFiniteNumber(id, 'maximumSlopeDegrees', maximumSlopeDegrees, 0, MAXIMUM_SLOPE_DEGREES);
  validateFiniteNumber(id, 'maximumStepHeight', maximumStepHeight, 0, MAXIMUM_LOCAL_METERS);
  validateFiniteNumber(
    id,
    'minimumHeadroom',
    minimumHeadroom,
    MINIMUM_CELL_METERS,
    MAXIMUM_LOCAL_METERS
  );
  validateFiniteNumber(id, 'flatSlowness', flatSlowness, MINIMUM_SLOWNESS, MAXIMUM_SLOWNESS);
  validateFiniteNumber(
    id,
    'minimumFloorElevation',
    minimumFloorElevation,
    -MAXIMUM_LOCAL_METERS,
    MAXIMUM_LOCAL_METERS
  );
  validateFiniteNumber(
    id,
    'maximumFloorElevation',
    maximumFloorElevation,
    -MAXIMUM_LOCAL_METERS,
    MAXIMUM_LOCAL_METERS
  );
  validateRequirement(
    id,
    minimumFloorElevation <= maximumFloorElevation,
    'maximumFloorElevation must be at least minimumFloorElevation'
  );
  return new Float32Array([
    sigmaLevel,
    minimumOpacity,
    Math.cos((maximumSlopeDegrees * Math.PI) / 180),
    maximumStepHeight,
    minimumHeadroom,
    flatSlowness,
    minimumFloorElevation,
    maximumFloorElevation
  ]);
}

/**
 * Packs [origin X, origin Y, signed column spacing, signed row spacing, pixel offset,
 * minimum elevation, layer height]. Use the compiled raster dimensions and layer count
 * when packing a replacement lattice for an existing graph.
 */
export function getGPUSplatWalkableSurfaceLatticeParameterValues(
  grid: GPURasterMetadata,
  minimumElevation: number,
  layerHeight: number,
  layerCount: number
): Float32Array {
  const id = SPLAT_WALKABLE_SURFACE_ID;
  const capturedGrid = snapshotSplatWalkableGrid(id, grid);
  validateSplatWalkableGridShape(id, capturedGrid, layerCount);
  return packSplatWalkableLattice(id, capturedGrid, minimumElevation, layerHeight, layerCount);
}

export function snapshotSplatWalkableGrid(id: string, grid: GPURasterMetadata): GPURasterMetadata {
  validateRequirement(id, grid != null, 'grid must contain dimensions and an affine');
  const fields = captureConstructionFields(grid, [
    'width',
    'height',
    'affine',
    'pixelInterpretation',
    'coordinateReferenceSystem',
    'level',
    'levelZeroOrigin'
  ]);
  validateRequirement(id, fields.affine?.length === 6, 'grid.affine must have six coefficients');
  return snapshotRasterGrid(fields);
}

export function validateSplatWalkableGridShape(
  id: string,
  grid: GPURasterMetadata,
  layerCount: number
): number {
  const cellCount = validateRasterGrid(id, grid);
  validateMaximumCount(id, 'grid.width', grid.width, MAXIMUM_RASTER_AXIS);
  validateMaximumCount(id, 'grid.height', grid.height, MAXIMUM_RASTER_AXIS);
  validateCapacity(id, 'layerCount', layerCount, 1, GPU_SPLAT_WALKABLE_SURFACE_MAXIMUM_LAYERS);
  validateMaximumCount(
    id,
    'grid.width * grid.height * layerCount',
    cellCount * layerCount,
    GPU_SPLAT_WALKABLE_SURFACE_MAXIMUM_VOXELS
  );
  return cellCount;
}

export function packSplatWalkableLattice(
  id: string,
  grid: GPURasterMetadata,
  minimumElevation: number,
  layerHeight: number,
  layerCount: number
): Float32Array {
  const [columnSize, rowShear, originX, columnShear, rowSize, originY] = grid.affine;
  validateRequirement(
    id,
    rowShear === 0 && columnShear === 0,
    'grid.affine must be axis-aligned (both off-diagonal coefficients must be zero)'
  );
  validateRequirement(
    id,
    grid.pixelInterpretation === 'area' || grid.pixelInterpretation === 'point',
    "grid.pixelInterpretation must be 'area' or 'point'"
  );
  validateFiniteNumber(
    id,
    'abs(grid.affine[0])',
    Math.abs(columnSize),
    MINIMUM_CELL_METERS,
    MAXIMUM_CELL_METERS
  );
  validateFiniteNumber(
    id,
    'abs(grid.affine[4])',
    Math.abs(rowSize),
    MINIMUM_CELL_METERS,
    MAXIMUM_CELL_METERS
  );
  validateFiniteNumber(id, 'grid.affine[2]', originX, -MAXIMUM_LOCAL_METERS, MAXIMUM_LOCAL_METERS);
  validateFiniteNumber(id, 'grid.affine[5]', originY, -MAXIMUM_LOCAL_METERS, MAXIMUM_LOCAL_METERS);
  validateFiniteNumber(
    id,
    'minimumElevation',
    minimumElevation,
    -MAXIMUM_LOCAL_METERS,
    MAXIMUM_LOCAL_METERS
  );
  validateFiniteNumber(id, 'layerHeight', layerHeight, MINIMUM_CELL_METERS, MAXIMUM_CELL_METERS);
  const packed = new Float32Array([
    originX,
    originY,
    columnSize,
    rowSize,
    grid.pixelInterpretation === 'area' ? 0.5 : 0,
    minimumElevation,
    layerHeight
  ]);
  const [
    packedOriginX,
    packedOriginY,
    packedColumnSize,
    packedRowSize,
    packedOffset,
    packedElevation,
    packedHeight
  ] = packed;
  for (const [name, value] of [
    [
      'grid final column center',
      packedOriginX + (grid.width - 1 + packedOffset) * packedColumnSize
    ],
    ['grid final row center', packedOriginY + (grid.height - 1 + packedOffset) * packedRowSize],
    ['minimumElevation + layerCount * layerHeight', packedElevation + layerCount * packedHeight]
  ] as const) {
    validateFiniteNumber(id, name, value, -MAXIMUM_LOCAL_METERS, MAXIMUM_LOCAL_METERS);
  }
  return packed;
}
