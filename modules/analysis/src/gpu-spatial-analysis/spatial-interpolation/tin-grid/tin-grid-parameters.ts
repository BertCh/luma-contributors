// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  resolveGPURasterContext,
  type RasterGridAffine
} from '../../../analysis-core/contracts/raster-grid';
import {snapshotRasterGrid} from '../../../analysis-core/graph-support/raster-grid-metadata';
import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';

/** Number of float32 words in the shared raster-affine layout. */
export const GPU_TIN_GRID_PARAMETER_LENGTH = 8;

/** Caps the 16-byte candidate binding at 64 MiB and keeps half-pixel coordinates exact. */
export const GPU_TIN_GRID_MAXIMUM_CELL_COUNT = 2 ** 22;

/** Caps the triangle BVH at 16 internal levels and 131,071 node visits per cell. */
export const GPU_TIN_GRID_MAXIMUM_TRIANGLE_COUNT = 2 ** 16;

/** Caps the packed source position binding at 8 MiB. */
export const GPU_TIN_GRID_MAXIMUM_POINT_COUNT = 2 ** 20;

/** Conservative bound for the shared Morton ordering (bounds reduction, radix sort and gather). */
export const TIN_GRID_SPATIAL_SORT_NODE_ALLOWANCE = 96;

export const TIN_GRID_OPERATION = 'tin-grid';
export const TIN_GRID_INITIAL_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'invalidCount',
  'converged',
  'iterationLimitReached'
] as const;
export const TIN_GRID_ADDITIONAL_STATUS_FIELDS = [
  'candidateOverflow',
  'unresolvedCount',
  'approximation',
  'complete'
] as const;
export const TIN_GRID_INPUT_STATUS_FIELDS = [
  ...TIN_GRID_INITIAL_STATUS_FIELDS,
  ...TIN_GRID_ADDITIONAL_STATUS_FIELDS
] as const;
export const TIN_GRID_OPTIONAL_STATUS_FIELDS = [
  'invalidCount',
  'converged',
  'iterationLimitReached',
  ...TIN_GRID_ADDITIONAL_STATUS_FIELDS
] as const;
export const TIN_GRID_OUTPUT_STATUS_FIELDS = [
  'complete',
  'inputIncomplete',
  'invalidCount',
  'unresolvedCount'
] as const;

/** @internal Resolve the shared affine in the unshifted input frame. */
export function resolveTinGrid(id: string, grid: GPURasterMetadata) {
  validateRequirement(
    id,
    typeof grid === 'object' && grid !== null,
    'grid must provide raster metadata'
  );
  // RasterGridAffine also accepts full raster metadata structurally. Capture it before checking
  // the affine so a caller's accessor cannot change between validation and the snapshot.
  const captured = captureConstructionFields(grid, [
    'width',
    'height',
    'affine',
    'pixelInterpretation',
    'coordinateReferenceSystem',
    'level',
    'levelZeroOrigin'
  ]);
  validateRequirement(
    id,
    captured.affine?.length === 6 && typeof captured.affine[Symbol.iterator] === 'function',
    'grid.affine must contain six finite values'
  );
  const snapshot = snapshotRasterGrid(captured);
  const raster = resolveGPURasterContext(id, {grid: snapshot});
  validateCapacity(id, 'grid cells', raster.cellCount, 1, GPU_TIN_GRID_MAXIMUM_CELL_COUNT);
  // WGSL may flush subnormal coordinates to zero before orientation or BVH comparisons.
  validateRequirement(
    id,
    raster.parameterValues
      .subarray(0, 6)
      .every(value => value === 0 || Math.abs(value) >= 2 ** -126),
    'grid.affine must pack to normal float32 coefficients or zero'
  );
  return {...raster, grid: snapshot};
}

/**
 * Packs `[originX, originY, columnX, rowX, columnY, rowY, determinant, 0]`.
 * For replay, keep the grid shape and pixel interpretation fixed and give downstream users the
 * same affine. Coordinates remain in the input planar frame.
 */
export function getGPUTINGridParameterValues(
  grid: RasterGridAffine,
  destination: Float32Array = new Float32Array(GPU_TIN_GRID_PARAMETER_LENGTH)
): Float32Array {
  validateRequirement(
    TIN_GRID_OPERATION,
    destination instanceof Float32Array && destination.length >= GPU_TIN_GRID_PARAMETER_LENGTH,
    `destination must hold at least ${GPU_TIN_GRID_PARAMETER_LENGTH} float32 words`
  );
  destination.set(resolveTinGrid(TIN_GRID_OPERATION, grid).parameterValues);
  return destination;
}
