// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {readRasterParameterOrigin, validateParameterTarget} from '../raster-band-utils';
import type {GPUWeightedVoronoiFieldMode} from './gpu-weighted-voronoi-field';

/** Number of float32 values in the weighted Voronoi affine and inverse axes. */
export const GPU_WEIGHTED_VORONOI_PARAMETER_LENGTH = 10;

/** Allocation sentinel for an excluded cell or a cell without a seed. */
export const GPU_WEIGHTED_VORONOI_NONE = 0xffffffff;

// The exact workgroup keeps a lower bound and a compacted index per seed in shared memory.
export const WEIGHTED_VORONOI_MAXIMUM_SEED_COUNT = 1024;
// Limit the exact route's worst-case exhaustive work when the tile bounds cannot prune.
export const WEIGHTED_VORONOI_MAXIMUM_EXACT_PAIR_COUNT = 2 ** 28;
// Keep raster planes at or below 64 MiB and the jump schedule at or below fourteen passes.
export const WEIGHTED_VORONOI_MAXIMUM_CELL_COUNT = 2 ** 24;
export const WEIGHTED_VORONOI_MAXIMUM_DIMENSION = 2 ** 14;
// Bound float32 intermediates in the squared distance, weighted scores, and inverse projection.
export const WEIGHTED_VORONOI_MAXIMUM_COORDINATE = 2 ** 40;
export const WEIGHTED_VORONOI_MAXIMUM_WEIGHT = 2 ** 80;
const WEIGHTED_VORONOI_MAXIMUM_INVERSE_AXIS = 2 ** 70;

/** Per-frame affine packing settings. */
export type GPUWeightedVoronoiFieldSettings = {
  /** Offset subtracted in float64 from the raster world origin and seed positions. */
  localOrigin?: readonly [number, number];
  /** Match the contributor's mode. Defaults to 'exact'. */
  mode?: GPUWeightedVoronoiFieldMode;
};

/**
 * Packs the origin-relative float32 affine in raster order. The last four words are zero
 * in exact mode. Jump-flood mode writes the four entries of the inverse of the packed
 * linear part, in row-major order. Match the contributor's mode, width, height and pixel
 * interpretation on every upload.
 *
 * The packer accepts rotated, sheared and north-up grids whose axes stay invertible and keep
 * their orientation after float32 conversion. The sum of the absolute origin and axis
 * contributions across each coordinate must fit within 2^40 local world units.
 * The inverse axis entries must be finite and at most 2^70 in magnitude so projection for jump
 * flooding stays finite. Use a local origin near the raster to preserve float32 resolution.
 */
export function getGPUWeightedVoronoiFieldParameterValues(
  settings: GPUWeightedVoronoiFieldSettings,
  grid: GPURasterMetadata,
  destination = new Float32Array(GPU_WEIGHTED_VORONOI_PARAMETER_LENGTH)
): Float32Array {
  const label = 'getGPUWeightedVoronoiFieldParameterValues';
  validateParameterTarget(label, destination, GPU_WEIGHTED_VORONOI_PARAMETER_LENGTH);
  const localOrigin = readRasterParameterOrigin(label, settings.localOrigin);
  const mode = settings.mode ?? 'exact';
  validateRequirement(
    label,
    mode === 'exact' || mode === 'jump-flood',
    'mode must be exact or jump-flood'
  );
  destination.set(getPackedAffine(label, grid, localOrigin, mode));
  return destination;
}

/** Checks the grid axes and extent independently of the caller's per-frame origin. @internal */
export function validateWeightedVoronoiAffine(
  id: string,
  grid: GPURasterMetadata,
  mode: GPUWeightedVoronoiFieldMode
): void {
  getPackedAffine(id, grid, [grid.affine[2], grid.affine[5]], mode);
}

function getPackedAffine(
  label: string,
  grid: GPURasterMetadata,
  [localOriginX, localOriginY]: readonly [number, number],
  mode: GPUWeightedVoronoiFieldMode
): number[] {
  const [columnX, rowX, originX, columnY, rowY, originY] = grid.affine;
  const packedColumnX = Math.fround(columnX);
  const packedRowX = Math.fround(rowX);
  const packedOriginX = Math.fround(originX - localOriginX);
  const packedColumnY = Math.fround(columnY);
  const packedRowY = Math.fround(rowY);
  const packedOriginY = Math.fround(originY - localOriginY);
  const maximumCoordinate = WEIGHTED_VORONOI_MAXIMUM_COORDINATE;
  validateRequirement(
    label,
    Math.abs(packedOriginX) +
      Math.abs(packedColumnX) * grid.width +
      Math.abs(packedRowX) * grid.height <=
      maximumCoordinate &&
      Math.abs(packedOriginY) +
        Math.abs(packedColumnY) * grid.width +
        Math.abs(packedRowY) * grid.height <=
        maximumCoordinate,
    `grid.affine must keep absolute local coordinate contributions within ${maximumCoordinate}`
  );
  const determinant = columnX * rowY - rowX * columnY;
  // Products of packed float32 axes fit exactly in float64.
  const packedDeterminant = packedColumnX * packedRowY - packedRowX * packedColumnY;
  validateRequirement(
    label,
    determinant !== 0 && packedDeterminant !== 0,
    'grid.affine axes must be invertible before and after float32 conversion'
  );
  validateRequirement(
    label,
    Math.sign(determinant) === Math.sign(packedDeterminant),
    'grid.affine determinant must keep its sign after float32 conversion'
  );
  const forward = [
    packedColumnX,
    packedRowX,
    packedOriginX,
    packedColumnY,
    packedRowY,
    packedOriginY
  ];
  if (mode === 'exact') return [...forward, 0, 0, 0, 0];
  const inverse = [
    packedRowY / packedDeterminant,
    -packedRowX / packedDeterminant,
    -packedColumnY / packedDeterminant,
    packedColumnX / packedDeterminant
  ];
  validateRequirement(
    label,
    inverse.every(value => Math.abs(value) <= WEIGHTED_VORONOI_MAXIMUM_INVERSE_AXIS),
    `grid.affine inverse axes must be within ±${WEIGHTED_VORONOI_MAXIMUM_INVERSE_AXIS}`
  );
  return [...forward, ...inverse];
}
