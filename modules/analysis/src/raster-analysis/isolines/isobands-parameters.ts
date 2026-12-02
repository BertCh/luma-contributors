// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateParameterTarget} from '../raster-band-utils';
import {CONTOUR_PLACEMENT_LENGTH, writeContourPlacement} from './contour-placement';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';

/** Number of float32 elements in a {@link GPUIsobands} parameter view. */
export const GPU_ISOBANDS_PARAMETER_LENGTH = 3 + CONTOUR_PLACEMENT_LENGTH;

/** Band class written by {@link GPUIsobands} for nodata samples. */
export const GPU_ISOBANDS_NO_DATA_CLASS = 0xffffffff;

/** Per-frame settings of {@link GPUIsobands}. */
export type GPUIsobandsSettings = {
  /**
   * Number of active ascending breaks, at most the contributor's `maximumBreakCount` (larger values
   * clamp on the GPU). `breakCount + 1` bands exist: band `k` covers `[b[k - 1], b[k])`.
   */
  breakCount: number;
  /** First band emitted as geometry. Defaults to 0. Does not affect `bandClasses`. */
  firstBand?: number;
  /** Last band (inclusive) emitted as geometry. Defaults to `breakCount` (every band). */
  lastBand?: number;
  /** Pack affine placement for triangles, edges or rings. Set false only for bandClasses alone. */
  geometry?: boolean;
  /**
   * Float64 point that triangle vertices (and `GPUIsobandRings` ring vertices) are written
   * relative to; add it back on the CPU or as the layer's coordinate origin. Defaults to `[0, 0]`
   * (absolute vertices). Pass the raster or tile corner `[minX, minY]` for projected rasters:
   * absolute float32 vertices are quantized to 0.5 m at a UTM northing of 4.6e6 m, origin-relative
   * ones to about `1.2e-7` of their distance from the origin (1.2 cm at 100 km).
   */
  localOrigin?: readonly [number, number];
};

/**
 * Packs per-frame {@link GPUIsobands} parameters.
 *
 * The break count, first band and last band precede the shared contour affine layout.
 * The grid affine places triangles, edges and rings and must preserve winding in float32.
 * For bandClasses alone, set geometry to false to omit placement and allow a singular affine.
 * Raster classes stay in input sample order.
 *
 * @param settings Break count, optional band window and local origin.
 * @param grid Frame raster grid. Its dimensions must match the contributor's.
 * @param target Optional destination of at least GPU_ISOBANDS_PARAMETER_LENGTH elements.
 */
export function getGPUIsobandsParameterValues(
  settings: GPUIsobandsSettings,
  grid: GPURasterMetadata,
  target: Float32Array = new Float32Array(GPU_ISOBANDS_PARAMETER_LENGTH)
): Float32Array {
  validateParameterTarget('getGPUIsobandsParameterValues', target, GPU_ISOBANDS_PARAMETER_LENGTH);
  const firstBand = settings.firstBand ?? 0;
  const lastBand = settings.lastBand ?? settings.breakCount;
  for (const [name, count] of [
    ['breakCount', settings.breakCount],
    ['firstBand', firstBand],
    ['lastBand', lastBand]
  ] as const) {
    if (!Number.isSafeInteger(count) || count < 0) {
      throw new Error(`Isobands ${name} must be a non-negative integer`);
    }
  }
  const {width, height} = grid;
  if (!Number.isSafeInteger(width) || !Number.isSafeInteger(height) || width < 1 || height < 1) {
    throw new Error('getGPUIsobandsParameterValues grid width and height must be positive');
  }
  if (settings.geometry === false) {
    target.fill(0, 3, GPU_ISOBANDS_PARAMETER_LENGTH);
  } else {
    writeContourPlacement('isobands', target, 3, grid, settings.localOrigin);
  }
  target[0] = settings.breakCount;
  target[1] = firstBand;
  target[2] = lastBand;
  return target;
}
