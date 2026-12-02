// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateParameterTarget} from '../raster-band-utils';
import {CONTOUR_PLACEMENT_LENGTH, writeContourPlacement} from './contour-placement';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';

/** Number of float32 elements in a {@link GPUIsolines} parameter view. */
export const GPU_ISOLINES_PARAMETER_LENGTH = 1 + CONTOUR_PLACEMENT_LENGTH;

/** Per-frame settings of {@link GPUIsolines}. */
export type GPUIsolinesSettings = {
  /** Number of active leading rows of the `levels` view. Clamped by the contributor to its maximum. */
  levelCount: number;
  /**
   * Float64 point that segment and polyline vertices are written relative to; add it back on the
   * CPU or as the layer's coordinate origin. Defaults to `[0, 0]` (absolute vertices). Pass the
   * raster or tile corner `[minX, minY]` for projected rasters: absolute float32 vertices are
   * quantized to 0.5 m at a UTM northing of 4.6e6 m, origin-relative ones to about `1.2e-7` of
   * their distance from the origin (1.2 cm at 100 km).
   */
  localOrigin?: readonly [number, number];
};

/**
 * Packs per-frame {@link GPUIsolines} parameters.
 *
 * The level count precedes the shared contour affine layout. The affine maps sample indices
 * directly for point pixels, and adds half a cell in each index direction for area pixels.
 * Anchor positions are relative to localOrigin, computed in float64 before packing. Shaders
 * subtract integer sample anchors before converting the differences to float32.
 *
 * @param settings Active level count and optional local origin.
 * @param grid Frame raster grid. With tiles, pass the DOMAIN grid and reuse identical parameters
 * (including localOrigin) for every tile. Tile offsets are applied in domain sample coordinates.
 * @param target Optional destination of at least GPU_ISOLINES_PARAMETER_LENGTH elements.
 */
export function getGPUIsolinesParameterValues(
  settings: GPUIsolinesSettings,
  grid: GPURasterMetadata,
  target: Float32Array = new Float32Array(GPU_ISOLINES_PARAMETER_LENGTH)
): Float32Array {
  validateParameterTarget('getGPUIsolinesParameterValues', target, GPU_ISOLINES_PARAMETER_LENGTH);
  const {width, height} = grid;
  const {levelCount} = settings;
  for (const [name, value] of [
    ['width', width],
    ['height', height]
  ] as const) {
    if (!Number.isSafeInteger(value) || value < 2) {
      throw new Error(
        `getGPUIsolinesParameterValues grid ${name} must be an integer of at least 2`
      );
    }
  }
  if (!Number.isSafeInteger(levelCount) || levelCount < 0) {
    throw new Error('Isolines levelCount must be a non-negative integer');
  }
  writeContourPlacement('isolines', target, 1, grid, settings.localOrigin);
  target[0] = levelCount;
  return target;
}
