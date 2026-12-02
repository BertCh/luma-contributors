// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {validateFiniteNumber} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateParameterTarget,
  validateRasterGrid,
  validateRasterGridOrthogonal
} from '../raster-band-utils';
import {writeRasterGridPrefix} from '../cost-distance/raster-grid-utils';

/** Number of packed float32 parameter words. */
export const GPU_RASTER_FIRE_SPREAD_PARAMETER_LENGTH = 6;

/** Bound the dynamic range of backing rates for the focus-origin ellipse. */
export const GPU_RASTER_FIRE_SPREAD_MAXIMUM_LENGTH_TO_BREADTH = 16;

/** Accept either signed angles or one full positive turn, including their float32 endpoints. */
export const GPU_RASTER_FIRE_SPREAD_MAXIMUM_ANGLE = Math.fround(2 * Math.PI);

/** Scalar defaults, used independently for any absent per-cell shape view. */
export type GPURasterFireSpreadSettings = {
  /** Ellipse major-to-minor axis ratio, between 1 and 16. Defaults to 1. */
  lengthToBreadth?: number;
  /** Radians from the positive column axis toward the positive row axis. Defaults to 0. */
  headDirectionRadians?: number;
};

/**
 * Packs `[cellSizeX, cellSizeY, northEdge, southEdge, lengthToBreadth, headDirectionRadians]`
 * for the replayable GPU parameter buffer. The target may have extra capacity.
 */
export function getGPURasterFireSpreadParameterValues(
  settings: GPURasterFireSpreadSettings,
  grid: GPURasterMetadata,
  target = new Float32Array(GPU_RASTER_FIRE_SPREAD_PARAMETER_LENGTH)
): Float32Array {
  const id = 'getGPURasterFireSpreadParameterValues';
  validateParameterTarget(id, target, GPU_RASTER_FIRE_SPREAD_PARAMETER_LENGTH);
  validateRasterGrid(id, grid);
  validateRasterGridOrthogonal(id, grid);
  const lengthToBreadth = settings.lengthToBreadth ?? 1;
  const headDirectionRadians = settings.headDirectionRadians ?? 0;
  validateFiniteNumber(
    id,
    'lengthToBreadth',
    lengthToBreadth,
    1,
    GPU_RASTER_FIRE_SPREAD_MAXIMUM_LENGTH_TO_BREADTH
  );
  validateFiniteNumber(
    id,
    'headDirectionRadians',
    headDirectionRadians,
    -GPU_RASTER_FIRE_SPREAD_MAXIMUM_ANGLE,
    GPU_RASTER_FIRE_SPREAD_MAXIMUM_ANGLE
  );
  writeRasterGridPrefix(target, grid);
  validateFiniteNumber(id, 'grid northEdge', target[2]);
  validateFiniteNumber(id, 'grid southEdge', target[3]);
  target[4] = lengthToBreadth;
  target[5] = headDirectionRadians;
  return target;
}
