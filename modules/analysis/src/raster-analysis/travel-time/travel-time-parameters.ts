// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {validateFiniteNumber} from '@luma-contributors/analysis/analysis-core';
import {
  validateRasterCellSizeMode,
  writeRasterGridParameterValues,
  type GPURasterCellSizeMode
} from '../../analysis-core/contracts/raster-grid';
import {
  validateParameterTarget,
  validateRasterGridAxisAligned,
  validateRasterGridOrthogonal
} from '../raster-band-utils';

export const RASTER_TRAVEL_TIME_ID = 'raster-travel-time';

export const RASTER_TRAVEL_TIME_GRID_SLOTS = {cellSizeIndex: 0, northEdgeIndex: 2};
export const RASTER_TRAVEL_TIME_TOLERANCE_SLOT = 4;
export const RASTER_TRAVEL_TIME_MODE_SLOT = 5;
export const RASTER_TRAVEL_TIME_MODE_CODES = {
  uniform: 0,
  geographic: 1,
  'web-mercator': 2
} as const;

/** Number of float32 values in the travel-time parameter block. */
export const GPU_RASTER_TRAVEL_TIME_PARAMETER_LENGTH = 6;

/** Settings for packing a travel-time parameter buffer. */
export type GPURasterTravelTimeSettings = {
  /** Absolute time decrease allowed in a converged sweep. Defaults to zero (float32 fixed point). */
  convergenceTolerance?: number;
  /** Must match the contributor's compiled cellSizeMode. Defaults to uniform. */
  cellSizeMode?: GPURasterCellSizeMode;
};

/**
 * Packs [cellSizeX, cellSizeY, northEdge, southEdge, convergenceTolerance, cellSizeModeCode]
 * for a GPUParameterBuffer. Supply the same cellSizeMode as the graph on every repack.
 * Geographic and Web Mercator replacement affines must be axis aligned.
 */
export function getGPURasterTravelTimeParameterValues(
  settings: GPURasterTravelTimeSettings,
  grid: GPURasterMetadata,
  target: Float32Array = new Float32Array(GPU_RASTER_TRAVEL_TIME_PARAMETER_LENGTH)
): Float32Array {
  validateParameterTarget(RASTER_TRAVEL_TIME_ID, target, GPU_RASTER_TRAVEL_TIME_PARAMETER_LENGTH);
  const cellSizeMode = settings.cellSizeMode ?? 'uniform';
  validateRasterCellSizeMode(RASTER_TRAVEL_TIME_ID, cellSizeMode);
  validateRasterGridAxisAligned(RASTER_TRAVEL_TIME_ID, grid, cellSizeMode);
  validateRasterGridOrthogonal(RASTER_TRAVEL_TIME_ID, grid);
  const tolerance = settings.convergenceTolerance ?? 0;
  validateFiniteNumber(RASTER_TRAVEL_TIME_ID, 'convergenceTolerance', tolerance, 0);
  writeRasterGridParameterValues(target, grid, RASTER_TRAVEL_TIME_GRID_SLOTS);
  target[RASTER_TRAVEL_TIME_TOLERANCE_SLOT] = tolerance;
  target[RASTER_TRAVEL_TIME_MODE_SLOT] = RASTER_TRAVEL_TIME_MODE_CODES[cellSizeMode];
  return target;
}
