// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '@luma-contributors/analysis/analysis-core';
import {validateParameterTarget, validateRasterGridOrthogonal} from '../raster-band-utils';
import {getDeepWaterWavelength, WAVE_MINIMUM_DISPERSION_DEPTH} from './wave-dispersion';

export const WAVE_REFRACTION_ID = 'wave-refraction';

/**
 * Most direction bins one contributor traces. Each bin has three parameter words, and sixteen bins
 * resolve a cos^2s spread to well under the error of the ray deposit.
 */
export const GPU_WAVE_REFRACTION_MAXIMUM_DIRECTION_BINS = 16;

/** Parameter slots read by the kernels. */
export const WAVE_REFRACTION_SLOTS = {
  cellSize: 0,
  angularFrequency: 1,
  waterLevel: 2,
  minimumDepth: 3,
  stepSize: 4,
  deepWaterDepth: 5,
  arrivalBin: 6,
  /** First of `[directionColumn, directionRow, weight]` per bin. */
  bins: 8
} as const;

/** Float32 words per direction bin. */
export const WAVE_REFRACTION_BIN_STRIDE = 3;

/** Number of float32 values in the wave-refraction parameter block. */
export const GPU_WAVE_REFRACTION_PARAMETER_LENGTH =
  WAVE_REFRACTION_SLOTS.bins +
  WAVE_REFRACTION_BIN_STRIDE * GPU_WAVE_REFRACTION_MAXIMUM_DIRECTION_BINS;

/**
 * Smallest step, as a divisor of the longer grid side: 2^17. A float32 coordinate at the far edge
 * of the grid then resolves a step into at least 64 parts.
 */
const WAVE_REFRACTION_STEPS_PER_COORDINATE = 131072;

/** Default depth, in metres, at which a ray stops. */
export const GPU_WAVE_REFRACTION_DEFAULT_MINIMUM_DEPTH = 0.25;

/** Default ray step in cells. */
export const GPU_WAVE_REFRACTION_DEFAULT_STEP_SIZE = 0.5;

/**
 * Default `deepWaterDepth` as a fraction of the deep-water wavelength. At a relative depth of 0.2
 * the phase speed is within about 11% of its deep-water value, so a wave that reached the open
 * boundary there has refracted little.
 */
export const GPU_WAVE_REFRACTION_DEEP_WATER_DEPTH_FRACTION = 0.2;

/** Settings packed by {@link getGPUWaveRefractionParameterValues}. All are per-frame. */
export type GPUWaveRefractionSettings = {
  /** Wave period in seconds. */
  period: number;
  /**
   * Direction the waves come from on the open boundary, in degrees clockwise from grid north
   * (the convention of wave forecasts and buoys). Grid north is the direction of decreasing rows
   * when the grid's rows advance south, and of increasing rows otherwise.
   */
  directionFromDegrees: number;
  /**
   * Exponent `s` of a `cos^2s` directional distribution about the mean direction. Omit it for a
   * single direction. Long swell is narrow (25 to 75) and wind sea is broad (about 5).
   */
  spreadingExponent?: number;
  /** Must equal the contributor's compiled `directionBinCount`. Defaults to 1. */
  directionBinCount?: number;
  /** Still-water level in the units and datum of the elevation band. Defaults to 0. */
  waterLevel?: number;
  /**
   * Water depth at which a ray stops and below which a cell is dry, at least 0.05 m: the
   * dispersion solver does not go shallower. Defaults to 0.25.
   */
  minimumDepth?: number;
  /**
   * Ray step in cells, at most 1 and at least the longer grid side over 131072, so a step still
   * moves a float32 grid coordinate. Defaults to 0.5.
   */
  stepSize?: number;
  /**
   * Depth below which an open-boundary cell counts as shallow for `boundaryShare`. Defaults to
   * 0.2 of the deep-water wavelength.
   */
  deepWaterDepth?: number;
};

/** One direction bin: an angle from the mean direction, clockwise in radians, and its weight. */
export type WaveDirectionBin = {offset: number; weight: number};

/**
 * Samples a `cos^2s` directional distribution at `binCount` equal-width bins across 2.5 standard
 * deviations either side of the mean (at most a quarter turn). Weights sum to one. Without an
 * exponent every bin has zero offset, which traces the mean direction `binCount` times.
 */
export function getWaveDirectionBins(
  spreadingExponent: number | undefined,
  binCount: number
): WaveDirectionBin[] {
  if (spreadingExponent === undefined) {
    return Array.from({length: binCount}, () => ({offset: 0, weight: 1 / binCount}));
  }
  // The circular standard deviation of cos^2s is close to sqrt(2 / (s + 1)) radians.
  const standardDeviation = Math.sqrt(2 / (spreadingExponent + 1));
  const halfWidth = Math.min(2.5 * standardDeviation, Math.PI / 2);
  const bins: WaveDirectionBin[] = [];
  let total = 0;
  for (let bin = 0; bin < binCount; bin++) {
    const offset = -halfWidth + ((bin + 0.5) * 2 * halfWidth) / binCount;
    const weight = Math.cos(offset / 2) ** (2 * spreadingExponent);
    bins.push({offset, weight});
    total += weight;
  }
  for (const bin of bins) bin.weight /= total;
  return bins;
}

/**
 * Returns the unit vector of travel in grid axes `[column, row]` for a compass bearing of travel
 * in degrees clockwise from grid north.
 */
export function getWaveTravelVector(
  bearingDegrees: number,
  grid: GPURasterMetadata
): [number, number] {
  const bearing = (bearingDegrees * Math.PI) / 180;
  // Rows advance south when the affine row term is negative, so north is toward decreasing rows.
  return [Math.sin(bearing), Math.cos(bearing) * Math.sign(grid.affine[4])];
}

/**
 * Checks the grid a wave contributor accepts and returns its cell size: axis-aligned, square
 * cells in metres with columns advancing east.
 *
 * @internal
 */
export function validateWaveRefractionGrid(id: string, grid: GPURasterMetadata): number {
  validateRasterGridOrthogonal(id, grid);
  const [columnX, rowX, , columnY, rowY] = grid.affine;
  validateRequirement(
    id,
    rowX === 0 && columnY === 0 && columnX > 0,
    'grid must be axis aligned with columns advancing east'
  );
  const cellSize = columnX;
  validateRequirement(
    id,
    Math.abs(Math.abs(rowY) - cellSize) <= 1e-6 * cellSize,
    'grid cells must be square: the ray step is isotropic in cell units'
  );
  validateFiniteNumber(id, 'grid cell size', cellSize, Number.MIN_VALUE);
  return cellSize;
}

/**
 * Packs the per-frame parameters of `GPUWaveRefraction`:
 * `[cellSize, angularFrequency, waterLevel, minimumDepth, stepSize, deepWaterDepth, arrivalBin, 0]`
 * followed by `[directionColumn, directionRow, weight]` for each of sixteen direction bins. Bins
 * past `directionBinCount` have zero weight.
 */
export function getGPUWaveRefractionParameterValues(
  settings: GPUWaveRefractionSettings,
  grid: GPURasterMetadata,
  target: Float32Array = new Float32Array(GPU_WAVE_REFRACTION_PARAMETER_LENGTH)
): Float32Array {
  const id = WAVE_REFRACTION_ID;
  validateParameterTarget(id, target, GPU_WAVE_REFRACTION_PARAMETER_LENGTH);
  const cellSize = validateWaveRefractionGrid(id, grid);
  validateFiniteNumber(id, 'period', settings.period, Number.MIN_VALUE);
  validateFiniteNumber(id, 'directionFromDegrees', settings.directionFromDegrees);
  const directionBinCount = settings.directionBinCount ?? 1;
  validateCapacity(
    id,
    'directionBinCount',
    directionBinCount,
    1,
    GPU_WAVE_REFRACTION_MAXIMUM_DIRECTION_BINS
  );
  if (settings.spreadingExponent !== undefined) {
    validateFiniteNumber(id, 'spreadingExponent', settings.spreadingExponent, Number.MIN_VALUE);
  }
  const waterLevel = settings.waterLevel ?? 0;
  const minimumDepth = settings.minimumDepth ?? GPU_WAVE_REFRACTION_DEFAULT_MINIMUM_DEPTH;
  const stepSize = settings.stepSize ?? GPU_WAVE_REFRACTION_DEFAULT_STEP_SIZE;
  const deepWaterDepth =
    settings.deepWaterDepth ??
    GPU_WAVE_REFRACTION_DEEP_WATER_DEPTH_FRACTION * getDeepWaterWavelength(settings.period);
  validateFiniteNumber(id, 'waterLevel', waterLevel);
  validateFiniteNumber(id, 'minimumDepth', minimumDepth, WAVE_MINIMUM_DISPERSION_DEPTH);
  // A grid coordinate near the far edge has a float32 spacing of about the side over 2^23. A
  // shorter step than 64 of those would be rounded away or badly quantized.
  validateFiniteNumber(
    id,
    'stepSize',
    stepSize,
    Math.max(grid.width, grid.height) / WAVE_REFRACTION_STEPS_PER_COORDINATE,
    1
  );
  validateFiniteNumber(id, 'deepWaterDepth', deepWaterDepth, 0);

  target.fill(0, 0, GPU_WAVE_REFRACTION_PARAMETER_LENGTH);
  target[WAVE_REFRACTION_SLOTS.cellSize] = cellSize;
  target[WAVE_REFRACTION_SLOTS.angularFrequency] = (2 * Math.PI) / settings.period;
  target[WAVE_REFRACTION_SLOTS.waterLevel] = waterLevel;
  target[WAVE_REFRACTION_SLOTS.minimumDepth] = minimumDepth;
  target[WAVE_REFRACTION_SLOTS.stepSize] = stepSize;
  target[WAVE_REFRACTION_SLOTS.deepWaterDepth] = deepWaterDepth;
  const bins = getWaveDirectionBins(settings.spreadingExponent, directionBinCount);
  let arrivalBin = 0;
  bins.forEach((bin, index) => {
    if (Math.abs(bin.offset) < Math.abs(bins[arrivalBin].offset)) arrivalBin = index;
    const travelBearing = settings.directionFromDegrees + 180 + (bin.offset * 180) / Math.PI;
    const [directionColumn, directionRow] = getWaveTravelVector(travelBearing, grid);
    const slot = WAVE_REFRACTION_SLOTS.bins + WAVE_REFRACTION_BIN_STRIDE * index;
    target[slot] = directionColumn;
    target[slot + 1] = directionRow;
    target[slot + 2] = bin.weight;
  });
  target[WAVE_REFRACTION_SLOTS.arrivalBin] = arrivalBin;
  return target;
}
