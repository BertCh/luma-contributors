// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {validateFiniteNumber} from '@luma-contributors/analysis/analysis-core';
import {validateParameterTarget} from '../raster-band-utils';
import {getDeepWaterWavelength} from './wave-dispersion';
import {GPU_WAVE_BREAKING_DEFAULT_BREAKER_INDEX} from './wave-breaking-parameters';
import {
  GPU_WAVE_REFRACTION_DEFAULT_MINIMUM_DEPTH,
  validateWaveRefractionGrid
} from './wave-refraction-parameters';

export const SURF_ZONE_METRICS_ID = 'surf-zone-metrics';

/** Parameter slots read by the kernels. */
export const SURF_ZONE_METRICS_SLOTS = {
  cellSize: 0,
  waterLevel: 1,
  minimumDepth: 2,
  breakerIndex: 3,
  deepWaterWavelength: 4
} as const;

/** Number of float32 values in the surf-zone-metrics parameter block. */
export const GPU_SURF_ZONE_METRICS_PARAMETER_LENGTH = 8;

/** Settings packed by {@link getGPUSurfZoneMetricsParameterValues}. All are per-frame. */
export type GPUSurfZoneMetricsSettings = {
  /** Wave period in seconds that sets the deep-water wavelength of the Iribarren number. */
  period: number;
  /** Still-water level in the units and datum of the elevation band. Defaults to 0. */
  waterLevel?: number;
  /** Water depth below which a cell is dry. Defaults to 0.25. */
  minimumDepth?: number;
  /** Ratio of root-mean-square wave height to depth at saturation. Defaults to 0.42. */
  breakerIndex?: number;
};

/**
 * Packs the per-frame parameters of `GPUSurfZoneMetrics`:
 * `[cellSize, waterLevel, minimumDepth, breakerIndex, deepWaterWavelength, 0, 0, 0]`.
 */
export function getGPUSurfZoneMetricsParameterValues(
  settings: GPUSurfZoneMetricsSettings,
  grid: GPURasterMetadata,
  target: Float32Array = new Float32Array(GPU_SURF_ZONE_METRICS_PARAMETER_LENGTH)
): Float32Array {
  const id = SURF_ZONE_METRICS_ID;
  validateParameterTarget(id, target, GPU_SURF_ZONE_METRICS_PARAMETER_LENGTH);
  const cellSize = validateWaveRefractionGrid(id, grid);
  const waterLevel = settings.waterLevel ?? 0;
  const minimumDepth = settings.minimumDepth ?? GPU_WAVE_REFRACTION_DEFAULT_MINIMUM_DEPTH;
  const breakerIndex = settings.breakerIndex ?? GPU_WAVE_BREAKING_DEFAULT_BREAKER_INDEX;
  validateFiniteNumber(id, 'period', settings.period, Number.MIN_VALUE);
  // The kernel divides by the wavelength, so the value it receives must be positive and finite.
  const deepWaterWavelength = getDeepWaterWavelength(settings.period);
  validateFiniteNumber(
    id,
    'deep-water wavelength of period',
    deepWaterWavelength,
    Number.MIN_VALUE
  );
  validateFiniteNumber(id, 'waterLevel', waterLevel);
  validateFiniteNumber(id, 'minimumDepth', minimumDepth, Number.MIN_VALUE);
  validateFiniteNumber(id, 'breakerIndex', breakerIndex, Number.MIN_VALUE);
  target.fill(0, 0, GPU_SURF_ZONE_METRICS_PARAMETER_LENGTH);
  target[SURF_ZONE_METRICS_SLOTS.cellSize] = cellSize;
  target[SURF_ZONE_METRICS_SLOTS.waterLevel] = waterLevel;
  target[SURF_ZONE_METRICS_SLOTS.minimumDepth] = minimumDepth;
  target[SURF_ZONE_METRICS_SLOTS.breakerIndex] = breakerIndex;
  target[SURF_ZONE_METRICS_SLOTS.deepWaterWavelength] = deepWaterWavelength;
  return target;
}
