// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateFiniteNumber, validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {validateParameterTarget} from '../raster-band-utils';
import {GPU_WAVE_REFRACTION_DEFAULT_MINIMUM_DEPTH} from './wave-refraction-parameters';

export const WAVE_BREAKING_ID = 'wave-breaking';

/**
 * Most wave trains one contributor combines. Each has one parameter word and one accumulation
 * node; four cover a primary swell, a secondary swell, a tertiary swell and the wind sea.
 */
export const GPU_WAVE_BREAKING_MAXIMUM_COMPONENTS = 4;

/** Parameter slots read by the kernels. */
export const WAVE_BREAKING_SLOTS = {
  waterLevel: 0,
  minimumDepth: 1,
  breakerIndex: 2,
  /** First of one boundary significant height per component. */
  heights: 4
} as const;

/** Number of float32 values in the wave-breaking parameter block. */
export const GPU_WAVE_BREAKING_PARAMETER_LENGTH =
  WAVE_BREAKING_SLOTS.heights + GPU_WAVE_BREAKING_MAXIMUM_COMPONENTS;

/**
 * Default ratio of root-mean-square height to depth in a saturated surf zone, the field value of
 * Thornton and Guza (1982).
 */
export const GPU_WAVE_BREAKING_DEFAULT_BREAKER_INDEX = 0.42;

/** Exponent of the Thornton and Guza (1983) breaking-fraction weighting. */
export const WAVE_BREAKING_FRACTION_EXPONENT = 4;

/** Settings packed by {@link getGPUWaveBreakingParameterValues}. All are per-frame. */
export type GPUWaveBreakingSettings = {
  /**
   * Significant height of each component on the open boundary, in metres, in component order.
   * A zero height removes a component.
   */
  heights: readonly number[];
  /** Still-water level in the units and datum of the elevation band. Defaults to 0. */
  waterLevel?: number;
  /** Water depth below which a cell is dry. Defaults to 0.25. */
  minimumDepth?: number;
  /** Saturated ratio of root-mean-square height to depth. Defaults to 0.42. */
  breakerIndex?: number;
};

/**
 * Packs the per-frame parameters of `GPUWaveBreaking`:
 * `[waterLevel, minimumDepth, breakerIndex, 0, height0, height1, height2, height3]`.
 */
export function getGPUWaveBreakingParameterValues(
  settings: GPUWaveBreakingSettings,
  target: Float32Array = new Float32Array(GPU_WAVE_BREAKING_PARAMETER_LENGTH)
): Float32Array {
  const id = WAVE_BREAKING_ID;
  validateParameterTarget(id, target, GPU_WAVE_BREAKING_PARAMETER_LENGTH);
  validateRequirement(
    id,
    settings.heights.length >= 1 && settings.heights.length <= GPU_WAVE_BREAKING_MAXIMUM_COMPONENTS,
    `heights must contain 1 to ${GPU_WAVE_BREAKING_MAXIMUM_COMPONENTS} values`
  );
  const waterLevel = settings.waterLevel ?? 0;
  const minimumDepth = settings.minimumDepth ?? GPU_WAVE_REFRACTION_DEFAULT_MINIMUM_DEPTH;
  const breakerIndex = settings.breakerIndex ?? GPU_WAVE_BREAKING_DEFAULT_BREAKER_INDEX;
  validateFiniteNumber(id, 'waterLevel', waterLevel);
  validateFiniteNumber(id, 'minimumDepth', minimumDepth, Number.MIN_VALUE);
  validateFiniteNumber(id, 'breakerIndex', breakerIndex, Number.MIN_VALUE);
  target.fill(0, 0, GPU_WAVE_BREAKING_PARAMETER_LENGTH);
  target[WAVE_BREAKING_SLOTS.waterLevel] = waterLevel;
  target[WAVE_BREAKING_SLOTS.minimumDepth] = minimumDepth;
  target[WAVE_BREAKING_SLOTS.breakerIndex] = breakerIndex;
  settings.heights.forEach((height, component) => {
    validateFiniteNumber(id, `heights[${component}]`, height, 0);
    target[WAVE_BREAKING_SLOTS.heights + component] = height;
  });
  return target;
}
