// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '@luma-contributors/analysis/analysis-core';
import {validateParameterTarget} from '../raster-band-utils';
import {validateWaveRefractionGrid} from './wave-refraction-parameters';

export const WAVE_KINEMATIC_BATHYMETRY_ID = 'wave-kinematic-bathymetry';

/** Smallest and largest analysis window side in pixels. */
export const GPU_WAVE_KINEMATIC_BATHYMETRY_MINIMUM_WINDOW_SIZE = 16;
export const GPU_WAVE_KINEMATIC_BATHYMETRY_MAXIMUM_WINDOW_SIZE = 96;

/** Most candidate directions across the half plane, and most candidate wavelengths. */
export const GPU_WAVE_KINEMATIC_BATHYMETRY_MAXIMUM_DIRECTIONS = 64;
export const GPU_WAVE_KINEMATIC_BATHYMETRY_MAXIMUM_WAVELENGTHS = 32;

/** Default candidate counts: 7.5 degree direction steps and 24 wavelengths. */
export const GPU_WAVE_KINEMATIC_BATHYMETRY_DEFAULT_DIRECTIONS = 24;
export const GPU_WAVE_KINEMATIC_BATHYMETRY_DEFAULT_WAVELENGTHS = 24;

/** Default share of image variance the peak wave must carry. */
export const GPU_WAVE_KINEMATIC_BATHYMETRY_DEFAULT_MINIMUM_QUALITY = 0.05;

/** Default share of window pixels that must hold data in both images. */
export const GPU_WAVE_KINEMATIC_BATHYMETRY_DEFAULT_MINIMUM_VALID_FRACTION = 0.9;

/**
 * Default largest `tanh(k depth)` at which a depth is reported. At 0.9 the depth is 0.23 of the
 * wavelength, and a 5% celerity error already moves the depth by about 30%.
 */
export const GPU_WAVE_KINEMATIC_BATHYMETRY_DEFAULT_MAXIMUM_CELERITY_RATIO = 0.9;

/** Parameter slots read by the kernels. */
export const WAVE_KINEMATIC_BATHYMETRY_SLOTS = {
  pixelSize: 0,
  timeLag: 1,
  minimumWavelength: 2,
  maximumWavelength: 3,
  minimumQuality: 4,
  minimumValidFraction: 5,
  maximumCelerityRatio: 6
} as const;

/** Number of float32 values in the wave-kinematic-bathymetry parameter block. */
export const GPU_WAVE_KINEMATIC_BATHYMETRY_PARAMETER_LENGTH = 8;

/** Settings packed by {@link getGPUWaveKinematicBathymetryParameterValues}. All are per-frame. */
export type GPUWaveKinematicBathymetrySettings = {
  /** Seconds from the first image to the second. Must be positive. */
  timeLag: number;
  /** Must equal the contributor's compiled `windowSize`, in pixels. */
  windowSize: number;
  /** Shortest candidate wavelength in metres. Defaults to six pixels. */
  minimumWavelength?: number;
  /** Longest candidate wavelength in metres. Defaults to half the window side. */
  maximumWavelength?: number;
  /**
   * Smallest share of the window's image variance, 0 to 1, that the peak wave must carry for the
   * window to count. Defaults to 0.05.
   */
  minimumQuality?: number;
  /** Smallest share of window pixels with data in both images. Defaults to 0.9. */
  minimumValidFraction?: number;
  /**
   * Largest ratio of the measured to the deep-water squared phase speed, `c^2 k / g`, at which a
   * depth is reported. The ratio equals `tanh(k depth)`. Defaults to 0.9.
   */
  maximumCelerityRatio?: number;
};

/**
 * Returns the grid of the output of `GPUWaveKinematicBathymetry`: one cell per analysis window, of
 * side `windowStride` pixels, centred on the window.
 */
export function getWaveKinematicBathymetryWindowGrid(
  grid: GPURasterMetadata,
  windowSize: number,
  windowStride: number
): GPURasterMetadata {
  const id = WAVE_KINEMATIC_BATHYMETRY_ID;
  validateWaveRefractionGrid(id, grid);
  validateCapacity(
    id,
    'windowSize',
    windowSize,
    GPU_WAVE_KINEMATIC_BATHYMETRY_MINIMUM_WINDOW_SIZE,
    GPU_WAVE_KINEMATIC_BATHYMETRY_MAXIMUM_WINDOW_SIZE
  );
  validateCapacity(id, 'windowStride', windowStride, 1, windowSize);
  validateRequirement(
    id,
    grid.width >= windowSize && grid.height >= windowSize,
    'grid must be at least one window wide and high'
  );
  const [columnX, , originX, , rowY, originY] = grid.affine;
  const inset = (windowSize - windowStride) / 2;
  return {
    ...grid,
    width: Math.floor((grid.width - windowSize) / windowStride) + 1,
    height: Math.floor((grid.height - windowSize) / windowStride) + 1,
    affine: [
      columnX * windowStride,
      0,
      originX + columnX * inset,
      0,
      rowY * windowStride,
      originY + rowY * inset
    ]
  };
}

/**
 * Number of bins of the projection of a window on a direction: the window diagonal in pixels,
 * rounded up, with one spare bin for the linear deposit.
 *
 * @internal
 */
export function getWaveKinematicBathymetryBinCount(windowSize: number): number {
  return 2 * Math.ceil((windowSize / 2) * Math.SQRT2) + 2;
}

/**
 * Packs the per-frame parameters of `GPUWaveKinematicBathymetry`:
 * `[pixelSize, timeLag, minimumWavelength, maximumWavelength, minimumQuality,
 * minimumValidFraction, maximumCelerityRatio, 0]`.
 */
export function getGPUWaveKinematicBathymetryParameterValues(
  settings: GPUWaveKinematicBathymetrySettings,
  grid: GPURasterMetadata,
  target: Float32Array = new Float32Array(GPU_WAVE_KINEMATIC_BATHYMETRY_PARAMETER_LENGTH)
): Float32Array {
  const id = WAVE_KINEMATIC_BATHYMETRY_ID;
  validateParameterTarget(id, target, GPU_WAVE_KINEMATIC_BATHYMETRY_PARAMETER_LENGTH);
  const pixelSize = validateWaveRefractionGrid(id, grid);
  validateCapacity(
    id,
    'windowSize',
    settings.windowSize,
    GPU_WAVE_KINEMATIC_BATHYMETRY_MINIMUM_WINDOW_SIZE,
    GPU_WAVE_KINEMATIC_BATHYMETRY_MAXIMUM_WINDOW_SIZE
  );
  const minimumWavelength = settings.minimumWavelength ?? 6 * pixelSize;
  const maximumWavelength = settings.maximumWavelength ?? (settings.windowSize * pixelSize) / 2;
  const minimumQuality =
    settings.minimumQuality ?? GPU_WAVE_KINEMATIC_BATHYMETRY_DEFAULT_MINIMUM_QUALITY;
  const minimumValidFraction =
    settings.minimumValidFraction ?? GPU_WAVE_KINEMATIC_BATHYMETRY_DEFAULT_MINIMUM_VALID_FRACTION;
  const maximumCelerityRatio =
    settings.maximumCelerityRatio ?? GPU_WAVE_KINEMATIC_BATHYMETRY_DEFAULT_MAXIMUM_CELERITY_RATIO;
  validateFiniteNumber(id, 'timeLag', settings.timeLag, Number.MIN_VALUE);
  // Below four pixels per wave the projection attenuates the wave and its phase is unreliable.
  validateFiniteNumber(id, 'minimumWavelength', minimumWavelength, 4 * pixelSize);
  validateFiniteNumber(
    id,
    'maximumWavelength',
    maximumWavelength,
    minimumWavelength,
    settings.windowSize * pixelSize
  );
  // Compared as the kernel receives them: two limits that round to one float32 leave no range.
  validateRequirement(
    id,
    Math.fround(maximumWavelength) > Math.fround(minimumWavelength),
    'maximumWavelength must exceed minimumWavelength'
  );
  validateFiniteNumber(id, 'minimumQuality', minimumQuality, 0, 1);
  validateFiniteNumber(id, 'minimumValidFraction', minimumValidFraction, Number.MIN_VALUE, 1);
  validateFiniteNumber(id, 'maximumCelerityRatio', maximumCelerityRatio, Number.MIN_VALUE, 0.999);

  target.fill(0, 0, GPU_WAVE_KINEMATIC_BATHYMETRY_PARAMETER_LENGTH);
  target[WAVE_KINEMATIC_BATHYMETRY_SLOTS.pixelSize] = pixelSize;
  target[WAVE_KINEMATIC_BATHYMETRY_SLOTS.timeLag] = settings.timeLag;
  target[WAVE_KINEMATIC_BATHYMETRY_SLOTS.minimumWavelength] = minimumWavelength;
  target[WAVE_KINEMATIC_BATHYMETRY_SLOTS.maximumWavelength] = maximumWavelength;
  target[WAVE_KINEMATIC_BATHYMETRY_SLOTS.minimumQuality] = minimumQuality;
  target[WAVE_KINEMATIC_BATHYMETRY_SLOTS.minimumValidFraction] = minimumValidFraction;
  target[WAVE_KINEMATIC_BATHYMETRY_SLOTS.maximumCelerityRatio] = maximumCelerityRatio;
  return target;
}
