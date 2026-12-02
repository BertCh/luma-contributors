// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '@luma-contributors/analysis/analysis-core';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateRasterGrid, validateRasterGridOrthogonal} from '../raster-band-utils';
import {snapshotRasterGrid} from '../raster-grid/raster-construction-snapshot';

/** Two velocity words per cell fit in one baseline WebGPU storage binding. */
export const GPU_ACOUSTIC_WAVE_MAXIMUM_CELL_COUNT = 2 ** 24;
/** Each requested time step can add up to six command nodes. */
export const GPU_ACOUSTIC_WAVE_MAXIMUM_STEP_COUNT = 1024;
/** A float32 waveform table fits in one baseline WebGPU storage binding. */
export const GPU_ACOUSTIC_WAVE_MAXIMUM_WAVEFORM_VALUE_COUNT = 2 ** 25;
/** Keeps the static location table for each sparse pass small. */
export const GPU_ACOUSTIC_WAVE_MAXIMUM_POINT_COUNT = 256;
/** Bounds phase accumulation of the second-order stencil over the modeled interval. */
export const GPU_ACOUSTIC_WAVE_MAXIMUM_PROPAGATION_WAVELENGTHS = 16;
/** The shortest declared wavelength must span this many cells on both raster axes. */
export const GPU_ACOUSTIC_WAVE_MINIMUM_CELLS_PER_WAVELENGTH = 16;
/** Bounds the persistent sample cursor and the associated waveform indices. */
export const GPU_ACOUSTIC_WAVE_MAXIMUM_ELAPSED_STEPS = 2 ** 24;

/** Float32 packet holding the column Courant coefficient, row coefficient and sponge width. */
export const GPU_ACOUSTIC_WAVE_PARAMETER_LENGTH = 3;
export const ACOUSTIC_WAVE_PARAMETER_SLOTS = {
  columnCourant: 0,
  rowCourant: 1,
  spongeWidth: 2
} as const;

/** Leaves ample float32 headroom for gradients, divergence and injected pressure. */
export const GPU_ACOUSTIC_WAVE_MAXIMUM_AMPLITUDE = 2 ** 100;

export const ACOUSTIC_WAVE_ID = 'acoustic-wave-field';
/** Normal speed and reciprocal ranges leave room for float32 normalization. */
const MINIMUM_SOUND_SPEED = 2 ** -32;
const MAXIMUM_SOUND_SPEED = 2 ** 32;
/** Relative squared speeds remain comfortably normal throughout the stencil. */
const MINIMUM_RELATIVE_SPEED = 2 ** -16;
const MINIMUM_NORMAL_FLOAT32 = 2 ** -126;

export type GPUAcousticWaveFieldSettings = {
  /** Fixed simulation interval in seconds. */
  timeStep: number;
  /** Minimum calibrated speed in native affine distance units per second. */
  minimumSoundSpeed: number;
  /** Maximum calibrated speed in native affine distance units per second. */
  maximumSoundSpeed: number;
  /** Highest modeled frequency in Hz. Include the useful upper band of each source waveform. */
  maximumFrequency: number;
  /** Maximum cumulative propagation distance in shortest modeled wavelengths. Defaults to 16. */
  maximumPropagationWavelengths?: number;
};

export type GPUAcousticWaveFieldFrameSettings = {
  /** Sponge width in cells. Zero selects a reflecting outer edge. */
  spongeWidth: number;
  /** Active affine in the declared grid's units and raster order. Defaults to the declared affine. */
  affine?: GPURasterMetadata['affine'];
};

export function captureAcousticWaveGrid(id: string, grid: GPURasterMetadata): GPURasterMetadata {
  validateRequirement(id, grid != null, 'grid must supply dimensions and an affine');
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
    Array.isArray(captured.affine) && captured.affine.length === 6,
    'grid affine must be six finite values'
  );
  return snapshotRasterGrid(captured);
}

/**
 * Packs active affine metrics and sponge width for a caller-owned GPUParameterBuffer.
 * Use the same wave settings and reference grid as at construction. The reference grid defines
 * the minimum spacings on each axis; any active affine must also satisfy the dispersion bound.
 */
export function getGPUAcousticWaveFieldParameterValues(
  settings: GPUAcousticWaveFieldSettings,
  grid: GPURasterMetadata,
  frame: GPUAcousticWaveFieldFrameSettings
): Float32Array {
  const id = ACOUSTIC_WAVE_ID;
  const referenceGrid = captureAcousticWaveGrid(id, grid);
  validateRasterGrid(id, referenceGrid);
  const plan = getAcousticWavePlan(id, referenceGrid, settings);
  validateRequirement(id, frame != null, 'frame must supply spongeWidth');
  const {affine, spongeWidth} = frame;
  validateCapacity(id, 'spongeWidth', spongeWidth, 0, plan.maximumSpongeWidth);
  if (affine === undefined) {
    return new Float32Array([plan.maximumColumnCourant, plan.maximumRowCourant, spongeWidth]);
  }

  const activeGrid = captureAcousticWaveGrid(id, {...referenceGrid, affine});
  validateRasterGrid(id, activeGrid);
  const active = getAcousticWaveMetrics(id, activeGrid, plan.speedTimeStep, plan.maximumSpacing);
  validateRequirement(
    id,
    active.columnSpacing >= plan.columnSpacing && active.rowSpacing >= plan.rowSpacing,
    'active grid.affine column and row spacings must be at least the declared grid spacings'
  );
  return new Float32Array([active.columnCourant, active.rowCourant, spongeWidth]);
}

export function getAcousticWavePlan(
  id: string,
  grid: GPURasterMetadata,
  settings: GPUAcousticWaveFieldSettings
) {
  const {
    timeStep,
    maximumFrequency,
    minimumSoundSpeed: requestedMinimumSoundSpeed,
    maximumSoundSpeed: requestedMaximumSoundSpeed
  } = settings;
  const maximumPropagationWavelengths =
    settings.maximumPropagationWavelengths ?? GPU_ACOUSTIC_WAVE_MAXIMUM_PROPAGATION_WAVELENGTHS;
  validateFiniteNumber(id, 'timeStep', timeStep, MINIMUM_NORMAL_FLOAT32);
  validateFiniteNumber(id, 'maximumFrequency', maximumFrequency, MINIMUM_NORMAL_FLOAT32);
  validateFiniteNumber(
    id,
    'maximumPropagationWavelengths',
    maximumPropagationWavelengths,
    MINIMUM_NORMAL_FLOAT32,
    GPU_ACOUSTIC_WAVE_MAXIMUM_PROPAGATION_WAVELENGTHS
  );
  validateFiniteNumber(
    id,
    'minimumSoundSpeed',
    requestedMinimumSoundSpeed,
    MINIMUM_SOUND_SPEED,
    MAXIMUM_SOUND_SPEED
  );
  const minimumSoundSpeed = Math.fround(requestedMinimumSoundSpeed);
  validateFiniteNumber(
    id,
    'maximumSoundSpeed',
    requestedMaximumSoundSpeed,
    minimumSoundSpeed,
    MAXIMUM_SOUND_SPEED
  );
  const maximumSoundSpeed = Math.fround(requestedMaximumSoundSpeed);
  validateRequirement(
    id,
    minimumSoundSpeed >= maximumSoundSpeed * MINIMUM_RELATIVE_SPEED,
    `minimumSoundSpeed / maximumSoundSpeed must be at least ${MINIMUM_RELATIVE_SPEED}`
  );

  const speedTimeStep = maximumSoundSpeed * timeStep;
  const maximumSpacing =
    minimumSoundSpeed / (maximumFrequency * GPU_ACOUSTIC_WAVE_MINIMUM_CELLS_PER_WAVELENGTH);
  const {columnSpacing, rowSpacing, columnCourant, rowCourant} = getAcousticWaveMetrics(
    id,
    grid,
    speedTimeStep,
    maximumSpacing
  );

  const wavelengthStepLimit = Math.floor(
    maximumPropagationWavelengths / (maximumFrequency * timeStep)
  );
  validateRequirement(
    id,
    wavelengthStepLimit >= 1,
    'maximumPropagationWavelengths / (maximumFrequency * timeStep) floored to steps must be at least 1'
  );
  const maximumElapsedSteps = Math.min(
    wavelengthStepLimit,
    GPU_ACOUSTIC_WAVE_MAXIMUM_ELAPSED_STEPS
  );
  return {
    minimumSoundSpeed,
    maximumSoundSpeed,
    speedTimeStep,
    columnSpacing,
    rowSpacing,
    maximumSpacing,
    minimumCourant: Math.max(MINIMUM_NORMAL_FLOAT32, Math.fround(speedTimeStep / maximumSpacing)),
    maximumColumnCourant: columnCourant,
    maximumRowCourant: rowCourant,
    maximumSpongeWidth: Math.floor(Math.min(grid.width, grid.height) / 2),
    maximumElapsedSteps,
    propagationLimitsRun: wavelengthStepLimit === maximumElapsedSteps,
    cursorLimitsRun: GPU_ACOUSTIC_WAVE_MAXIMUM_ELAPSED_STEPS === maximumElapsedSteps
  };
}

function getAcousticWaveMetrics(
  id: string,
  grid: GPURasterMetadata,
  speedTimeStep: number,
  maximumSpacing: number
) {
  validateRasterGridOrthogonal(id, grid);
  const [columnEast, rowEast, , columnNorth, rowNorth] = grid.affine;
  const columnSpacing = Math.hypot(columnEast, columnNorth);
  const rowSpacing = Math.hypot(rowEast, rowNorth);
  const columnCourant = speedTimeStep / columnSpacing;
  const rowCourant = speedTimeStep / rowSpacing;
  const packedColumnCourant = Math.fround(columnCourant);
  const packedRowCourant = Math.fround(rowCourant);
  validateRequirement(
    id,
    Math.hypot(columnCourant, rowCourant) <= 1 &&
      Math.hypot(packedColumnCourant, packedRowCourant) <= 1,
    'timeStep, maximumSoundSpeed and grid.affine must satisfy the 2D CFL limit c · dt · hypot(1/columnSpacing, 1/rowSpacing) <= 1'
  );
  validateFiniteNumber(
    id,
    'timeStep, maximumSoundSpeed and grid.affine column Courant coefficient',
    columnCourant,
    MINIMUM_NORMAL_FLOAT32
  );
  validateFiniteNumber(
    id,
    'timeStep, maximumSoundSpeed and grid.affine row Courant coefficient',
    rowCourant,
    MINIMUM_NORMAL_FLOAT32
  );
  validateRequirement(
    id,
    Math.max(columnSpacing, rowSpacing) <= maximumSpacing,
    `maximumFrequency, minimumSoundSpeed and grid.affine must allow at least ${GPU_ACOUSTIC_WAVE_MINIMUM_CELLS_PER_WAVELENGTH} cells per shortest wavelength on both axes`
  );

  return {
    columnSpacing,
    rowSpacing,
    columnCourant: packedColumnCourant,
    rowCourant: packedRowCourant
  };
}

export type GPURickerWaveletSettings = {
  /** Sample interval in seconds. The first sample is at timeStep, the last at sampleCount · timeStep. */
  timeStep: number;
  /** Number of pressure increments. */
  sampleCount: number;
  /** Spectral peak in Hz. The Ricker spectrum also has energy above this frequency. */
  peakFrequency: number;
  /** Time of peak pressure in seconds, default 1.5 / peakFrequency. */
  peakTime?: number;
  /** Signed peak amplitude in pressure units, default 1. */
  amplitude?: number;
};

/** Samples a Ricker (Mexican hat) pressure waveform for one acoustic source. */
export function createGPURickerWavelet(settings: GPURickerWaveletSettings): Float32Array {
  const {
    timeStep,
    sampleCount,
    peakFrequency,
    peakTime = 1.5 / peakFrequency,
    amplitude = 1
  } = settings;
  const id = ACOUSTIC_WAVE_ID;
  validateFiniteNumber(id, 'wavelet.timeStep', timeStep, MINIMUM_NORMAL_FLOAT32);
  validateFiniteNumber(id, 'wavelet.peakFrequency', peakFrequency, MINIMUM_NORMAL_FLOAT32);
  validateCapacity(
    id,
    'wavelet.sampleCount',
    sampleCount,
    1,
    GPU_ACOUSTIC_WAVE_MAXIMUM_ELAPSED_STEPS
  );
  validateFiniteNumber(id, 'wavelet.peakTime', peakTime, 0);
  validateFiniteNumber(
    id,
    'wavelet.amplitude',
    amplitude,
    -GPU_ACOUSTIC_WAVE_MAXIMUM_AMPLITUDE,
    GPU_ACOUSTIC_WAVE_MAXIMUM_AMPLITUDE
  );
  const waveform = new Float32Array(sampleCount);
  for (let sampleIndex = 0; sampleIndex < sampleCount; sampleIndex++) {
    const phase = Math.PI * peakFrequency * ((sampleIndex + 1) * timeStep - peakTime);
    const phaseSquared = phase * phase;
    waveform[sampleIndex] = amplitude * ((1 - 2 * phaseSquared) * Math.exp(-phaseSquared));
  }
  return waveform;
}
