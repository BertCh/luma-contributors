// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validatePositiveWaveNumber,
  validateWaveCoefficient,
  validateWaveSpatialGrid
} from './wave-equation-grid';
import {getStableTimeStep} from './wave-mode-frequencies';
import type {WaveGridDescriptor} from './wave-simulation-types';

/** Physical region and resolution used to plan a Cartesian wave grid. */
export interface WaveGridRegionOptions {
  /** Extent along the x axis in metres. */
  width: number;
  /** Extent along the y axis in metres. Omit for a one-dimensional grid. */
  height?: number;
  /** Wave propagation speed in metres per second. */
  waveSpeed: number;
  /** Target upper frequency in hertz for tensile-wave spatial sampling. */
  maximumFrequency: number;
  /** Number of cells per wavelength at maximumFrequency. Defaults to 10. */
  pointsPerWavelength?: number;
  /** Dimensionless multiplier of the stable time step, in (0, 1]. Defaults to 0.95. */
  courantSafetyFactor?: number;
  /** Fourth-order stiffness coefficient in m⁴/s². Defaults to zero. */
  stiffness?: number;
}

/** Optional room-slice resolution settings. Wave speed defaults to 343 m/s. */
export type RoomSliceWaveGridOptions = Partial<
  Omit<WaveGridRegionOptions, 'width' | 'height' | 'maximumFrequency'>
>;

/** Work and field-buffer traffic estimates for an unmasked, stiffness-free wave grid. */
export interface WaveSimulationCost {
  /** Number of cells in the spatial grid. */
  cellCount: number;
  /** Number of integration steps, rounded up to cover the requested simulated duration. */
  stepCount: number;
  /** Total cell updates over the requested simulated duration. */
  cellUpdates: number;
  /** Estimated field bytes read and written across the grid for one integration step. */
  bytesPerSubmissionStep: number;
}

/**
 * Sizes a uniform grid using `waveSpeed / (maximumFrequency * pointsPerWavelength)` metres per
 * cell. Rounds each requested extent up to a whole number of cells and selects a CFL-limited
 * time step in seconds, accounting for any specified stiffness.
 */
export function createWaveGridForRegion(options: WaveGridRegionOptions): WaveGridDescriptor {
  const id = 'createWaveGridForRegion';
  const {
    width,
    height,
    waveSpeed,
    maximumFrequency,
    pointsPerWavelength = 10,
    courantSafetyFactor = 0.95,
    stiffness = 0
  } = options;
  validatePositiveWaveNumber(id, 'width', width);
  if (height !== undefined) validatePositiveWaveNumber(id, 'height', height);
  validatePositiveWaveNumber(id, 'waveSpeed', waveSpeed);
  validatePositiveWaveNumber(id, 'maximumFrequency', maximumFrequency);
  validatePositiveWaveNumber(id, 'pointsPerWavelength', pointsPerWavelength);

  const cellSize = waveSpeed / (maximumFrequency * pointsPerWavelength);
  const spatialGrid: Omit<WaveGridDescriptor, 'timeStep'> = {
    dimensions: height === undefined ? 1 : 2,
    cellCountX: Math.ceil(width / cellSize),
    cellCountY: height === undefined ? 1 : Math.ceil(height / cellSize),
    cellSize,
    waveSpeed
  };
  const timeStep = getStableTimeStep(
    spatialGrid,
    {stiffness, damping: 0, boundary: 'free'},
    courantSafetyFactor
  );
  return {...spatialGrid, timeStep};
}

/**
 * Sizes a horizontal 2D room slice with a target upper frequency in hertz. Defaults to air at
 * 343 m/s, with ten cells per wavelength and a Courant safety factor of 0.95.
 */
export function createRoomSliceWaveGrid(
  room: {
    /** Interior room width in metres, mapped to the x axis. */
    width: number;
    /** Interior room depth in metres, mapped to the y axis. */
    depth: number;
  },
  maximumFrequency: number,
  options: RoomSliceWaveGridOptions = {}
): WaveGridDescriptor {
  const {waveSpeed = 343, ...resolution} = options;
  return createWaveGridForRegion({
    ...resolution,
    width: room.width,
    height: room.depth,
    waveSpeed,
    maximumFrequency
  });
}

/**
 * Estimates the number of cell updates needed to cover `simulatedSeconds` and the field traffic
 * for one time step. For an unmasked, stiffness-free 2D interior cell, the GPU kernel reads five
 * current float32 samples (centre and four neighbours) and one previous sample, about 24 bytes
 * of reads, and writes one float32 sample to the previous buffer, for 28 bytes total. In 1D there
 * are two fewer neighbour reads, for 20 bytes total.
 *
 * This memory-bandwidth estimate counts logical field traffic before cache reuse and edge effects.
 * It excludes the shared damping read, strike and initialization passes, masks, and stiffness scratch.
 */
export function estimateWaveSimulationCost(
  grid: WaveGridDescriptor,
  simulatedSeconds: number
): WaveSimulationCost {
  const id = 'estimateWaveSimulationCost';
  const cellCount = validateWaveSpatialGrid(id, grid);
  validatePositiveWaveNumber(id, 'grid.timeStep', grid.timeStep);
  validateWaveCoefficient(id, 'simulatedSeconds', simulatedSeconds);
  const stepCount = Math.ceil(simulatedSeconds / grid.timeStep);
  const cellUpdates = cellCount * stepCount;
  if (!Number.isSafeInteger(cellUpdates)) {
    throw new Error(`${id} cellUpdates must fit in a safe integer; received ${cellUpdates}`);
  }
  const fieldSamplesPerCell = 2 * grid.dimensions + 3;
  return {
    cellCount,
    stepCount,
    cellUpdates,
    bytesPerSubmissionStep: cellCount * fieldSamplesPerCell * Float32Array.BYTES_PER_ELEMENT
  };
}
