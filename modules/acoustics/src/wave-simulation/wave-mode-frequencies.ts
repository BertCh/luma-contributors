// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getMaximumWaveTimeStep,
  validatePositiveWaveNumber,
  validateWaveCoefficient,
  validateWaveSpatialGrid
} from './wave-equation-grid';
import type {WaveGridDescriptor, WaveSimulationParameters} from './wave-simulation-types';

/**
 * Returns the dimensionless Courant number `waveSpeed * timeStep / cellSize` and the maximum
 * stable time step in seconds including stiffness. Use the time-step limit to validate stiff grids.
 */
export function getWaveStabilityLimit(
  grid: WaveGridDescriptor,
  parameters: WaveSimulationParameters
): {
  /** Dimensionless propagation distance in cells per step, excluding the stiffness term. */
  courantNumber: number;
  /** Von Neumann time-step limit, in seconds, including a relative margin of 1e-9 in its square. */
  maximumTimeStep: number;
} {
  const id = 'getWaveStabilityLimit';
  validateWaveSpatialGrid(id, grid);
  validateWaveCoefficient(id, 'parameters.stiffness', parameters.stiffness);
  validatePositiveWaveNumber(id, 'grid.timeStep', grid.timeStep);
  return {
    courantNumber: (grid.waveSpeed / grid.cellSize) * grid.timeStep,
    maximumTimeStep: getMaximumWaveTimeStep(grid, parameters.stiffness)
  };
}

/**
 * Returns a stable time step in seconds for a spatial grid and stiffness coefficient.
 * `safetyFactor` is a dimensionless multiplier in (0, 1], defaulting to 0.9.
 */
export function getStableTimeStep(
  grid: Omit<WaveGridDescriptor, 'timeStep'>,
  parameters: WaveSimulationParameters,
  safetyFactor = 0.9
): number {
  const id = 'getStableTimeStep';
  validateWaveSpatialGrid(id, grid);
  validateWaveCoefficient(id, 'parameters.stiffness', parameters.stiffness);
  if (!(safetyFactor > 0 && safetyFactor <= 1)) {
    throw new Error(`${id} safetyFactor must be in (0, 1]; received ${safetyFactor}`);
  }
  const timeStep = getMaximumWaveTimeStep(grid, parameters.stiffness) * safetyFactor;
  validatePositiveWaveNumber(id, 'resulting timeStep', timeStep);
  return timeStep;
}

function validateWaveModeNumber(id: string, name: string, value: number, maximum: number): void {
  if (!(Number.isInteger(value) && value >= 1 && value <= maximum)) {
    throw new Error(`${id} ${name} must be an integer in [1, ${maximum}]; received ${value}`);
  }
}

/**
 * Continuous frequency in hertz of a simply supported string mode (positive integer).
 * Length is in metres, wave speed in metres per second, and stiffness in m⁴/s².
 */
export function getWaveModeFrequency1D(
  length: number,
  waveSpeed: number,
  modeNumber: number,
  stiffness = 0
): number {
  const id = 'getWaveModeFrequency1D';
  validatePositiveWaveNumber(id, 'length', length);
  validatePositiveWaveNumber(id, 'waveSpeed', waveSpeed);
  validateWaveModeNumber(id, 'modeNumber', modeNumber, Number.MAX_SAFE_INTEGER);
  validateWaveCoefficient(id, 'stiffness', stiffness);
  const waveNumber = (Math.PI * modeNumber) / length;
  return (waveNumber * Math.hypot(waveSpeed, Math.sqrt(stiffness) * waveNumber)) / (2 * Math.PI);
}

/**
 * Continuous tensile mode frequency in hertz for a fixed rectangular membrane.
 * Width and height are in metres, wave speed is in metres per second, and mode indices start at 1.
 */
export function getRectangularMembraneModeFrequency(
  width: number,
  height: number,
  waveSpeed: number,
  modeX: number,
  modeY: number
): number {
  const id = 'getRectangularMembraneModeFrequency';
  validatePositiveWaveNumber(id, 'width', width);
  validatePositiveWaveNumber(id, 'height', height);
  validatePositiveWaveNumber(id, 'waveSpeed', waveSpeed);
  validateWaveModeNumber(id, 'modeX', modeX, Number.MAX_SAFE_INTEGER);
  validateWaveModeNumber(id, 'modeY', modeY, Number.MAX_SAFE_INTEGER);
  return (waveSpeed / 2) * Math.hypot(modeX / width, modeY / height);
}

/**
 * Exact undamped leapfrog mode frequency in hertz for a fixed, unmasked grid. Use this as the
 * discrete oracle for convergence checks. Supply one positive integer mode index per axis in x,
 * y order. Each axis has ghost endpoints a distance `(cellCount + 1) * cellSize` apart.
 *
 * For the positive Laplacian eigenvalue λ, cos(ω Δt) = 1 − Δt²(c²λ + κλ²)/2.
 * The equivalent half-angle formula avoids cancellation for low modes on fine grids.
 */
export function getDiscreteWaveModeFrequency(
  grid: WaveGridDescriptor,
  parameters: WaveSimulationParameters,
  modeNumbers: readonly number[]
): number {
  const id = 'getDiscreteWaveModeFrequency';
  const {maximumTimeStep} = getWaveStabilityLimit(grid, parameters);
  if (!(grid.timeStep <= maximumTimeStep)) {
    throw new Error(
      `${id} grid.timeStep must be in (0, ${maximumTimeStep}] seconds (stability limit)`
    );
  }
  if (modeNumbers.length !== grid.dimensions) {
    throw new Error(`${id} modeNumbers must have ${grid.dimensions} entries`);
  }
  const [modeX, modeY] = modeNumbers;
  validateWaveModeNumber(id, 'modeNumbers[0]', modeX, grid.cellCountX);
  let stencilEigenvalue = 4 * Math.sin((modeX * Math.PI) / (2 * (grid.cellCountX + 1))) ** 2;
  if (grid.dimensions === 2) {
    validateWaveModeNumber(id, 'modeNumbers[1]', modeY, grid.cellCountY);
    stencilEigenvalue += 4 * Math.sin((modeY * Math.PI) / (2 * (grid.cellCountY + 1))) ** 2;
  }
  const waveNumber = Math.sqrt(stencilEigenvalue) / grid.cellSize;
  const rate =
    waveNumber * Math.hypot(grid.waveSpeed, Math.sqrt(parameters.stiffness) * waveNumber);
  return Math.asin((grid.timeStep * rate) / 2) / (Math.PI * grid.timeStep);
}
