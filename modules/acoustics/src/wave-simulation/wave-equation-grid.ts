// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {WaveGridDescriptor, WaveSimulationParameters} from './wave-simulation-types';

/** Maximum number of rows in either field. Float32 cell coordinates still have unit resolution. */
export const WAVE_EQUATION_MAXIMUM_CELLS = 2 ** 24;

/** Maximum even time steps per submission, bounding the graph to 1,026 nodes with stiffness. */
export const WAVE_EQUATION_MAXIMUM_STEPS_PER_SUBMISSION = 512;

/** Default sponge thickness, in cells measured inward from each edge. */
export const WAVE_EQUATION_DEFAULT_ABSORBING_LAYER_CELLS = 8;

/** Maximum sponge damping multiplied by the time step, a dimensionless quantity. */
export const WAVE_EQUATION_SPONGE_DAMPING_TIME_PRODUCT = 0.5;

/** Margin below the marginally stable von Neumann endpoint. */
const STABILITY_MARGIN = 1 - 1e-9;

/** Shared positive finite range for the lattice and continuous-mode parameters. */
export function validatePositiveWaveNumber(id: string, name: string, value: number): void {
  if (!(value > 0 && Number.isFinite(value))) {
    throw new Error(`${id} ${name} must be in (0, Infinity); received ${value}`);
  }
}

/** Checks the grid's spatial descriptor before deriving bounds or allocating fields. */
export function validateWaveSpatialGrid(
  id: string,
  grid: Omit<WaveGridDescriptor, 'timeStep'>
): number {
  const {dimensions, cellCountX, cellCountY, cellSize, waveSpeed} = grid;
  if (dimensions !== 1 && dimensions !== 2) {
    throw new Error(`${id} grid.dimensions must be 1 or 2; received ${dimensions}`);
  }
  for (const [name, value, maximum] of [
    ['grid.cellCountX', cellCountX, WAVE_EQUATION_MAXIMUM_CELLS],
    ['grid.cellCountY', cellCountY, dimensions === 1 ? 1 : WAVE_EQUATION_MAXIMUM_CELLS],
    ['grid.cellCountX * grid.cellCountY', cellCountX * cellCountY, WAVE_EQUATION_MAXIMUM_CELLS]
  ] as const) {
    if (!(Number.isInteger(value) && value >= 1 && value <= maximum)) {
      throw new Error(`${id} ${name} must be an integer in [1, ${maximum}]; received ${value}`);
    }
  }
  validatePositiveWaveNumber(id, 'grid.cellSize', cellSize);
  validatePositiveWaveNumber(id, 'grid.waveSpeed', waveSpeed);
  return cellCountX * cellCountY;
}

/** Checks a finite nonnegative physical coefficient. */
export function validateWaveCoefficient(id: string, name: string, value: number): void {
  if (!(value >= 0 && Number.isFinite(value))) {
    throw new Error(`${id} ${name} must be finite and nonnegative; received ${value}`);
  }
}

/** Checks a dissipative coefficient, optionally requiring a finite float32 encoding. */
export function validateWaveLossCoefficient(
  id: string,
  name: string,
  value: number,
  requireFloat32 = false
): void {
  if (!(value >= 0 && Number.isFinite(requireFloat32 ? Math.fround(value) : value))) {
    const precision = requireFloat32 ? ' and fit in float32' : '';
    throw new RangeError(
      `${id} ${name} must be finite and nonnegative${precision}; received ${value}`
    );
  }
}

/** Checks a damping rate and, when available, the scaled coefficient used by the GPU. */
export function validateWaveDamping(
  id: string,
  name: string,
  damping: number,
  timeStep?: number
): void {
  validateWaveLossCoefficient(id, name, damping, true);
  if (timeStep !== undefined) {
    const encodedTimeStep = Math.fround(timeStep);
    if (!(encodedTimeStep > 0 && Number.isFinite(encodedTimeStep))) {
      throw new RangeError(
        `${id} timeStep must round to a positive finite float32; received ${timeStep}`
      );
    }
    // Centred damping preserves the undamped time-step bound for every nonnegative d.
    // Only float32 overflow limits d = damping * timeStep in the shader.
    const encodedDamping = Math.fround(damping);
    if (!Number.isFinite(Math.fround(encodedDamping * encodedTimeStep))) {
      throw new RangeError(
        `${id} ${name} * timeStep must fit in finite float32; received ${damping * timeStep}`
      );
    }
  }
}

function validateWaveShaderCoefficient(id: string, name: string, value: number): void {
  const encoded = Math.fround(value);
  if (!(encoded > 0 && Number.isFinite(encoded))) {
    throw new Error(`${id} ${name} must round to a positive, finite float32; received ${value}`);
  }
}

/** Computes the positive time-step bound in seconds for a validated spatial grid. */
export function getMaximumWaveTimeStep(
  grid: Omit<WaveGridDescriptor, 'timeStep'>,
  stiffness: number
): number {
  const {dimensions, cellSize, waveSpeed} = grid;
  const maximumStencilEigenvalue = 4 * dimensions;
  // Factor the square root to avoid squaring c or 1/h^2 before taking the stability bound.
  const tensileRate = (waveSpeed / cellSize) * Math.sqrt(maximumStencilEigenvalue);
  const stiffnessRate = (Math.sqrt(stiffness) / cellSize / cellSize) * maximumStencilEigenvalue;
  return (2 * Math.sqrt(STABILITY_MARGIN)) / Math.hypot(tensileRate, stiffnessRate);
}

/** Validates the full grid and physics shared by the CPU and GPU execution forms. */
export function validateWaveGrid(
  id: string,
  grid: WaveGridDescriptor,
  simulation: WaveSimulationParameters,
  absorbingLayerCells: number
) {
  const cellCount = validateWaveSpatialGrid(id, grid);
  const {stiffness, damping, boundary} = simulation;
  validateWaveCoefficient(id, 'simulation.stiffness', stiffness);
  if (boundary !== 'fixed' && boundary !== 'free' && boundary !== 'absorbing') {
    throw new Error(`${id} simulation.boundary must be fixed, free, or absorbing`);
  }
  if (
    !Number.isInteger(absorbingLayerCells) ||
    absorbingLayerCells < 1 ||
    absorbingLayerCells > WAVE_EQUATION_MAXIMUM_CELLS
  ) {
    throw new Error(
      `${id} absorbingLayerCells must be an integer in [1, ${WAVE_EQUATION_MAXIMUM_CELLS}]`
    );
  }
  const limit = getMaximumWaveTimeStep(grid, stiffness);
  if (!(grid.timeStep > 0 && Number.isFinite(grid.timeStep) && grid.timeStep <= limit)) {
    throw new Error(
      `${id} grid.timeStep must be in (0, ${limit}] seconds (wave stability limit); received ${grid.timeStep}`
    );
  }
  const {cellSize, timeStep, waveSpeed} = grid;
  const timeStepPerCell = timeStep / cellSize;
  const waveFactor = (waveSpeed * timeStepPerCell) ** 2;
  const stiffnessFactor = stiffness === 0 ? 0 : (Math.sqrt(stiffness) * timeStepPerCell) ** 2;
  const inverseCellSizeSquared = stiffness === 0 ? 0 : (1 / cellSize) ** 2;
  validateWaveDamping(id, 'simulation.damping', damping, timeStep);
  validateWaveShaderCoefficient(id, 'grid.waveSpeed (scaled tensile coefficient)', waveFactor);
  if (stiffness > 0) {
    validateWaveShaderCoefficient(id, 'simulation.stiffness (scaled coefficient)', stiffnessFactor);
    validateWaveShaderCoefficient(
      id,
      'grid.cellSize (inverse squared spacing)',
      inverseCellSizeSquared
    );
  }
  return {cellCount, waveFactor, stiffnessFactor, inverseCellSizeSquared};
}

/** Validates time levels that begin and end in the same buffers after a submission. */
export function validateWaveSubmissionSteps(id: string, stepCount: number): void {
  if (
    !Number.isInteger(stepCount) ||
    stepCount < 2 ||
    stepCount > WAVE_EQUATION_MAXIMUM_STEPS_PER_SUBMISSION ||
    stepCount % 2 !== 0
  ) {
    throw new Error(
      `${id} stepCount must be an even integer in [2, ${WAVE_EQUATION_MAXIMUM_STEPS_PER_SUBMISSION}]`
    );
  }
}
