// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateWaveDamping,
  validateWaveGrid,
  validateWaveSubmissionSteps,
  WAVE_EQUATION_DEFAULT_ABSORBING_LAYER_CELLS,
  WAVE_EQUATION_SPONGE_DAMPING_TIME_PRODUCT
} from './wave-equation-grid';
import type {WaveGridDescriptor, WaveSimulationParameters} from './wave-simulation-types';

/** Two consecutive time levels, each with cellCountX × cellCountY row-major entries. */
export type WaveFieldState = {
  /** Displacement in metres or acoustic pressure in pascals at the current step. */
  current: Float32Array;
  /** Displacement in metres or acoustic pressure in pascals one step earlier. */
  previous: Float32Array;
};

/** Raised-cosine displacement or pressure impulse applied to the current time level. */
export type WaveSourceParameters = {
  /** Centre x coordinate in cells, with integer coordinates at cell centres. */
  sourceX: number;
  /** Centre y coordinate in cells. Ignored for 1D grids. */
  sourceY: number;
  /** Support radius in cells, at least 0.5. */
  sourceRadius: number;
  /** Signed peak displacement in metres or pressure in pascals. Zero disables the strike. */
  sourceAmplitude: number;
};

/** Number of float32 values in one submission's damping and source parameters. */
export const WAVE_EQUATION_PARAMETER_LENGTH = 8;

/**
 * Packs `[damping, sourceX, sourceY, sourceRadius, sourceAmplitude, 0, 0, 0]`.
 * Damping is in inverse seconds. The source defaults to position (0, 0), radius 0.5 cells
 * and zero amplitude. If supplied, `target` has space for at least eight floats.
 */
export function getWaveEquationParameterValues(
  settings: {
    /** Damping rate in inverse seconds. */
    damping: number;
    /** Grid time step in seconds. Supply it to check that the scaled damping fits in float32. */
    timeStep?: number;
  } & Partial<WaveSourceParameters>,
  target = new Float32Array(WAVE_EQUATION_PARAMETER_LENGTH)
): Float32Array {
  const id = 'getWaveEquationParameterValues';
  const {
    damping,
    timeStep,
    sourceX = 0,
    sourceY = 0,
    sourceRadius = 0.5,
    sourceAmplitude = 0
  } = settings;
  validateWaveDamping(id, 'damping', damping, timeStep);
  validateWaveSource(id, sourceX, sourceY, sourceRadius, sourceAmplitude);
  if (!(target instanceof Float32Array && target.length >= WAVE_EQUATION_PARAMETER_LENGTH)) {
    throw new Error(
      `${id} target must have at least ${WAVE_EQUATION_PARAMETER_LENGTH} float32 entries`
    );
  }
  target[0] = damping;
  target[1] = sourceX;
  target[2] = sourceY;
  target[3] = sourceRadius;
  target[4] = sourceAmplitude;
  target.fill(0, 5, WAVE_EQUATION_PARAMETER_LENGTH);
  return target;
}

function validateWaveSource(
  id: string,
  sourceX: number,
  sourceY: number,
  sourceRadius: number,
  sourceAmplitude: number
): void {
  if (!Number.isFinite(Math.fround(sourceX))) {
    throw new Error(`${id} sourceX must fit in finite float32`);
  }
  if (!Number.isFinite(Math.fround(sourceY))) {
    throw new Error(`${id} sourceY must fit in finite float32`);
  }
  if (!(sourceRadius >= 0.5 && Number.isFinite(Math.fround(sourceRadius)))) {
    throw new Error(`${id} sourceRadius must be at least 0.5 cells and fit in finite float32`);
  }
  if (!Number.isFinite(Math.fround(sourceAmplitude))) {
    throw new Error(`${id} sourceAmplitude must fit in finite float32`);
  }
}

type WaveDomainOptions = {
  /** Uniform lattice and time step. */
  grid: WaveGridDescriptor;
  /** Physical coefficients and boundary condition. */
  simulation: WaveSimulationParameters;
  /** Row-major uint32 obstacle mask. Zero is an obstacle and nonzero is a live cell. */
  mask?: Uint32Array;
  /** Sponge thickness in cells. Defaults to 8. Peak extra damping is 0.5 / timeStep. */
  absorbingLayerCells?: number;
};

type WaveSimulatorOptions = WaveDomainOptions & {
  /** Optional initial levels copied at construction. Defaults to a zero field at both times. */
  initialState?: WaveFieldState;
};

type WaveSubmissionOptions = WaveDomainOptions & {
  /** Even number of time steps, between 2 and WAVE_EQUATION_MAXIMUM_STEPS_PER_SUBMISSION. */
  stepCount: number;
  /** Optional packed damping and strike parameters. Otherwise uses simulation.damping and no source. */
  parameters?: Float32Array;
};

/**
 * Allocation-free stepping of a float64, one- or two-dimensional wave field. The grid, mask and
 * initial state are captured when constructed. In absorbing mode the boundary and obstacles are
 * rigid, and a quadratic sponge applies up to 0.5 / timeStep extra damping at grid edges. Centred
 * damping keeps the stability bound independent of the sponge strength.
 */
export class WaveEquationSimulator {
  private readonly cellCountX: number;
  private readonly cellCountY: number;
  private readonly cellCount: number;
  private readonly dimensions: 1 | 2;
  private readonly timeStep: number;
  private readonly waveFactor: number;
  private readonly stiffnessFactor: number;
  private readonly inverseCellSizeSquared: number;
  private readonly damping: number;
  private readonly mask?: Uint32Array;
  private readonly neighbours: Uint32Array;
  private readonly laplacian?: Float64Array;
  private readonly sponge?: Float64Array;
  private current: Float64Array;
  private previous: Float64Array;

  /** Allocates and initializes the solver and its optional stiffness scratch. */
  constructor(options: WaveSimulatorOptions) {
    const id = 'wave-equation';
    const {
      grid,
      simulation,
      mask: inputMask,
      initialState,
      absorbingLayerCells = WAVE_EQUATION_DEFAULT_ABSORBING_LAYER_CELLS
    } = options;
    const {dimensions, cellCountX, cellCountY, timeStep} = grid;
    const {stiffness, boundary, damping} = simulation;
    const {cellCount, waveFactor, stiffnessFactor, inverseCellSizeSquared} = validateWaveGrid(
      id,
      grid,
      simulation,
      absorbingLayerCells
    );
    if (
      inputMask !== undefined &&
      (!(inputMask instanceof Uint32Array) || inputMask.length !== cellCount)
    ) {
      throw new Error(`${id} mask must have ${cellCount} uint32 entries`);
    }
    const mask = inputMask?.slice();
    if (initialState) {
      for (const name of ['current', 'previous'] as const) {
        const field = initialState[name];
        if (!(field instanceof Float32Array) || field.length !== cellCount) {
          throw new Error(`${id} state.${name} must have ${cellCount} float32 entries`);
        }
      }
    }
    this.dimensions = dimensions;
    this.cellCountX = cellCountX;
    this.cellCountY = cellCountY;
    this.cellCount = cellCount;
    this.timeStep = timeStep;
    this.damping = damping;
    this.waveFactor = waveFactor;
    this.stiffnessFactor = stiffnessFactor;
    this.inverseCellSizeSquared = inverseCellSizeSquared;
    this.mask = mask;
    // The extra entry is the shared, zero-valued fixed ghost cell.
    this.current = new Float64Array(cellCount + 1);
    this.previous = new Float64Array(cellCount + 1);
    this.laplacian = stiffness === 0 ? undefined : new Float64Array(cellCount + 1);
    this.sponge = boundary === 'absorbing' ? new Float64Array(cellCount) : undefined;
    const neighbourCount = 2 * dimensions;
    this.neighbours = new Uint32Array(cellCount * neighbourCount);
    for (let y = 0; y < cellCountY; y++) {
      for (let x = 0; x < cellCountX; x++) {
        const index = y * cellCountX + x;
        const offset = index * neighbourCount;
        const ghost = boundary === 'fixed' ? cellCount : index;
        const left = x > 0 && mask?.[index - 1] !== 0 ? index - 1 : ghost;
        const right = x + 1 < cellCountX && mask?.[index + 1] !== 0 ? index + 1 : ghost;
        this.neighbours[offset] = left;
        this.neighbours[offset + 1] = right;
        if (dimensions === 2) {
          const top = y > 0 && mask?.[index - cellCountX] !== 0 ? index - cellCountX : ghost;
          const bottom =
            y + 1 < cellCountY && mask?.[index + cellCountX] !== 0 ? index + cellCountX : ghost;
          this.neighbours[offset + 2] = top;
          this.neighbours[offset + 3] = bottom;
        }
        if (mask?.[index] === 0) continue;
        this.current[index] = initialState?.current[index] ?? 0;
        this.previous[index] = initialState?.previous[index] ?? 0;
        if (this.sponge) {
          const xDistance = Math.min(x, cellCountX - 1 - x);
          const yDistance = Math.min(y, cellCountY - 1 - y);
          const distance = dimensions === 2 ? Math.min(xDistance, yDistance) : xDistance;
          const fraction = Math.max(0, 1 - distance / absorbingLayerCells);
          this.sponge[index] = WAVE_EQUATION_SPONGE_DAMPING_TIME_PRODUCT * fraction ** 2;
        }
      }
    }
  }

  /** Adds a raised-cosine impulse to the current time level, before the next step. */
  strike(sourceParameters: WaveSourceParameters): void {
    const {sourceX, sourceY, sourceRadius, sourceAmplitude} = sourceParameters;
    validateWaveSource('wave-equation', sourceX, sourceY, sourceRadius, sourceAmplitude);
    if (sourceAmplitude === 0) return;
    const {cellCountX, cellCountY, dimensions, current, mask} = this;
    const left = Math.max(0, Math.ceil(sourceX - sourceRadius));
    const right = Math.min(cellCountX - 1, Math.floor(sourceX + sourceRadius));
    const top = dimensions === 1 ? 0 : Math.max(0, Math.ceil(sourceY - sourceRadius));
    const bottom =
      dimensions === 1 ? 0 : Math.min(cellCountY - 1, Math.floor(sourceY + sourceRadius));
    for (let y = top; y <= bottom; y++) {
      const scaledY = dimensions === 1 ? 0 : (y - sourceY) / sourceRadius;
      for (let x = left; x <= right; x++) {
        const index = y * cellCountX + x;
        if (mask?.[index] === 0) continue;
        const scaledX = (x - sourceX) / sourceRadius;
        const distanceSquared = scaledX ** 2 + scaledY ** 2;
        if (distanceSquared < 1) {
          const weight = 0.5 * (1 + Math.cos(Math.PI * Math.sqrt(distanceSquared)));
          current[index] += sourceAmplitude * weight;
        }
      }
    }
  }

  /** Advances a nonnegative integer number of steps, including single steps for audio sampling. */
  step(stepCount: number): void {
    if (!(Number.isSafeInteger(stepCount) && stepCount >= 0)) {
      throw new Error('wave-equation stepCount must be a nonnegative safe integer');
    }
    const {cellCount, dimensions, damping, timeStep, laplacian, sponge, mask, neighbours} = this;
    const {waveFactor, stiffnessFactor, inverseCellSizeSquared} = this;
    const baseDamping = damping * timeStep;
    const baseInverse = 1 / (1 + baseDamping);
    const baseVelocityFactor = 2 * baseInverse - 1;
    const neighbourCount = 2 * dimensions;
    const hasVertical = dimensions === 2;
    let {current, previous} = this;
    for (let step = 0; step < stepCount; step++) {
      if (laplacian) {
        for (let index = 0, offset = 0; index < cellCount; index++, offset += neighbourCount) {
          const centre = current[index];
          let stencil =
            current[neighbours[offset]] - centre + (current[neighbours[offset + 1]] - centre);
          if (hasVertical) {
            stencil +=
              current[neighbours[offset + 2]] - centre + (current[neighbours[offset + 3]] - centre);
          }
          // Cache the unscaled stencil for both forces, matching the GPU scratch layout.
          laplacian[index] = mask?.[index] === 0 ? 0 : stencil;
        }
      }
      for (let index = 0, offset = 0; index < cellCount; index++, offset += neighbourCount) {
        if (mask?.[index] === 0) {
          previous[index] = 0;
          continue;
        }
        const centre = current[index];
        const left = neighbours[offset];
        const right = neighbours[offset + 1];
        let force: number;
        if (laplacian) {
          const stencil = laplacian[index];
          const centreLaplacian = stencil * inverseCellSizeSquared;
          let laplacianStencil =
            laplacian[left] * inverseCellSizeSquared -
            centreLaplacian +
            (laplacian[right] * inverseCellSizeSquared - centreLaplacian);
          if (hasVertical) {
            laplacianStencil +=
              laplacian[neighbours[offset + 2]] * inverseCellSizeSquared -
              centreLaplacian +
              (laplacian[neighbours[offset + 3]] * inverseCellSizeSquared - centreLaplacian);
          }
          force = waveFactor * stencil - stiffnessFactor * laplacianStencil;
        } else {
          let stencil = current[left] - centre + (current[right] - centre);
          if (hasVertical) {
            stencil +=
              current[neighbours[offset + 2]] - centre + (current[neighbours[offset + 3]] - centre);
          }
          force = waveFactor * stencil;
        }
        const inverse = sponge ? 1 / (1 + baseDamping + sponge[index]) : baseInverse;
        const velocityFactor = sponge ? 2 * inverse - 1 : baseVelocityFactor;
        // Equivalent to centred damping in leapfrog, expressed as a displacement increment.
        previous[index] = centre + velocityFactor * (centre - previous[index]) + inverse * force;
      }
      const last = previous;
      previous = current;
      current = last;
    }
    this.current = current;
    this.previous = previous;
  }

  /**
   * Adds a leapfrog right-hand-side pressure increment (Pa, including the squared time step)
   * to the just-computed level after step(1). The caller supplies a four-entry stencil of valid
   * row-major cell indices and nonnegative unit-sum weights, starting at offset in both arrays.
   * The solver normalizes the weights over live cells and applies its centred damping. A
   * stencil with no live weighted cells is silent.
   */
  addSourcePressure(
    cellIndices: Uint32Array,
    weights: Float64Array,
    offset: number,
    pressureIncrement: number
  ): void {
    const {mask, sponge, current} = this;
    const end = offset + 4;
    if (mask) {
      let liveWeight = 0;
      for (let entry = offset; entry < end; entry++) {
        if (mask[cellIndices[entry]] !== 0) liveWeight += weights[entry];
      }
      if (liveWeight === 0) return;
      pressureIncrement /= liveWeight;
    }
    const baseDenominator = 1 + this.damping * this.timeStep;
    for (let entry = offset; entry < end; entry++) {
      const cellIndex = cellIndices[entry];
      const weight = weights[entry];
      if (weight !== 0 && mask?.[cellIndex] !== 0) {
        current[cellIndex] +=
          (pressureIncrement * weight) / (baseDenominator + (sponge?.[cellIndex] ?? 0));
      }
    }
  }

  /** Copies the current time level into the caller's packed float32 target, rounding once. */
  getField(target: Float32Array): void {
    if (!(target instanceof Float32Array && target.length >= this.cellCount)) {
      throw new Error(`wave-equation target must have at least ${this.cellCount} float32 entries`);
    }
    this.copyField(this.current, target);
  }

  /** Samples the current field at integer cell coordinates. The y coordinate defaults to zero. */
  sample(x: number, y = 0): number {
    if (
      !(Number.isInteger(x) && x >= 0 && x < this.cellCountX) ||
      !(Number.isInteger(y) && y >= 0 && y < this.cellCountY)
    ) {
      throw new Error('wave-equation sample coordinates must be integer cells inside the grid');
    }
    return this.current[y * this.cellCountX + x];
  }

  /** Clears both time levels to zero, preserving the configured lattice and mask. */
  reset(): void {
    this.current.fill(0);
    this.previous.fill(0);
  }

  /** Copies both time levels into caller-owned arrays, rounding each once to float32. */
  getState(target: WaveFieldState): void {
    if (target.previous.length !== this.cellCount || target.current.length !== this.cellCount) {
      throw new Error(
        `wave-equation target fields must each have ${this.cellCount} float32 entries`
      );
    }
    this.copyField(this.current, target.current);
    this.copyField(this.previous, target.previous);
  }

  private copyField(field: Float64Array, target: Float32Array): void {
    for (let index = 0; index < this.cellCount; index++) target[index] = field[index];
  }
}

/**
 * Advances a submission from `state`, returning two newly allocated levels. A packed source acts
 * once, on the current level before the first step.
 *
 * What differs from the GPU contributor:
 * - This twin accumulates in float64 and rounds once to float32 at output. The GPU accumulates in
 *   float32. The stencil, boundary, impulse, time levels and submission rules are shared.
 */
export function computeWaveEquationOnCPU(
  state: WaveFieldState,
  options: WaveSubmissionOptions
): WaveFieldState {
  const {grid, simulation, stepCount, parameters, mask, absorbingLayerCells} = options;
  validateWaveSubmissionSteps('wave-equation', stepCount);
  if (
    parameters !== undefined &&
    (!(parameters instanceof Float32Array) || parameters.length < WAVE_EQUATION_PARAMETER_LENGTH)
  ) {
    throw new Error(
      `wave-equation parameters must have at least ${WAVE_EQUATION_PARAMETER_LENGTH} float32 entries`
    );
  }
  const simulator = new WaveEquationSimulator({
    grid,
    simulation:
      parameters === undefined
        ? simulation
        : {stiffness: simulation.stiffness, boundary: simulation.boundary, damping: parameters[0]},
    mask,
    absorbingLayerCells,
    initialState: state
  });
  if (parameters && parameters[4] !== 0) {
    simulator.strike({
      sourceX: parameters[1],
      sourceY: parameters[2],
      sourceRadius: parameters[3],
      sourceAmplitude: parameters[4]
    });
  }
  simulator.step(stepCount);
  const length = state.current.length;
  const result = {current: new Float32Array(length), previous: new Float32Array(length)};
  simulator.getState(result);
  return result;
}
