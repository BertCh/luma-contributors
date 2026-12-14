// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ModalModel, Vector3Tuple} from '../modal-analysis/modal-model';
import type {WaveEquationSimulator} from './wave-equation-cpu';
import {validatePositiveWaveNumber, validateWaveSpatialGrid} from './wave-equation-grid';
import type {WaveGridDescriptor} from './wave-simulation-types';

/**
 * Projects modal velocities into caller-owned surface velocities in m/s, in vertexIndices order.
 * The shape scalar must describe displacement along the surface normal at each selected vertex.
 * Supply coordinates in the model's own basis: kg¹ᐟ²·m/s for mass-normalized shapes, m/s for
 * dimensionless shapes with explicit modal masses. Modal masses enter the modal equation of motion;
 * the kinematic projection is Σ φ(v) q̇ in either basis. Uses no scratch storage.
 */
export function computeSurfaceNormalVelocities(
  model: ModalModel,
  modalVelocities: Float32Array | Float64Array,
  vertexIndices: Uint32Array | readonly number[],
  target: Float32Array
): void {
  const {modeShapes, modeCount} = model;
  for (let vertexIndex = 0; vertexIndex < vertexIndices.length; vertexIndex++) {
    const offset = vertexIndices[vertexIndex] * modeCount;
    let velocity = 0;
    for (let modeIndex = 0; modeIndex < modeCount; modeIndex++) {
      velocity += modeShapes[offset + modeIndex] * modalVelocities[modeIndex];
    }
    target[vertexIndex] = velocity;
  }
}

/** Grid and fixed radiating patches for a two-dimensional acoustic pressure slice. */
export interface WaveSourceInjectorOptions {
  /** The same spatial grid and time step (seconds) used by the CPU simulator. */
  grid: WaveGridDescriptor;
  /** World coordinates of the centre of cell (0, 0), in metres along the chosen axes. */
  origin: readonly [number, number];
  /** Distinct world axes for grid x and y (0 = x, 1 = y, 2 = z). Defaults to [0, 1]. */
  axes?: readonly [0 | 1 | 2, 0 | 1 | 2];
  /** Medium density in kg/m³. Defaults to 1.2. */
  density?: number;
  /** Effective slice thickness in metres. Defaults to 1. */
  sliceThickness?: number;
  /** Patches represented as point monopoles at world positions in metres with areas in m². */
  sources: readonly {position: Vector3Tuple; radiatingArea: number}[];
}

/**
 * Drives a linear 2D acoustic pressure field in pascals from signed patch-normal speeds.
 * Each patch has 3D volume velocity Q = area × velocity (m³/s), represented in the slice
 * as line volume velocity q = Q / sliceThickness (m²/s). The independent out-of-plane
 * coordinate is projected away. This assumes cylindrical spreading and a compact,
 * acoustically small patch. The caller selects the radiating patches in the slice.
 *
 * For p_tt − c²∇²p = ρc²∂q/∂t δ²(x), leapfrog contributes
 * ρc² Δt (q[n+½] − q[n−½]) / cellArea to the right-hand side at time n.
 * Bilinear weights discretize the spatial delta with integral one over the live cells.
 * A partially masked stencil is renormalized over the remaining weighted cells.
 * The original lattice and the source locations are fixed at construction.
 */
export class WaveSourceInjector {
  private readonly cellIndices: Uint32Array;
  private readonly cellWeights: Float64Array;
  private readonly sourceScales: Float64Array;
  private readonly velocities: Float64Array;
  private readonly previousVelocities: Float64Array;

  /** Precomputes the four cell indices and pressure scaling per source. */
  constructor(options: WaveSourceInjectorOptions) {
    const id = 'WaveSourceInjector';
    const {grid, sources, origin, axes = [0, 1], density = 1.2, sliceThickness = 1} = options;
    validateWaveSpatialGrid(id, grid);
    if (grid.dimensions !== 2) {
      throw new RangeError(`${id} grid.dimensions must be 2`);
    }
    if (axes[0] === axes[1] || ![0, 1, 2].includes(axes[0]) || ![0, 1, 2].includes(axes[1])) {
      throw new RangeError(`${id} axes must be distinct world axes between 0 and 2`);
    }
    if (!Number.isFinite(origin[0]) || !Number.isFinite(origin[1])) {
      throw new RangeError(`${id} origin must be finite in metres`);
    }
    validatePositiveWaveNumber(id, 'grid.timeStep', grid.timeStep);
    validatePositiveWaveNumber(id, 'density', density);
    validatePositiveWaveNumber(id, 'sliceThickness', sliceThickness);
    const {cellCountX, cellCountY, cellSize, timeStep, waveSpeed} = grid;
    const pressureScale = (density * (waveSpeed / cellSize) ** 2 * timeStep) / sliceThickness;
    this.cellIndices = new Uint32Array(4 * sources.length);
    this.cellWeights = new Float64Array(4 * sources.length);
    this.sourceScales = new Float64Array(sources.length);
    this.velocities = new Float64Array(sources.length);
    this.previousVelocities = new Float64Array(sources.length);
    const maximumX = origin[0] + (cellCountX - 1) * cellSize;
    const maximumY = origin[1] + (cellCountY - 1) * cellSize;
    for (let sourceIndex = 0; sourceIndex < sources.length; sourceIndex++) {
      const {position, radiatingArea} = sources[sourceIndex];
      validatePositiveWaveNumber(id, `sources[${sourceIndex}].radiatingArea`, radiatingArea);
      const worldX = position[axes[0]];
      const worldY = position[axes[1]];
      if (
        !(worldX >= origin[0] && worldX <= maximumX && worldY >= origin[1] && worldY <= maximumY)
      ) {
        throw new RangeError(
          `${id} sources[${sourceIndex}].position must project between the grid centres`
        );
      }
      const gridX = Math.min((worldX - origin[0]) / cellSize, cellCountX - 1);
      const gridY = Math.min((worldY - origin[1]) / cellSize, cellCountY - 1);
      const left = Math.floor(gridX);
      const top = Math.floor(gridY);
      const right = Math.min(left + 1, cellCountX - 1);
      const bottom = Math.min(top + 1, cellCountY - 1);
      const fractionX = gridX - left;
      const fractionY = gridY - top;
      const offset = 4 * sourceIndex;
      this.sourceScales[sourceIndex] = pressureScale * radiatingArea;
      this.cellIndices[offset] = top * cellCountX + left;
      this.cellIndices[offset + 1] = top * cellCountX + right;
      this.cellIndices[offset + 2] = bottom * cellCountX + left;
      this.cellIndices[offset + 3] = bottom * cellCountX + right;
      this.cellWeights[offset] = (1 - fractionX) * (1 - fractionY);
      this.cellWeights[offset + 1] = fractionX * (1 - fractionY);
      this.cellWeights[offset + 2] = (1 - fractionX) * fractionY;
      this.cellWeights[offset + 3] = fractionX * fractionY;
    }
  }

  /** Copies one normal velocity in m/s per source, sampled at the upcoming half-step n + ½. */
  setSourceVelocities(velocities: Float32Array | Float64Array): void {
    if (velocities.length !== this.velocities.length) {
      throw new RangeError('WaveSourceInjector requires one velocity per source');
    }
    this.velocities.set(velocities);
  }

  /**
   * Adds the source contribution in pascals immediately after simulator.step(1) advances
   * from n to n + 1, before reading the new field. The initial half-step n − ½ is silent.
   */
  inject(simulator: WaveEquationSimulator): void {
    const {cellIndices, cellWeights, sourceScales, velocities, previousVelocities} = this;
    for (let sourceIndex = 0; sourceIndex < velocities.length; sourceIndex++) {
      const velocity = velocities[sourceIndex];
      const velocityChange = velocity - previousVelocities[sourceIndex];
      previousVelocities[sourceIndex] = velocity;
      if (velocityChange === 0) continue;
      simulator.addSourcePressure(
        cellIndices,
        cellWeights,
        4 * sourceIndex,
        sourceScales[sourceIndex] * velocityChange
      );
    }
  }

  /** Clears both half-step velocity levels to 0 m/s when restarting the pressure simulation. */
  reset(): void {
    this.velocities.fill(0);
    this.previousVelocities.fill(0);
  }
}

/**
 * Samples a velocity signal (m/s) at time in seconds, relative to audio sample zero.
 * Uses linear interpolation and zero extension for a sampleRate in samples per second.
 * For grid step n, evaluate at (n + ½) × timeStep. The caller must band-limit the input
 * for the grid's temporal and spatial resolution before downsampling.
 */
export function sampleSourceVelocity(
  signal: Float32Array | Float64Array,
  sampleRate: number,
  time: number
): number {
  const position = time * sampleRate;
  if (position <= -1 || position >= signal.length) return 0;
  const sample = Math.floor(position);
  const fraction = position - sample;
  return (signal[sample] ?? 0) * (1 - fraction) + (signal[sample + 1] ?? 0) * fraction;
}
