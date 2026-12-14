// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity, validateRequirement} from '@luma-contributors/analysis/analysis-core';
import type {Vector3Tuple} from '../modal-analysis/modal-model';
import {captureWaveConstructionFields} from './wave-construction-snapshot';
import {
  validateWaveFaceAdmittances3D,
  validateWaveGrid3D,
  validateWaveSponge3D,
  WAVE_EQUATION_3D_MAXIMUM_SOURCE_COUNT,
  WAVE_EQUATION_3D_PARAMETER_LENGTH,
  WAVE_RIGID_FACE_ADMITTANCES
} from './wave-equation-3d-grid';
import {
  WAVE_CELL_SOLID,
  type WaveFaceAdmittances3D,
  type WaveField3DSourceTarget,
  type WaveGrid3DDescriptor
} from './wave-equation-3d-types';
import {
  validateWaveDamping,
  validateWaveLossCoefficient,
  validateWaveSubmissionSteps,
  WAVE_EQUATION_SPONGE_DAMPING_TIME_PRODUCT
} from './wave-equation-grid';
import type {WaveFieldState} from './wave-equation-cpu';

const ID = 'wave-equation-3d';
const SOLID_FLAG = 1 << 6;
const DEFAULT_MATERIAL_ADMITTANCES = [0, 0] as const;

/** Configuration of the double-precision acoustic simulator on a cubic lattice. */
export interface WaveEquation3DOptions {
  /** Spatial dimensions in metres, wave speed in m/s and step duration in seconds. */
  grid: WaveGrid3DDescriptor;
  /** Packed material indices, copied during construction. Zero is solid. Defaults to all air (1). */
  cellMaterials?: Uint32Array;
  /** Dimensionless admittance by air material at solid interfaces. The default is rigid. */
  materialAdmittances?: Float32Array | Float64Array | readonly number[];
  /** Dimensionless normalized specific admittances of the outer faces. Defaults to rigid. */
  faceAdmittances?: WaveFaceAdmittances3D;
  /** Uniform damping rate in s⁻¹. Defaults to zero. */
  damping?: number;
  /** Sponge thickness in cells. Defaults to zero. */
  absorbingLayerCells?: number;
  /** Packed current and previous pressure levels in Pa. Defaults to zero at both levels. */
  initialState?: {current: Float32Array; previous: Float32Array};
}

/** CPU reference for one GPU submission, including step-major source terms and receiver samples. */
export type WaveEquation3DSubmissionOptions = Omit<WaveEquation3DOptions, 'initialState'> & {
  /** Even integration steps, bounded by WAVE_EQUATION_MAXIMUM_STEPS_PER_SUBMISSION. */
  stepCount: number;
  /** Optional packed damping in s⁻¹ and six dimensionless outer-face admittances, overriding both settings. */
  parameters?: Float32Array;
  /** Unique packed cell indices. Indices outside the grid are ignored. */
  sourceCells?: Uint32Array;
  /** Source terms in Pa, indexed as [step][source]. */
  sourceValues?: Float32Array;
  /** Packed receiver cell indices. Indices outside the grid record zero pressure. */
  receiverCells?: Uint32Array;
};

function validateField(name: string, field: Float32Array, cellCount: number): void {
  if (!(field instanceof Float32Array && field.length === cellCount)) {
    throw new Error(`${ID} ${name} must have ${cellCount} float32 entries`);
  }
}

function validatePosition(position: Vector3Tuple): void {
  if (
    !Number.isFinite(position[0]) ||
    !Number.isFinite(position[1]) ||
    !Number.isFinite(position[2])
  ) {
    throw new Error(`${ID} position must have three finite coordinates in metres`);
  }
}

function interpolate(first: number, second: number, fraction: number): number {
  return first + fraction * (second - first);
}

/**
 * Advances linear acoustic pressure p (Pa) with a seven-point, cell-centred finite-volume
 * leapfrog. Combining continuity over a volume h³ with the momentum equation gives the air-face
 * term (h/ρ)(p_j − p_i) per neighbour and the outward boundary flux derivative
 * h² β p_t/(ρc) per wall face. Centring time differences for p_tt and p_t gives
 * p⁺ = [2p − (1 − d)p⁻ + λ² Σ_air(p_j − p) + S] / (1 + d) with λ = c Δt/h.
 * Here d = λΓ/2 + damping·Δt + 0.5·max(0, 1 − edgeDistance/L)², Γ is the sum of
 * boundary-face admittances, and the last term is present only for sponge thickness L > 0.
 * The finite-volume energy bound holds for λ² ≤ 1/3 and Γ ≥ 0, with nonnegative added damping.
 * Walls lie at cell faces, so N cells span N·h metres. Air cells use their own material's
 * admittance for each adjacent solid face. Solid pressure is identically zero.
 *
 * See Bilbao (2013), https://doi.org/10.1109/TASL.2013.2256897, for the finite-volume construction,
 * and Kowalczyk and van Walstijn (2008), https://doi.org/10.3813/AAA.918107, for locally reacting
 * impedance. The sponge is the quadratic damping profile shared with the 2D solver.
 */
export class WaveEquation3DSimulator implements WaveField3DSourceTarget {
  /** Total number of pressure cells, including solids. */
  readonly cellCount: number;
  private readonly grid: WaveGrid3DDescriptor;
  private readonly planeSize: number;
  private readonly waveFactor: number;
  private readonly topology: Uint8Array;
  private readonly loss: Float64Array;
  private readonly initialState?: WaveFieldState;
  private current: Float64Array;
  private previous: Float64Array;
  private stepsTaken = 0;

  /** Captures the grid, initializes the two pressure levels and precomputes face connectivity and losses. */
  constructor(options: WaveEquation3DOptions) {
    const {
      grid: inputGrid,
      cellMaterials: inputMaterials,
      materialAdmittances = DEFAULT_MATERIAL_ADMITTANCES,
      faceAdmittances = WAVE_RIGID_FACE_ADMITTANCES,
      damping = 0,
      absorbingLayerCells = 0,
      initialState
    } = options;
    const captured = captureWaveConstructionFields(inputGrid, [
      'cellCountX',
      'cellCountY',
      'cellCountZ',
      'cellSize',
      'origin',
      'waveSpeed',
      'timeStep'
    ]);
    const cellCount = validateWaveGrid3D(ID, captured);
    const grid: WaveGrid3DDescriptor = {...captured, origin: [...captured.origin]};
    const {cellCountX, cellCountY, cellCountZ, waveSpeed, cellSize, timeStep} = grid;
    validateWaveDamping(ID, 'damping', damping, timeStep);
    validateWaveSponge3D(ID, absorbingLayerCells);
    validateWaveFaceAdmittances3D(ID, faceAdmittances);
    validateRequirement(
      ID,
      (materialAdmittances instanceof Float32Array ||
        materialAdmittances instanceof Float64Array ||
        Array.isArray(materialAdmittances)) &&
        materialAdmittances.length > 0,
      'materialAdmittances must have at least one entry'
    );
    for (let materialIndex = 1; materialIndex < materialAdmittances.length; materialIndex++) {
      validateWaveLossCoefficient(
        ID,
        `materialAdmittances[${materialIndex}]`,
        materialAdmittances[materialIndex]
      );
    }
    if (
      inputMaterials !== undefined &&
      (!(inputMaterials instanceof Uint32Array) || inputMaterials.length !== cellCount)
    ) {
      throw new Error(`${ID} cellMaterials must have ${cellCount} uint32 entries`);
    }
    const cellMaterials = inputMaterials?.slice();
    if (initialState) {
      validateField('initialState.current', initialState.current, cellCount);
      validateField('initialState.previous', initialState.previous, cellCount);
      this.initialState = {
        current: initialState.current.slice(),
        previous: initialState.previous.slice()
      };
    }

    const courant = timeStep / (cellSize / waveSpeed);
    const planeSize = cellCountX * cellCountY;
    const topology = new Uint8Array(cellCount);
    const loss = new Float64Array(cellCount);
    this.grid = grid;
    this.cellCount = cellCount;
    this.planeSize = planeSize;
    this.waveFactor = courant ** 2;
    this.topology = topology;
    this.loss = loss;
    this.current = new Float64Array(cellCount);
    this.previous = new Float64Array(cellCount);

    const offsets = [-1, 1, -cellCountX, cellCountX, -planeSize, planeSize];
    let cellIndex = 0;
    for (let z = 0; z < cellCountZ; z++) {
      for (let y = 0; y < cellCountY; y++) {
        for (let x = 0; x < cellCountX; x++, cellIndex++) {
          const material = cellMaterials?.[cellIndex] ?? 1;
          if (material === WAVE_CELL_SOLID) {
            topology[cellIndex] = SOLID_FLAG;
            continue;
          }
          const outerFaces =
            Number(x === 0) |
            (Number(x + 1 === cellCountX) << 1) |
            (Number(y === 0) << 2) |
            (Number(y + 1 === cellCountY) << 3) |
            (Number(z === 0) << 4) |
            (Number(z + 1 === cellCountZ) << 5);
          const admittance = materialAdmittances[material] ?? 0;
          let wallLoss = 0;
          let neighbours = 0;
          for (let faceIndex = 0; faceIndex < offsets.length; faceIndex++) {
            const face = 1 << faceIndex;
            if (outerFaces & face) {
              wallLoss += (courant / 2) * faceAdmittances[faceIndex];
            } else if (cellMaterials?.[cellIndex + offsets[faceIndex]] === WAVE_CELL_SOLID) {
              wallLoss += (courant / 2) * admittance;
            } else {
              neighbours |= face;
            }
          }
          let sponge = 0;
          if (absorbingLayerCells > 0) {
            const edgeDistance = Math.min(
              x,
              cellCountX - 1 - x,
              y,
              cellCountY - 1 - y,
              z,
              cellCountZ - 1 - z
            );
            const fraction = Math.max(0, 1 - edgeDistance / absorbingLayerCells);
            sponge = WAVE_EQUATION_SPONGE_DAMPING_TIME_PRODUCT * fraction ** 2;
          }
          topology[cellIndex] = neighbours;
          loss[cellIndex] = wallLoss + damping * timeStep + sponge;
        }
      }
    }
    this.reset();
  }

  /** Number of steps taken since construction or reset. */
  get stepIndex(): number {
    return this.stepsTaken;
  }

  /** Advances the two pressure levels by a nonnegative whole number of steps. */
  step(stepCount = 1): void {
    if (
      !Number.isSafeInteger(stepCount) ||
      stepCount < 0 ||
      stepCount > Number.MAX_SAFE_INTEGER - this.stepsTaken
    ) {
      throw new Error(
        `${ID} stepCount must be nonnegative and keep stepIndex within the safe integer range`
      );
    }
    const {cellCount, planeSize, topology, loss, waveFactor} = this;
    const {cellCountX} = this.grid;
    let {current, previous} = this;
    for (let step = 0; step < stepCount; step++) {
      for (let cellIndex = 0; cellIndex < cellCount; cellIndex++) {
        const neighbours = topology[cellIndex];
        if (neighbours & SOLID_FLAG) {
          previous[cellIndex] = 0;
          continue;
        }
        const pressure = current[cellIndex];
        let difference = 0;
        if (neighbours & 1) difference += current[cellIndex - 1] - pressure;
        if (neighbours & 2) difference += current[cellIndex + 1] - pressure;
        if (neighbours & 4) difference += current[cellIndex - cellCountX] - pressure;
        if (neighbours & 8) difference += current[cellIndex + cellCountX] - pressure;
        if (neighbours & 16) difference += current[cellIndex - planeSize] - pressure;
        if (neighbours & 32) difference += current[cellIndex + planeSize] - pressure;
        const coefficient = loss[cellIndex];
        previous[cellIndex] =
          (2 * pressure - (1 - coefficient) * previous[cellIndex] + waveFactor * difference) /
          (1 + coefficient);
      }
      const next = previous;
      previous = current;
      current = next;
    }
    this.current = current;
    this.previous = previous;
    this.stepsTaken += stepCount;
  }

  /** Adds S/(1 + d) in Pa to the newest level after stepping. Solid or out-of-range cells are silent. */
  addCellSources(
    cellIndices: Uint32Array,
    sources: Float32Array | Float64Array,
    count = cellIndices.length
  ): void {
    if (
      !Number.isInteger(count) ||
      count < 0 ||
      count > cellIndices.length ||
      count > sources.length
    ) {
      throw new Error(`${ID} source count must fit the cell and pressure arrays`);
    }
    const {current, topology, loss, cellCount} = this;
    for (let sourceIndex = 0; sourceIndex < count; sourceIndex++) {
      const cellIndex = cellIndices[sourceIndex];
      if (cellIndex < cellCount && !(topology[cellIndex] & SOLID_FLAG)) {
        current[cellIndex] += sources[sourceIndex] / (1 + loss[cellIndex]);
      }
    }
  }

  /** Returns the packed index of a cell given integer x, y, z coordinates. */
  getCellIndex(x: number, y: number, z: number): number {
    const {cellCountX, cellCountY, cellCountZ} = this.grid;
    if (
      !(
        Number.isInteger(x) &&
        x >= 0 &&
        x < cellCountX &&
        Number.isInteger(y) &&
        y >= 0 &&
        y < cellCountY &&
        Number.isInteger(z) &&
        z >= 0 &&
        z < cellCountZ
      )
    ) {
      throw new Error(`${ID} x, y and z must be integer coordinates inside the grid`);
    }
    return x + cellCountX * y + this.planeSize * z;
  }

  /** Returns the nearest cell-centre index to a world-space position in metres inside the outer faces. */
  getCellIndexAtPosition(position: Vector3Tuple): number {
    validatePosition(position);
    const {origin, cellSize, cellCountX, cellCountY, cellCountZ} = this.grid;
    const x = (position[0] - origin[0]) / cellSize;
    const y = (position[1] - origin[1]) / cellSize;
    const z = (position[2] - origin[2]) / cellSize;
    if (
      position[0] < origin[0] - cellSize / 2 ||
      position[0] > origin[0] + (cellCountX - 0.5) * cellSize ||
      position[1] < origin[1] - cellSize / 2 ||
      position[1] > origin[1] + (cellCountY - 0.5) * cellSize ||
      position[2] < origin[2] - cellSize / 2 ||
      position[2] > origin[2] + (cellCountZ - 0.5) * cellSize
    ) {
      throw new Error(`${ID} position must be inside the outer grid faces`);
    }
    return (
      Math.min(cellCountX - 1, Math.round(x)) +
      cellCountX * Math.min(cellCountY - 1, Math.round(y)) +
      this.planeSize * Math.min(cellCountZ - 1, Math.round(z))
    );
  }

  /** Returns the newest pressure in Pa at a packed cell index. */
  sampleCell(cellIndex: number): number {
    if (!Number.isInteger(cellIndex) || cellIndex < 0 || cellIndex >= this.cellCount) {
      throw new Error(`${ID} cellIndex must be an integer in [0, ${this.cellCount - 1}]`);
    }
    return this.current[cellIndex];
  }

  /** Returns trilinearly interpolated pressure in Pa at a world position in metres, clamped to the cell centres. */
  samplePosition(position: Vector3Tuple): number {
    validatePosition(position);
    const {origin, cellSize, cellCountX, cellCountY, cellCountZ} = this.grid;
    const {current, planeSize} = this;
    const x = Math.min(cellCountX - 1, Math.max(0, (position[0] - origin[0]) / cellSize));
    const y = Math.min(cellCountY - 1, Math.max(0, (position[1] - origin[1]) / cellSize));
    const z = Math.min(cellCountZ - 1, Math.max(0, (position[2] - origin[2]) / cellSize));
    const lowerX = Math.floor(x);
    const lowerY = Math.floor(y);
    const lowerZ = Math.floor(z);
    const upperX = Math.min(cellCountX - 1, lowerX + 1);
    const upperY = Math.min(cellCountY - 1, lowerY + 1);
    const upperZ = Math.min(cellCountZ - 1, lowerZ + 1);
    const lowerYLowerZ = lowerY * cellCountX + lowerZ * planeSize;
    const upperYLowerZ = upperY * cellCountX + lowerZ * planeSize;
    const lowerYUpperZ = lowerY * cellCountX + upperZ * planeSize;
    const upperYUpperZ = upperY * cellCountX + upperZ * planeSize;
    const fractionX = x - lowerX;
    const fractionY = y - lowerY;
    return interpolate(
      interpolate(
        interpolate(current[lowerYLowerZ + lowerX], current[lowerYLowerZ + upperX], fractionX),
        interpolate(current[upperYLowerZ + lowerX], current[upperYLowerZ + upperX], fractionX),
        fractionY
      ),
      interpolate(
        interpolate(current[lowerYUpperZ + lowerX], current[lowerYUpperZ + upperX], fractionX),
        interpolate(current[upperYUpperZ + lowerX], current[upperYUpperZ + upperX], fractionX),
        fractionY
      ),
      z - lowerZ
    );
  }

  /** Copies the newest pressure level in Pa into the packed float32 target. */
  getField(target: Float32Array): void {
    if (!(target instanceof Float32Array && target.length >= this.cellCount)) {
      throw new Error(`${ID} target must have at least ${this.cellCount} float32 entries`);
    }
    target.set(this.current);
  }

  /** Copies the two consecutive pressure levels in Pa into the packed float32 targets. */
  getState(target: {current: Float32Array; previous: Float32Array}): void {
    validateField('target.current', target.current, this.cellCount);
    validateField('target.previous', target.previous, this.cellCount);
    target.current.set(this.current);
    target.previous.set(this.previous);
  }

  /** Restores the captured initial pressures, or zero if absent, and resets the step index. */
  reset(): void {
    const {initialState, cellCount, topology, current, previous} = this;
    this.stepsTaken = 0;
    for (let cellIndex = 0; cellIndex < cellCount; cellIndex++) {
      const active = (topology[cellIndex] & SOLID_FLAG) === 0;
      current[cellIndex] = active ? (initialState?.current[cellIndex] ?? 0) : 0;
      previous[cellIndex] = active ? (initialState?.previous[cellIndex] ?? 0) : 0;
    }
  }

  /** Returns a borrowed read-only view of the dimensionless loss coefficients d. */
  getLossCoefficients(): Float64Array {
    return this.loss;
  }
}

/**
 * Advances packed pressure (Pa) as one submission. Receiver row s is sampled before update s,
 * and source row s acts on the level that update produces. Output levels are rounded to float32.
 */
export function computeWaveEquation3DOnCPU(
  state: {current: Float32Array; previous: Float32Array},
  options: WaveEquation3DSubmissionOptions
): {current: Float32Array; previous: Float32Array; receiverSamples?: Float32Array} {
  const {stepCount, parameters, sourceCells, sourceValues, receiverCells} = options;
  validateWaveSubmissionSteps(ID, stepCount);
  let {damping, faceAdmittances} = options;
  if (parameters !== undefined) {
    validateRequirement(
      ID,
      parameters instanceof Float32Array && parameters.length >= WAVE_EQUATION_3D_PARAMETER_LENGTH,
      `parameters must have at least ${WAVE_EQUATION_3D_PARAMETER_LENGTH} float32 entries`
    );
    damping = parameters[0];
    faceAdmittances = [
      parameters[1],
      parameters[2],
      parameters[3],
      parameters[4],
      parameters[5],
      parameters[6]
    ];
  }
  const sourceCount = sourceCells?.length ?? 0;
  if (sourceCells !== undefined || sourceValues !== undefined) {
    if (!(sourceCells instanceof Uint32Array && sourceValues instanceof Float32Array)) {
      throw new Error(
        `${ID} sourceCells and sourceValues must be Uint32Array and Float32Array respectively`
      );
    }
    validateCapacity(
      ID,
      'sourceCells.length',
      sourceCount,
      1,
      WAVE_EQUATION_3D_MAXIMUM_SOURCE_COUNT
    );
    validateCapacity(ID, 'sourceValues.length', sourceValues.length, stepCount * sourceCount);
    validateRequirement(
      ID,
      new Set(sourceCells).size === sourceCount,
      'sourceCells must be unique'
    );
  }
  validateRequirement(
    ID,
    receiverCells === undefined || receiverCells instanceof Uint32Array,
    'receiverCells must be a Uint32Array'
  );
  const simulator = new WaveEquation3DSimulator({
    ...options,
    damping,
    faceAdmittances,
    initialState: state
  });
  const receiverCount = receiverCells?.length ?? 0;
  validateCapacity(ID, 'receiverSamples.length', stepCount * receiverCount, 0);
  const receiverSamples = receiverCells && new Float32Array(stepCount * receiverCount);
  const sourceRow = new Float32Array(sourceCount);
  for (let step = 0; step < stepCount; step++) {
    if (receiverCells && receiverSamples) {
      for (let receiverIndex = 0; receiverIndex < receiverCount; receiverIndex++) {
        const cellIndex = receiverCells[receiverIndex];
        receiverSamples[step * receiverCount + receiverIndex] =
          cellIndex < simulator.cellCount ? simulator.sampleCell(cellIndex) : 0;
      }
    }
    simulator.step();
    if (sourceCells && sourceValues) {
      for (let sourceIndex = 0; sourceIndex < sourceCount; sourceIndex++) {
        sourceRow[sourceIndex] = sourceValues[step * sourceCount + sourceIndex];
      }
      simulator.addCellSources(sourceCells, sourceRow);
    }
  }
  const result = {
    current: new Float32Array(simulator.cellCount),
    previous: new Float32Array(simulator.cellCount)
  };
  simulator.getState(result);
  return receiverSamples ? {...result, receiverSamples} : result;
}
