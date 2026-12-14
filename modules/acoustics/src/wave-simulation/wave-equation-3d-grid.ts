// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateMaximumCount,
  validateRequirement
} from '@luma-contributors/analysis/analysis-core';
import type {Vector3Tuple} from '../modal-analysis/modal-model';
import {
  validatePositiveWaveNumber,
  validateWaveCoefficient,
  validateWaveDamping,
  validateWaveLossCoefficient,
  WAVE_EQUATION_DEFAULT_ABSORBING_LAYER_CELLS,
  WAVE_EQUATION_MAXIMUM_CELLS
} from './wave-equation-grid';
import {
  WAVE_COURANT_LIMIT_3D,
  type WaveFaceAdmittances3D,
  type WaveGrid3DDescriptor,
  type WaveSpatialGrid3D
} from './wave-equation-3d-types';
import type {WaveSimulationCost} from './wave-grid-planning';

const STABILITY_MARGIN = 1 - 1e-9;
const DEFAULT_WAVE_SPEED = 343;
const DEFAULT_POINTS_PER_WAVELENGTH = 8;

/** Rigid outer faces with normalized specific admittance zero. @internal */
export const WAVE_RIGID_FACE_ADMITTANCES: WaveFaceAdmittances3D = Object.freeze([0, 0, 0, 0, 0, 0]);

/** Outer faces matched at normal incidence, with dimensionless normalized admittance one. */
export const WAVE_ABSORBING_FACE_ADMITTANCES: WaveFaceAdmittances3D = Object.freeze([
  1, 1, 1, 1, 1, 1
]);

/** Float32 entries in the per-frame parameter buffer. */
export const WAVE_EQUATION_3D_PARAMETER_LENGTH = 8;

/** Maximum number of source slots encodable in the 24-bit one-based topology lane. @internal */
export const WAVE_EQUATION_3D_MAXIMUM_SOURCE_COUNT = 0xffffff;

/** Validates the cell counts, spacing and world-space origin. Returns the total cells. @internal */
export function validateWaveSpatialGrid3D(id: string, grid: WaveSpatialGrid3D): number {
  const {cellCountX, cellCountY, cellCountZ, cellSize, origin} = grid;
  for (const [name, count] of [
    ['grid.cellCountX', cellCountX],
    ['grid.cellCountY', cellCountY],
    ['grid.cellCountZ', cellCountZ]
  ] as const) {
    validateCapacity(id, name, count, 1, WAVE_EQUATION_MAXIMUM_CELLS);
  }
  const cellCount = cellCountX * cellCountY * cellCountZ;
  validateMaximumCount(
    id,
    'grid cellCount (product of axis counts)',
    cellCount,
    WAVE_EQUATION_MAXIMUM_CELLS
  );
  validatePositiveWaveNumber(id, 'grid.cellSize', cellSize);
  validateRequirement(
    id,
    origin?.length === 3 &&
      Number.isFinite(origin[0]) &&
      Number.isFinite(origin[1]) &&
      Number.isFinite(origin[2]),
    'grid.origin must have three finite coordinates in metres'
  );
  return cellCount;
}

/** Validates the spatial grid and its Courant-limited time step in seconds. Returns the total cells. */
export function validateWaveGrid3D(id: string, grid: WaveGrid3DDescriptor): number {
  const cellCount = validateWaveSpatialGrid3D(id, grid);
  validatePositiveWaveNumber(id, 'grid.waveSpeed', grid.waveSpeed);
  const maximum = WAVE_COURANT_LIMIT_3D * STABILITY_MARGIN * (grid.cellSize / grid.waveSpeed);
  validateRequirement(
    id,
    grid.timeStep > 0 && Number.isFinite(grid.timeStep) && grid.timeStep <= maximum,
    `grid.timeStep must be in (0, ${maximum}] seconds (Courant stability limit); received ${grid.timeStep}`
  );
  return cellCount;
}

/** Returns the 3D Courant limit in seconds with a relative margin of 1e-9. */
export function getMaximumWaveTimeStep3D(cellSize: number, waveSpeed: number): number {
  const id = 'getMaximumWaveTimeStep3D';
  validatePositiveWaveNumber(id, 'cellSize', cellSize);
  validatePositiveWaveNumber(id, 'waveSpeed', waveSpeed);
  const timeStep = WAVE_COURANT_LIMIT_3D * STABILITY_MARGIN * (cellSize / waveSpeed);
  validatePositiveWaveNumber(id, 'resulting timeStep', timeStep);
  return timeStep;
}

/** Returns a stable step in seconds for metres and m/s with a dimensionless safety factor in (0, 1]. */
export function getStableTimeStep3D(
  cellSize: number,
  waveSpeed: number,
  courantSafetyFactor = 0.95
): number {
  const id = 'getStableTimeStep3D';
  validateRequirement(
    id,
    courantSafetyFactor > 0 && courantSafetyFactor <= 1,
    'courantSafetyFactor must be in (0, 1]'
  );
  const timeStep = getMaximumWaveTimeStep3D(cellSize, waveSpeed) * courantSafetyFactor;
  validatePositiveWaveNumber(id, 'resulting timeStep', timeStep);
  return timeStep;
}

/** Checks the number of cell layers of edge damping. @internal */
export function validateWaveSponge3D(id: string, absorbingLayerCells: number): void {
  validateCapacity(id, 'absorbingLayerCells', absorbingLayerCells, 0, WAVE_EQUATION_MAXIMUM_CELLS);
}

function validateModeNumber(id: string, axis: number, modeNumber: number, maximum: number): void {
  validateCapacity(id, `modeNumbers[${axis}]`, modeNumber, 0, maximum);
}

/** Continuous rigid-box mode frequency in Hz for lengths in metres and speed in m/s. Mode indices start at zero. */
export function getRoomModeFrequency3D(
  dimensions: Vector3Tuple,
  modeNumbers: Vector3Tuple,
  waveSpeed = DEFAULT_WAVE_SPEED
): number {
  const id = 'getRoomModeFrequency3D';
  validatePositiveWaveNumber(id, 'waveSpeed', waveSpeed);
  for (let axis = 0; axis < 3; axis++) {
    validatePositiveWaveNumber(id, `dimensions[${axis}]`, dimensions[axis]);
    validateModeNumber(id, axis, modeNumbers[axis], Number.MAX_SAFE_INTEGER);
  }
  // Separation of variables for the Neumann Helmholtz equation gives k_axis = n π / L.
  return (
    (waveSpeed / 2) *
    Math.hypot(
      modeNumbers[0] / dimensions[0],
      modeNumbers[1] / dimensions[1],
      modeNumbers[2] / dimensions[2]
    )
  );
}

/**
 * Rigid-box frequency in Hz for the cell-centred seven-point lattice. A Neumann wall at each
 * cell face gives eigenvectors cos(nπ(index + 1/2)/N) and one-axis eigenvalues
 * 4 sin²(nπ/(2N)) for the negative lattice Laplacian. The leapfrog multiplier
 * gives sin²(ω Δt/2) = λ² Σ sin²(nπ/(2N)), with λ = c Δt/h.
 */
export function getDiscreteRoomModeFrequency3D(
  grid: WaveGrid3DDescriptor,
  modeNumbers: Vector3Tuple
): number {
  const id = 'getDiscreteRoomModeFrequency3D';
  validateWaveGrid3D(id, grid);
  const {cellCountX, cellCountY, cellCountZ, waveSpeed, cellSize, timeStep} = grid;
  validateModeNumber(id, 0, modeNumbers[0], cellCountX - 1);
  validateModeNumber(id, 1, modeNumbers[1], cellCountY - 1);
  validateModeNumber(id, 2, modeNumbers[2], cellCountZ - 1);
  const courant = timeStep / (cellSize / waveSpeed);
  return (
    Math.asin(
      courant *
        Math.hypot(
          Math.sin((Math.PI * modeNumbers[0]) / (2 * cellCountX)),
          Math.sin((Math.PI * modeNumbers[1]) / (2 * cellCountY)),
          Math.sin((Math.PI * modeNumbers[2]) / (2 * cellCountZ))
        )
    ) /
    (Math.PI * timeStep)
  );
}

/**
 * Converts dimensionless normal-incidence energy absorption α in [0, 1] to normalized specific
 * admittance β = ρc/Z on the nonnegative pressure-reflection branch. Room tables usually give
 * random-incidence α, so using those values here is an approximation. See Kowalczyk and
 * van Walstijn (2008), https://doi.org/10.3813/AAA.918107.
 */
export function getAdmittanceFromAbsorption(absorption: number): number {
  validateRequirement(
    'getAdmittanceFromAbsorption',
    absorption >= 0 && absorption <= 1,
    'absorption must be in [0, 1]'
  );
  const reflection = Math.sqrt(1 - absorption);
  // Rationalize (1 − R)/(1 + R) to preserve very small absorptions.
  return absorption / (1 + reflection) ** 2;
}

// The first stationary point of the real-admittance Paris integral (Kuttruff, Room
// Acoustics, Eq. 2.53), at normalized impedance 1.566924. Above it absorption falls again.
const PARIS_PEAK_ADMITTANCE = 0.6381929768917627;

function getParisAbsorption(admittance: number): number {
  // With u = cos(angle), integrate 8β u²/(u + β)² over [0, 1].
  return (
    8 *
    admittance *
    (1 +
      admittance / (1 + admittance) -
      2 * admittance * (Math.log1p(admittance) - Math.log(admittance)))
  );
}

/**
 * Converts random-incidence energy absorption in [0, 1] to real normalized specific
 * admittance β = ρc/Z. Chooses the lower-admittance branch, which tends to a rigid
 * wall at zero absorption. Clamps above the Paris limit of about 0.951222.
 */
export function getAdmittanceFromRandomIncidenceAbsorption(absorption: number): number {
  validateRequirement(
    'getAdmittanceFromRandomIncidenceAbsorption',
    absorption >= 0 && absorption <= 1,
    'absorption must be in [0, 1]'
  );
  if (absorption === 0) return 0;
  if (absorption <= Number.EPSILON) return absorption / 8;
  if (absorption >= getParisAbsorption(PARIS_PEAK_ADMITTANCE)) return PARIS_PEAK_ADMITTANCE;
  let lower = 0;
  let upper = PARIS_PEAK_ADMITTANCE;
  for (let iteration = 0; iteration < 60; iteration++) {
    const middle = (lower + upper) / 2;
    if (getParisAbsorption(middle) < absorption) {
      lower = middle;
    } else {
      upper = middle;
    }
  }
  return (lower + upper) / 2;
}

/** Returns signed dimensionless normal-incidence pressure reflection (1 − β)/(1 + β). */
export function getNormalIncidenceReflection(admittance: number): number {
  validateWaveCoefficient('getNormalIncidenceReflection', 'admittance', admittance);
  return (1 - admittance) / (1 + admittance);
}

/** Checks the six dimensionless admittances in x−, x+, y−, y+, z−, z+ order. @internal */
export function validateWaveFaceAdmittances3D(
  id: string,
  faceAdmittances: WaveFaceAdmittances3D,
  requireFloat32 = false
): void {
  validateRequirement(id, faceAdmittances.length === 6, 'faceAdmittances must contain six values');
  for (let faceIndex = 0; faceIndex < 6; faceIndex++) {
    validateWaveLossCoefficient(
      id,
      `faceAdmittances[${faceIndex}]`,
      faceAdmittances[faceIndex],
      requireFloat32
    );
  }
}

/**
 * Packs [damping (s⁻¹), six dimensionless face admittances, 0] for a GPU submission.
 * Supply the grid timeStep in seconds to check that the scaled damping fits in float32.
 */
export function getWaveEquation3DParameterValues(
  settings: {damping?: number; faceAdmittances?: WaveFaceAdmittances3D; timeStep?: number},
  target: Float32Array = new Float32Array(WAVE_EQUATION_3D_PARAMETER_LENGTH)
): Float32Array {
  const id = 'getWaveEquation3DParameterValues';
  const {damping = 0, faceAdmittances = WAVE_RIGID_FACE_ADMITTANCES, timeStep} = settings;
  validateWaveDamping(id, 'damping', damping, timeStep);
  validateWaveFaceAdmittances3D(id, faceAdmittances, true);
  validateRequirement(
    id,
    target instanceof Float32Array && target.length >= WAVE_EQUATION_3D_PARAMETER_LENGTH,
    `target must have at least ${WAVE_EQUATION_3D_PARAMETER_LENGTH} float32 entries`
  );
  target[0] = damping;
  target.set(faceAdmittances, 1);
  target[7] = 0;
  return target;
}

/**
 * Packs finite, nonnegative normalized admittances by material index for a GPU submission.
 * If a reusable float32 target has extra rows, those materials are made rigid.
 */
export function getWaveEquation3DMaterialAdmittanceValues(
  materialAdmittances: ArrayLike<number>,
  target?: Float32Array
): Float32Array {
  const id = 'getWaveEquation3DMaterialAdmittanceValues';
  const {length} = materialAdmittances;
  validateCapacity(id, 'materialAdmittances.length', length);
  if (target !== undefined && (!(target instanceof Float32Array) || target.length < length)) {
    throw new RangeError(`${id} target must have at least ${length} float32 entries`);
  }
  for (let materialIndex = 0; materialIndex < length; materialIndex++) {
    validateWaveLossCoefficient(
      id,
      `materialAdmittances[${materialIndex}]`,
      materialAdmittances[materialIndex],
      true
    );
  }
  const result = target ?? new Float32Array(length);
  result.set(materialAdmittances);
  result.fill(0, length);
  return result;
}

/** Whole-room lattice, its rounded face-to-face dimensions in metres, and its sampling limit in Hz. */
export type HallWaveGrid3D = {
  grid: WaveGrid3DDescriptor;
  maximumValidFrequency: number;
  modelledDimensions: Vector3Tuple;
  cellCount: number;
};

type WaveGridSampling = {
  pointsPerWavelength?: number;
  waveSpeed?: number;
  courantSafetyFactor?: number;
};

/**
 * Fits a hall of the given width, depth and height in metres. Starts at the volume-per-cell
 * spacing and finds the first larger representable spacing that meets the budget if rounding
 * creates too many cells. The room floor and the x− and y− faces remain at world zero.
 * The reported frequency uses the points-per-wavelength resolution heuristic c/(ppw·h).
 */
export function createHallWaveGrid3D(
  room: {width: number; depth: number; height: number},
  options: WaveGridSampling & {maximumCellCount?: number} = {}
): HallWaveGrid3D {
  const id = 'createHallWaveGrid3D';
  const {width, depth, height} = room;
  const {
    maximumCellCount = 1_000_000,
    pointsPerWavelength = DEFAULT_POINTS_PER_WAVELENGTH,
    waveSpeed = DEFAULT_WAVE_SPEED,
    courantSafetyFactor = 0.95
  } = options;
  validatePositiveWaveNumber(id, 'room.width', width);
  validatePositiveWaveNumber(id, 'room.depth', depth);
  validatePositiveWaveNumber(id, 'room.height', height);
  validatePositiveWaveNumber(id, 'pointsPerWavelength', pointsPerWavelength);
  validateCapacity(id, 'maximumCellCount', maximumCellCount, 8, WAVE_EQUATION_MAXIMUM_CELLS);
  const getCount = (length: number, spacing: number) => Math.max(2, Math.round(length / spacing));
  const getCellCount = (spacing: number) =>
    getCount(width, spacing) * getCount(depth, spacing) * getCount(height, spacing);
  let cellSize =
    (Math.cbrt(width) * Math.cbrt(depth) * Math.cbrt(height)) / Math.cbrt(maximumCellCount);
  validatePositiveWaveNumber(id, 'derived cellSize', cellSize);
  if (getCellCount(cellSize) > maximumCellCount) {
    let lower = cellSize;
    let upper = Math.max(width, depth, height) / 2;
    while (true) {
      const middle = lower + (upper - lower) / 2;
      if (middle <= lower || middle >= upper) break;
      if (getCellCount(middle) > maximumCellCount) lower = middle;
      else upper = middle;
    }
    cellSize = upper;
  }
  validateRequirement(
    id,
    Math.min(width, depth, height) / cellSize >= 1.5,
    'maximumCellCount must permit two cells and half-cell rounding accuracy along every room axis'
  );
  const cellCountX = getCount(width, cellSize);
  const cellCountY = getCount(depth, cellSize);
  const cellCountZ = getCount(height, cellSize);
  const grid: WaveGrid3DDescriptor = {
    cellCountX,
    cellCountY,
    cellCountZ,
    cellSize,
    waveSpeed,
    origin: [cellSize / 2, cellSize / 2, cellSize / 2],
    timeStep: getStableTimeStep3D(cellSize, waveSpeed, courantSafetyFactor)
  };
  return {
    grid,
    modelledDimensions: [cellCountX * cellSize, cellCountY * cellSize, cellCountZ * cellSize],
    maximumValidFrequency: waveSpeed / (pointsPerWavelength * cellSize),
    cellCount: validateWaveGrid3D(id, grid)
  };
}

/** Near-field lattice with its added sponge layers, matched faces and sampling limit in Hz. */
export type NearFieldWaveGrid3D = {
  grid: WaveGrid3DDescriptor;
  maximumValidFrequency: number;
  absorbingLayerCells: number;
  faceAdmittances: typeof WAVE_ABSORBING_FACE_ADMITTANCES;
  cellCount: number;
};

/** Encloses a box specified in metres, centred on the supplied point, and surrounds it with sponge cells. */
export function createNearFieldWaveGrid3D(
  options: WaveGridSampling & {
    centre: Vector3Tuple;
    size?: number | Vector3Tuple;
    cellSize?: number;
    absorbingLayerCells?: number;
  }
): NearFieldWaveGrid3D {
  const id = 'createNearFieldWaveGrid3D';
  const {
    centre,
    size = 2,
    cellSize = 0.015,
    absorbingLayerCells = WAVE_EQUATION_DEFAULT_ABSORBING_LAYER_CELLS,
    pointsPerWavelength = DEFAULT_POINTS_PER_WAVELENGTH,
    waveSpeed = DEFAULT_WAVE_SPEED,
    courantSafetyFactor = 0.95
  } = options;
  validateWaveSponge3D(id, absorbingLayerCells);
  validatePositiveWaveNumber(id, 'cellSize', cellSize);
  validatePositiveWaveNumber(id, 'pointsPerWavelength', pointsPerWavelength);
  const dimensions = typeof size === 'number' ? [size, size, size] : size;
  for (let axis = 0; axis < 3; axis++) {
    validatePositiveWaveNumber(id, `size[${axis}]`, dimensions[axis]);
  }
  const padding = 2 * absorbingLayerCells;
  const cellCountX = Math.max(1, Math.ceil(dimensions[0] / cellSize)) + padding;
  const cellCountY = Math.max(1, Math.ceil(dimensions[1] / cellSize)) + padding;
  const cellCountZ = Math.max(1, Math.ceil(dimensions[2] / cellSize)) + padding;
  const grid: WaveGrid3DDescriptor = {
    cellCountX,
    cellCountY,
    cellCountZ,
    cellSize,
    waveSpeed,
    origin: [
      centre[0] - ((cellCountX - 1) * cellSize) / 2,
      centre[1] - ((cellCountY - 1) * cellSize) / 2,
      centre[2] - ((cellCountZ - 1) * cellSize) / 2
    ],
    timeStep: getStableTimeStep3D(cellSize, waveSpeed, courantSafetyFactor)
  };
  return {
    grid,
    absorbingLayerCells,
    faceAdmittances: WAVE_ABSORBING_FACE_ADMITTANCES,
    maximumValidFrequency: waveSpeed / (pointsPerWavelength * cellSize),
    cellCount: validateWaveGrid3D(id, grid)
  };
}

/**
 * Estimates 3D simulation work for a duration in seconds. Each full stencil reads topology
 * (u32), loss (f32), seven current pressures and one previous pressure, and writes one pressure
 * (44 logical bytes per cell-step before cache reuse). Solids and missing neighbours reduce
 * traffic. This excludes topology setup, initialization, sources and receiver sampling.
 * Field memory counts the two float32 pressure levels (8 bytes per cell). Topology and loss
 * use a separate 8 bytes of scratch per cell. The frequency estimate in Hz uses 8 ppw.
 */
export function estimateWaveSimulationCost3D(
  grid: WaveGrid3DDescriptor,
  simulatedSeconds: number
): WaveSimulationCost & {fieldMemoryBytes: number; maximumValidFrequency: number} {
  const id = 'estimateWaveSimulationCost3D';
  const cellCount = validateWaveGrid3D(id, grid);
  validateWaveCoefficient(id, 'simulatedSeconds', simulatedSeconds);
  const stepCount = Math.ceil(simulatedSeconds / grid.timeStep);
  const cellUpdates = cellCount * stepCount;
  validateRequirement(
    id,
    Number.isSafeInteger(cellUpdates),
    'cellUpdates must fit in a safe integer'
  );
  return {
    cellCount,
    stepCount,
    cellUpdates,
    bytesPerSubmissionStep: cellCount * 44,
    fieldMemoryBytes: cellCount * 8,
    maximumValidFrequency: grid.waveSpeed / (DEFAULT_POINTS_PER_WAVELENGTH * grid.cellSize)
  };
}
