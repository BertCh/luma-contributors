// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Vector3Tuple} from '../modal-analysis/modal-model';
import {WaveEquation3DSimulator} from '../wave-simulation/wave-equation-3d-cpu';
import {
  createHallWaveGrid3D,
  getAdmittanceFromAbsorption,
  getAdmittanceFromRandomIncidenceAbsorption
} from '../wave-simulation/wave-equation-3d-grid';
import type {
  WaveFaceAdmittances3D,
  WaveGrid3DDescriptor
} from '../wave-simulation/wave-equation-3d-types';
import {OCTAVE_BAND_CENTER_FREQUENCIES, type RoomGeometry, SPEED_OF_SOUND} from './room-types';

/** How material energy absorption is interpreted for the FDTD boundary. */
export type RoomWallAbsorption = 'random-incidence' | 'normal-incidence';

/**
 * Converts one design octave (default 125 Hz) to real wall admittances in
 * [left, right, front, back, floor, ceiling] order. A scalar per face cannot model
 * frequency-dependent impedance. The default matches the Paris random-incidence average.
 */
export function getShoeboxFaceAdmittances(
  room: RoomGeometry,
  bandIndex = 0,
  wallAbsorption: RoomWallAbsorption = 'random-incidence'
): WaveFaceAdmittances3D {
  if (
    !Number.isInteger(bandIndex) ||
    bandIndex < 0 ||
    bandIndex >= OCTAVE_BAND_CENTER_FREQUENCIES.length
  ) {
    throw new RangeError('bandIndex must be an octave-band index from 0 through 5');
  }
  if (wallAbsorption !== 'random-incidence' && wallAbsorption !== 'normal-incidence') {
    throw new RangeError('wallAbsorption must be random-incidence or normal-incidence');
  }
  const getAdmittance =
    wallAbsorption === 'normal-incidence'
      ? getAdmittanceFromAbsorption
      : getAdmittanceFromRandomIncidenceAbsorption;
  const {left, right, front, back, floor, ceiling} = room.surfaces;
  return [
    getAdmittance(left.absorption[bandIndex]),
    getAdmittance(right.absorption[bandIndex]),
    getAdmittance(front.absorption[bandIndex]),
    getAdmittance(back.absorption[bandIndex]),
    getAdmittance(floor.absorption[bandIndex]),
    getAdmittance(ceiling.absorption[bandIndex])
  ];
}

/** Receiver pressures on a 3D room lattice, with the source pulse still present. */
export interface RoomPressureResponse3D {
  /** Grid step in seconds. */
  timeStep: number;
  /** Pascal samples in receiver order. Sample k is after k steps, including k = 0. */
  signals: Float64Array[];
  /** Gaussian standard deviation and delay in seconds. An absent kind denotes legacy pressure. */
  sourcePulse: {
    standardDeviation: number;
    delay: number;
    kind?: 'gaussian' | 'gaussian-derivative';
  };
  /** Grid spacing and origin in metres, wave speed in m/s and step in seconds. */
  grid: WaveGrid3DDescriptor;
  /** Upper frequency in Hz from the grid's points-per-wavelength criterion. */
  maximumValidFrequency: number;
  /** Face-to-face grid dimensions in metres, after rounding to cubic cells. */
  modelledDimensions: Vector3Tuple;
  /** Number of grid steps. Each signal contains stepCount + 1 samples. */
  stepCount: number;
  /** Wall-clock simulation time in milliseconds, including setup. */
  computeMilliseconds: number;
}

/** Inputs for an offline pressure simulation in an empty shoebox. */
export interface RoomPressureSimulationOptions {
  /** Room dimensions in metres and wall materials. */
  room: RoomGeometry;
  /** Monopole position in metres in room coordinates. */
  sourcePosition: Vector3Tuple;
  /** Receiver positions in metres in room coordinates. */
  receiverPositions: readonly Vector3Tuple[];
  /** Simulated duration in seconds, rounded up to a grid step. */
  duration: number;
  /** Audio samples per second used for source normalization. */
  sampleRate: number;
  /** Maximum number of cubic cells. Defaults to 1,000,000. */
  maximumCellCount?: number;
  /** Spatial resolution in cells per wavelength. Defaults to 8. */
  pointsPerWavelength?: number;
  /** Zero-based octave-band index for the wall impedance. Defaults to 0 (125 Hz). */
  admittanceBandIndex?: number;
  /** Interpretation of wall absorption. Defaults to random incidence. */
  wallAbsorption?: RoomWallAbsorption;
  /** Speed of sound in metres per second. Defaults to 343. */
  speedOfSound?: number;
}

/**
 * Designs a zero-mean source from the derivative of a Gaussian. The underlying Gaussian
 * spectrum falls to 0.001 at maximumValidFrequency (Hz). The optional Gaussian kind is
 * available for legacy callers that integrate the direct pulse rather than deconvolving it.
 */
export function createRoomSourcePulse(
  maximumValidFrequency: number,
  kind: NonNullable<RoomPressureResponse3D['sourcePulse']['kind']> = 'gaussian-derivative'
): RoomPressureResponse3D['sourcePulse'] {
  if (!(Number.isFinite(maximumValidFrequency) && maximumValidFrequency > 0)) {
    throw new RangeError('maximumValidFrequency must be finite and positive in Hz');
  }
  const standardDeviation = Math.sqrt(Math.log(1000) / 2) / (Math.PI * maximumValidFrequency);
  return {standardDeviation, delay: 5 * standardDeviation, kind};
}

/**
 * Evaluates the leapfrog source term S in Pa at stepIndex × timeStep. timeStep, Gaussian width
 * and delay are in seconds, cellSize in metres, waveSpeed in m/s, and sampleRate in samples/s.
 * For GPUWaveEquation3D, write these values into its step-major source port using the global
 * step index across consecutive submissions.
 */
export function getRoomSourceTerm(
  timeStep: number,
  cellSize: number,
  waveSpeed: number,
  sampleRate: number,
  {standardDeviation, delay, kind}: RoomPressureResponse3D['sourcePulse'],
  stepIndex: number
): number {
  const time = stepIndex * timeStep;
  const relativeTime = time - delay;
  const normalization = Math.sqrt(2 * Math.PI) * standardDeviation;
  let pulse: number;
  if (kind === 'gaussian-derivative') {
    // Differentiate the compact pulse at half-steps. Truncating the Gaussian before
    // taking differences makes the integrated volume acceleration telescope to zero.
    const before = relativeTime - timeStep / 2;
    const after = relativeTime + timeStep / 2;
    const left = Math.abs(before) < delay ? Math.exp(-0.5 * (before / standardDeviation) ** 2) : 0;
    const right = Math.abs(after) < delay ? Math.exp(-0.5 * (after / standardDeviation) ** 2) : 0;
    pulse = (standardDeviation * (right - left)) / (timeStep * normalization);
  } else {
    pulse = Math.exp(-0.5 * (relativeTime / standardDeviation) ** 2) / normalization;
  }
  return (timeStep ** 2 * 4 * Math.PI * waveSpeed ** 2 * pulse) / (cellSize ** 3 * sampleRate);
}

function validateRoomPosition(room: RoomGeometry, position: Vector3Tuple, name: string): void {
  if (
    !(position[0] >= 0 && position[0] <= room.width) ||
    !(position[1] >= 0 && position[1] <= room.depth) ||
    !(position[2] >= 0 && position[2] <= room.height)
  ) {
    throw new RangeError(`${name} must be inside the shoebox in metres`);
  }
}

function getNearestAxisCell(
  coordinate: number,
  origin: number,
  cellSize: number,
  cellCount: number
): number {
  return Math.min(cellCount - 1, Math.max(0, Math.round((coordinate - origin) / cellSize)));
}

/**
 * Simulates room pressure in Pa using a point monopole at the nearest cell centre and trilinear
 * receivers. Inside the modelled room the source can move by up to √3·h/2 when snapped to the
 * lattice. Positions beyond an inward-rounded wall clamp to the last cell centre. Uniform damping
 * is zero because atmospheric absorption is negligible over room paths below ~250 Hz
 * (see the ISO 9613-1 values in materials.ts). Only the wall impedance dissipates energy.
 *
 * The retarded free-space Green's function of ∂²p/∂t² − c²∇²p = F(t)δ(x − xₛ) gives
 * p(r,t) = F(t − r/c)/(4πc²r). Integrating the delta over a cubic cell and using the centred
 * time difference gives Sⁿ = Δt²F(nΔt)/h³. Use F(t) = 4πc²σG′(t − t₀)/sampleRate,
 * a finite-volume monopole pulse. Removing the source wavelet restores direct-path amplitude
 * 1/r at the audio sample rate.
 *
 * To build the same response on GPU, use the same hall grid, wall admittances and source cell.
 * Use createRoomSourcePulse and getRoomSourceTerm for step-major sources. Record the surrounding
 * receiver cells through GPUWaveEquation3D, combine them with the CPU trilinear weights, and
 * convert each channel to Float64Array. The GPU samples before each step, so use the last
 * output.current for the final sample. GPU stencil arithmetic uses float32 precision.
 */
export function simulateRoomPressureResponse3D(
  options: RoomPressureSimulationOptions
): RoomPressureResponse3D {
  const start = performance.now();
  const {
    room,
    sourcePosition,
    receiverPositions,
    duration,
    sampleRate,
    maximumCellCount,
    pointsPerWavelength,
    admittanceBandIndex,
    wallAbsorption,
    speedOfSound = SPEED_OF_SOUND
  } = options;
  if (!(Number.isFinite(duration) && duration >= 0)) {
    throw new RangeError('duration must be finite and non-negative in seconds');
  }
  if (!(Number.isFinite(sampleRate) && sampleRate > 0)) {
    throw new RangeError('sampleRate must be finite and positive in samples per second');
  }
  const {grid, maximumValidFrequency, modelledDimensions} = createHallWaveGrid3D(room, {
    maximumCellCount,
    pointsPerWavelength,
    waveSpeed: speedOfSound
  });
  validateRoomPosition(room, sourcePosition, 'sourcePosition');
  for (const receiverPosition of receiverPositions) {
    validateRoomPosition(room, receiverPosition, 'receiverPosition');
  }
  const {cellSize, origin, cellCountX, cellCountY, cellCountZ, timeStep, waveSpeed} = grid;
  const stepCount = Math.ceil(duration / timeStep);
  if (!Number.isSafeInteger(stepCount + 1)) {
    throw new RangeError('duration must fit a safe integer count of grid samples');
  }
  const simulator = new WaveEquation3DSimulator({
    grid,
    faceAdmittances: getShoeboxFaceAdmittances(room, admittanceBandIndex, wallAbsorption)
  });
  const x = getNearestAxisCell(sourcePosition[0], origin[0], cellSize, cellCountX);
  const y = getNearestAxisCell(sourcePosition[1], origin[1], cellSize, cellCountY);
  const z = getNearestAxisCell(sourcePosition[2], origin[2], cellSize, cellCountZ);
  const sourceCells = Uint32Array.of(simulator.getCellIndex(x, y, z));
  const sourceValues = new Float64Array(1);
  const signals = receiverPositions.map(() => new Float64Array(stepCount + 1));
  const sourcePulse = createRoomSourcePulse(maximumValidFrequency);
  for (let stepIndex = 0; stepIndex < stepCount; stepIndex++) {
    sourceValues[0] = getRoomSourceTerm(
      timeStep,
      cellSize,
      waveSpeed,
      sampleRate,
      sourcePulse,
      stepIndex
    );
    simulator.step();
    simulator.addCellSources(sourceCells, sourceValues);
    for (let receiverIndex = 0; receiverIndex < signals.length; receiverIndex++) {
      signals[receiverIndex][stepIndex + 1] = simulator.samplePosition(
        receiverPositions[receiverIndex]
      );
    }
  }
  return {
    timeStep,
    signals,
    sourcePulse,
    grid,
    maximumValidFrequency,
    modelledDimensions,
    stepCount,
    computeMilliseconds: performance.now() - start
  };
}
