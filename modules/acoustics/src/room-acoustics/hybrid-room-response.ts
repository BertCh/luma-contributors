// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Vector3Tuple} from '../modal-analysis/modal-model';
import {createHallWaveGrid3D} from '../wave-simulation/wave-equation-3d-grid';
import type {WaveGrid3DDescriptor} from '../wave-simulation/wave-equation-3d-types';
import {
  deconvolveRoomPressure,
  filterRoomCrossoverBand,
  getCrossoverOctaveEnergy
} from './hybrid-crossover';
import {
  createRoomSourcePulse,
  type RoomPressureResponse3D,
  type RoomWallAbsorption,
  simulateRoomPressureResponse3D
} from './hybrid-fdtd-room';
import {computeImpulseResponse, type RoomImpulseResponse} from './image-source-method';
import {type ImpulseResponseOptions, SPEED_OF_SOUND} from './room-types';

export {
  createRoomSourcePulse,
  getRoomSourceTerm,
  getShoeboxFaceAdmittances,
  simulateRoomPressureResponse3D
} from './hybrid-fdtd-room';
export type {
  RoomPressureResponse3D,
  RoomPressureSimulationOptions,
  RoomWallAbsorption
} from './hybrid-fdtd-room';

const MAXIMUM_DEFAULT_CROSSOVER_HZ = 200;
const MAXIMUM_DEFAULT_FDTD_SECONDS = 1.5;
const FDTD_CROSSFADE_SECONDS = 0.05;
const MAXIMUM_LEVEL_MATCH_DECIBELS = 12;

/** Image-source render settings and the low-frequency FDTD settings for an offline shoebox IR. */
export interface HybridImpulseResponseOptions extends ImpulseResponseOptions {
  /** LR4 crossover in Hz. Defaults to 60% of the usable band, capped at 200 Hz. */
  crossoverFrequency?: number;
  /** Maximum number of cubic cells. Defaults to 1,000,000. */
  maximumCellCount?: number;
  /** Minimum cells per wavelength for the grid's valid band. Defaults to 8. */
  pointsPerWavelength?: number;
  /** Wall admittance octave-band index. Defaults to 0 (125 Hz). */
  admittanceBandIndex?: number;
  /** Interpretation of wall absorption. Defaults to random incidence. */
  wallAbsorption?: RoomWallAbsorption;
  /** FDTD-only low band in seconds before a 50 ms overlap. Defaults to min(IR duration, 1.5 s). */
  fdtdDuration?: number;
  /** Whether to match octave energy at the crossover. Defaults to true. */
  levelMatching?: boolean;
  /** Precomputed pressure at the same audio rate, at the listener or left then right ear. */
  pressureResponse?: RoomPressureResponse3D;
}

/** Frequency limits, simulated extent, render costs and crossover calibration of the hybrid IR. */
export interface HybridImpulseResponseDiagnostics {
  /** LR4 crossover in Hz. */
  crossoverFrequency: number;
  /** Grid spacing and origin in metres, wave speed in m/s and step in seconds. */
  grid: WaveGrid3DDescriptor;
  /** Valid upper frequency of the grid in Hz. */
  maximumValidFrequency: number;
  /** Rounded, modelled shoebox dimensions in metres. */
  modelledDimensions: Vector3Tuple;
  /** Actual leapfrog step count, including pulse delay and any overlap. */
  fdtdStepCount: number;
  /** FDTD-only interval in seconds, before the handoff begins. */
  fdtdDuration: number;
  /** Time in milliseconds. For supplied pressure, fdtd records its original simulation time. */
  computeMilliseconds: {fdtd: number; imageSource: number; total: number};
  /**
   * Gain applied to the FDTD branch in dB, or zero when matching is disabled. Near zero when both
   * models agree. In rooms that are not diffuse at the crossover (for example the studio preset,
   * whose floor and ceiling absorb 1–2 % at 125 Hz) the image-source Eyring tail holds less
   * low-band energy than the FDTD field, and this gain is negative.
   */
  levelMatchDecibels: number;
  /** Octave-band squared pressure levels in dB before matching, relative to 1 Pa². */
  crossoverBandDecibels: {fdtd: number; imageSource: number};
  /** Source-to-listener geometric delay in seconds, at the centre for stereo. */
  directDelay: number;
}

/** Room impulse response with pressure channels and hybrid render diagnostics. */
export interface HybridRoomImpulseResponse extends RoomImpulseResponse {
  /** Grid, frequency and timing measurements for the FDTD and image-source paths. */
  diagnostics: HybridImpulseResponseDiagnostics;
}

function getRoomReceivers(options: ImpulseResponseOptions): readonly Vector3Tuple[] {
  const {listenerPosition, channelCount = 1, earSpacing = 0.175, listenerAzimuth = 0} = options;
  if (channelCount === 1) {
    return [listenerPosition];
  }
  // Same receiver geometry and order as computeImpulseResponse.
  const [width, depth, height] = listenerPosition;
  const earOffsetWidth = (earSpacing / 2) * Math.cos(listenerAzimuth);
  const earOffsetDepth = (earSpacing / 2) * Math.sin(listenerAzimuth);
  return [
    [width - earOffsetWidth, depth - earOffsetDepth, height],
    [width + earOffsetWidth, depth + earOffsetDepth, height]
  ];
}

function validatePressureResponse(response: RoomPressureResponse3D, channelCount: number): void {
  const {signals, stepCount, timeStep, grid, sourcePulse} = response;
  if (
    signals.length !== channelCount ||
    !Number.isSafeInteger(stepCount) ||
    stepCount < 0 ||
    signals.some(signal => !(signal instanceof Float64Array) || signal.length !== stepCount + 1)
  ) {
    throw new RangeError('pressureResponse must contain stepCount + 1 float64 samples per channel');
  }
  if (
    !(Number.isFinite(timeStep) && timeStep > 0 && timeStep === grid.timeStep) ||
    !(Number.isFinite(sourcePulse.delay) && sourcePulse.delay >= 0) ||
    !(Number.isFinite(sourcePulse.standardDeviation) && sourcePulse.standardDeviation > 0)
  ) {
    throw new RangeError(
      'pressureResponse must have a valid grid time step and source pulse in seconds'
    );
  }
}

/**
 * Combines a deconvolved, resampled FDTD low band with an image-source and diffuse-tail high band.
 * Matching uses a single gain for both ears, from the pressure energy in the octave centred at
 * the crossover (Hz). Its usable band ends at the grid validity limit or the lower of the
 * audio and grid Nyquist frequencies. The image-source low band takes over using a 50 ms raised cosine.
 * The simulation includes pressure through the overlap plus the pulse delay. If supplied pressure
 * ends earlier, the handoff moves within the available deconvolved interval.
 */
export function computeHybridImpulseResponse(
  options: HybridImpulseResponseOptions
): HybridRoomImpulseResponse {
  const start = performance.now();
  const imageSource = computeImpulseResponse(options);
  const imageSourceMilliseconds = performance.now() - start;
  const {sampleRate, channels: imageChannels} = imageSource;
  const {room, maximumCellCount, pointsPerWavelength, speedOfSound = SPEED_OF_SOUND} = options;
  const length = imageChannels[0].length;
  const duration = options.duration ?? length / sampleRate;
  const requestedDuration =
    options.fdtdDuration ?? Math.min(duration, MAXIMUM_DEFAULT_FDTD_SECONDS);
  if (!(Number.isFinite(requestedDuration) && requestedDuration >= 0)) {
    throw new RangeError('fdtdDuration must be finite and non-negative in seconds');
  }
  const plannedDuration = Math.min(duration, requestedDuration);
  const plannedEnd =
    plannedDuration > 0 ? Math.min(duration, plannedDuration + FDTD_CROSSFADE_SECONDS) : 0;
  const hall =
    options.pressureResponse ??
    createHallWaveGrid3D(room, {maximumCellCount, pointsPerWavelength, waveSpeed: speedOfSound});
  const {grid, maximumValidFrequency, modelledDimensions} = hall;
  const usableFrequency = Math.min(maximumValidFrequency, 0.5 / grid.timeStep, sampleRate / 2);
  const crossoverFrequency =
    options.crossoverFrequency ?? Math.min(MAXIMUM_DEFAULT_CROSSOVER_HZ, 0.6 * usableFrequency);
  if (!(crossoverFrequency > 0 && crossoverFrequency < usableFrequency)) {
    throw new RangeError(
      'crossoverFrequency must be positive and below the valid grid and audio bandwidth in Hz'
    );
  }

  let pressure = options.pressureResponse;
  if (pressure) {
    validatePressureResponse(pressure, imageChannels.length);
  } else if (plannedEnd > 0) {
    const pulse = createRoomSourcePulse(maximumValidFrequency);
    pressure = simulateRoomPressureResponse3D({
      ...options,
      receiverPositions: getRoomReceivers(options),
      duration: plannedEnd + pulse.delay
    });
  }
  const availableDuration = pressure
    ? Math.max(0, pressure.stepCount * pressure.timeStep - pressure.sourcePulse.delay)
    : 0;
  const usableDuration = Math.min(plannedEnd, availableDuration);
  const fadeStart =
    usableDuration < plannedEnd
      ? Math.max(0, Math.min(plannedDuration, usableDuration - FDTD_CROSSFADE_SECONDS))
      : plannedDuration;
  const fadeDuration =
    usableDuration < plannedEnd
      ? Math.min(FDTD_CROSSFADE_SECONDS, usableDuration - fadeStart)
      : FDTD_CROSSFADE_SECONDS;
  const usableLength = Math.min(length, Math.ceil(usableDuration * sampleRate));
  const matchLength = Math.min(usableLength, Math.ceil(fadeStart * sampleRate));

  const deconvolved =
    pressure && usableLength > 0
      ? pressure.signals.map(signal =>
          deconvolveRoomPressure(
            signal.subarray(
              0,
              Math.ceil((usableDuration + pressure.sourcePulse.delay) / pressure.timeStep) + 1
            ),
            pressure.timeStep,
            sampleRate,
            pressure.sourcePulse,
            maximumValidFrequency,
            usableLength
          )
        )
      : [];
  let pressureBandEnergy = 0;
  let imageBandEnergy = 0;
  for (let channelIndex = 0; channelIndex < deconvolved.length; channelIndex++) {
    pressureBandEnergy += getCrossoverOctaveEnergy(
      deconvolved[channelIndex],
      matchLength,
      crossoverFrequency,
      sampleRate
    );
    imageBandEnergy += getCrossoverOctaveEnergy(
      imageChannels[channelIndex],
      matchLength,
      crossoverFrequency,
      sampleRate
    );
  }
  const crossoverBandDecibels = {
    fdtd: 10 * Math.log10(pressureBandEnergy / imageChannels.length),
    imageSource: 10 * Math.log10(imageBandEnergy / imageChannels.length)
  };
  const levelMatchDecibels =
    options.levelMatching !== false && imageBandEnergy > 0 && pressureBandEnergy > 0
      ? Math.max(
          -MAXIMUM_LEVEL_MATCH_DECIBELS,
          Math.min(
            MAXIMUM_LEVEL_MATCH_DECIBELS,
            crossoverBandDecibels.imageSource - crossoverBandDecibels.fdtd
          )
        )
      : 0;
  const gain = 10 ** (levelMatchDecibels / 20);
  const fadeStartSample = fadeStart * sampleRate;
  const fadeLength = fadeDuration * sampleRate;
  const channels = imageChannels.map((signal, channelIndex) => {
    const low = filterRoomCrossoverBand(signal, sampleRate, crossoverFrequency, 'lowpass');
    const high = filterRoomCrossoverBand(signal, sampleRate, crossoverFrequency, 'highpass');
    const pressureChannel = deconvolved[channelIndex];
    if (pressureChannel) {
      const pressureLow = filterRoomCrossoverBand(
        pressureChannel,
        sampleRate,
        crossoverFrequency,
        'lowpass'
      );
      for (let sampleIndex = 0; sampleIndex < usableLength; sampleIndex++) {
        const fraction = Math.max(0, Math.min(1, (sampleIndex - fadeStartSample) / fadeLength));
        const imageWeight = 0.5 - 0.5 * Math.cos(Math.PI * fraction);
        low[sampleIndex] =
          (1 - imageWeight) * gain * pressureLow[sampleIndex] + imageWeight * low[sampleIndex];
      }
    }
    return Float32Array.from(low, (value, sampleIndex) => value + high[sampleIndex]);
  });
  return {
    ...imageSource,
    channels,
    diagnostics: {
      crossoverFrequency,
      grid,
      maximumValidFrequency,
      modelledDimensions,
      fdtdStepCount: pressure?.stepCount ?? 0,
      fdtdDuration: fadeStart,
      computeMilliseconds: {
        fdtd: pressure?.computeMilliseconds ?? 0,
        imageSource: imageSourceMilliseconds,
        total: performance.now() - start
      },
      levelMatchDecibels,
      crossoverBandDecibels,
      directDelay: imageSource.directDelay
    }
  };
}
