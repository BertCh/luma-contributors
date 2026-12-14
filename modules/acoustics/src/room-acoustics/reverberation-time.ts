// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getAirAttenuationCoefficients} from './materials';
import {
  OCTAVE_BAND_CENTER_FREQUENCIES,
  type OctaveBandValues,
  type RoomGeometry,
  SPEED_OF_SOUND
} from './room-types';

/** Parameters for the diffuse-field reverberation time estimate. */
export interface ReverberationTimeOptions {
  /** The diffuse-field formula. Defaults to Sabine. */
  formula?: 'sabine' | 'eyring';
  /** Include atmospheric energy absorption. Defaults to false. */
  airAbsorption?: boolean;
  /** Speed of sound in metres per second. Defaults to 343. */
  speedOfSound?: number;
}

/** Relative decay levels used to fit a straight line to a Schroeder decay curve. */
export interface ReverberationTimeMeasurementOptions {
  /** Upper end of the fit interval, in decibels, default -5 dB. */
  startDecibels?: number;
  /** Lower end of the fit interval, in decibels, default -35 dB. */
  endDecibels?: number;
}

/** Linear regression of a backwards-integrated energy decay. */
export interface ReverberationTimeMeasurement {
  /** Time for a 60 dB decay in seconds, extrapolated from the fitted line. */
  reverberationTime: number;
  /** Slope of the fitted line in decibels per second. */
  decayRate: number;
  /** Dimensionless Pearson correlation of time and decibels. A straight decay gives -1. */
  fitCorrelation: number;
}

/** Returns the interior volume in cubic metres. */
export function getRoomVolume(room: RoomGeometry): number {
  return room.width * room.depth * room.height;
}

/** Returns the combined area of all six room faces in square metres. */
export function getRoomSurfaceArea(room: RoomGeometry): number {
  return 2 * (room.width * room.depth + room.width * room.height + room.depth * room.height);
}

function getSurfaceFaces(room: RoomGeometry) {
  const {width, depth, height, surfaces} = room;
  return [
    {area: depth * height, material: surfaces.left, name: 'left'},
    {area: depth * height, material: surfaces.right, name: 'right'},
    {area: width * height, material: surfaces.front, name: 'front'},
    {area: width * height, material: surfaces.back, name: 'back'},
    {area: width * depth, material: surfaces.floor, name: 'floor'},
    {area: width * depth, material: surfaces.ceiling, name: 'ceiling'}
  ];
}

/** Returns the area-weighted fraction of energy absorbed in each octave band. */
export function getMeanAbsorption(room: RoomGeometry): OctaveBandValues {
  const surfaceArea = getRoomSurfaceArea(room);
  const mean: [number, number, number, number, number, number] = [0, 0, 0, 0, 0, 0];
  for (const {area, material, name} of getSurfaceFaces(room)) {
    for (let band = 0; band < mean.length; band++) {
      const absorption = material.absorption[band];
      if (!(absorption >= 0 && absorption <= 1)) {
        throw new RangeError(`room.surfaces.${name}.absorption[${band}] must be between 0 and 1`);
      }
      mean[band] += area * absorption;
    }
  }
  for (let band = 0; band < mean.length; band++) {
    mean[band] = Math.min(1, mean[band] / surfaceArea);
  }
  return mean;
}

/**
 * Returns the area-weighted fraction of reflected energy scattered into the diffuse field.
 * @internal
 */
export function getMeanScattering(room: RoomGeometry): number {
  let scatteringArea = 0;
  for (const {area, material, name} of getSurfaceFaces(room)) {
    const scattering = material.scattering ?? 0;
    if (!(scattering >= 0 && scattering <= 1)) {
      throw new RangeError(`room.surfaces.${name}.scattering must be between 0 and 1`);
    }
    scatteringArea += area * scattering;
  }
  return Math.min(1, scatteringArea / getRoomSurfaceArea(room));
}

/** Returns the perceptual mixing-time estimate in seconds, using sqrt(volume in m³) milliseconds. */
export function getMixingTime(room: RoomGeometry): number {
  return Math.sqrt(getRoomVolume(room)) / 1000;
}

/**
 * Estimates diffuse-field T60 in seconds in each octave band. The loss term is the Sabine equivalent
 * absorption area or the Eyring logarithmic area, plus 4 × air attenuation × volume when enabled.
 * A lossless band has infinite T60, and Eyring gives zero for perfectly absorbing surfaces.
 */
export function estimateReverberationTime(
  room: RoomGeometry,
  {
    formula = 'sabine',
    airAbsorption = false,
    speedOfSound = SPEED_OF_SOUND
  }: ReverberationTimeOptions = {}
): OctaveBandValues {
  for (const dimension of ['width', 'depth', 'height'] as const) {
    if (!(room[dimension] > 0 && Number.isFinite(room[dimension]))) {
      throw new RangeError(`room.${dimension} must be finite and positive in metres`);
    }
  }
  if (!(speedOfSound > 0 && Number.isFinite(speedOfSound))) {
    throw new RangeError('speedOfSound must be finite and positive in metres per second');
  }
  const surfaceArea = getRoomSurfaceArea(room);
  const volume = getRoomVolume(room);
  const mean = getMeanAbsorption(room);
  const attenuation = airAbsorption ? getAirAttenuationCoefficients() : undefined;
  const numerator = (24 * Math.LN10 * volume) / speedOfSound;
  const times: [number, number, number, number, number, number] = [0, 0, 0, 0, 0, 0];
  for (let band = 0; band < OCTAVE_BAND_CENTER_FREQUENCIES.length; band++) {
    const wallLoss = surfaceArea * (formula === 'eyring' ? -Math.log1p(-mean[band]) : mean[band]);
    const airLoss = attenuation ? 4 * attenuation[band] * volume : 0;
    times[band] = numerator / (wallLoss + airLoss);
  }
  return times;
}

/**
 * Returns the remaining squared impulse-response pressure in decibels, relative to the total energy.
 * Trailing silence (or an entirely silent response) has a level of negative infinity.
 */
export function computeSchroederDecay(impulseResponse: Float32Array | Float64Array): Float64Array {
  const decay = new Float64Array(impulseResponse.length);
  let energy = 0;
  for (let sample = impulseResponse.length - 1; sample >= 0; sample--) {
    energy += impulseResponse[sample] ** 2;
    decay[sample] = energy;
  }
  if (!Number.isFinite(energy)) {
    throw new Error('Cannot compute Schroeder decay from non-finite impulse response energy');
  }
  if (energy === 0) {
    return decay.fill(-Infinity);
  }
  const totalDecibels = 10 * Math.log10(energy);
  for (let sample = 0; sample < decay.length; sample++) {
    decay[sample] = 10 * Math.log10(decay[sample]) - totalDecibels;
  }
  return decay;
}

/**
 * Measures T60 in seconds by least-squares extrapolation of the Schroeder decay in decibels.
 * The default fit uses the -5 to -35 dB T30 interval. Throws if the fit interval is unavailable.
 */
export function measureReverberationTime(
  impulseResponse: Float32Array | Float64Array,
  sampleRate: number,
  {startDecibels = -5, endDecibels = -35}: ReverberationTimeMeasurementOptions = {}
): ReverberationTimeMeasurement {
  if (!(sampleRate > 0 && Number.isFinite(sampleRate))) {
    throw new RangeError('sampleRate must be finite and positive in samples per second');
  }
  if (!(startDecibels <= 0 && endDecibels < startDecibels && Number.isFinite(endDecibels))) {
    throw new RangeError('The fit requires finite levels with endDecibels < startDecibels <= 0 dB');
  }
  const decay = computeSchroederDecay(impulseResponse);
  const startSample = decay.findIndex(level => level <= startDecibels);
  const endCrossing = decay.findIndex(level => level <= endDecibels);
  if (endCrossing < 0) {
    throw new Error(`Schroeder decay does not reach endDecibels (${endDecibels} dB)`);
  }
  const endSample = decay[endCrossing] === endDecibels ? endCrossing : endCrossing - 1;
  if (startSample >= endSample) {
    throw new Error(
      `Schroeder decay has too few samples between ${startDecibels} and ${endDecibels} dB`
    );
  }
  const fit = fitSchroederDecay(decay, sampleRate, startSample, endSample);
  if (!fit) {
    throw new Error('Schroeder decay has no negative slope in the requested fit interval');
  }
  return fit;
}

/**
 * Fits a finite, inclusive sample interval of a Schroeder curve in decibels,
 * using sampleRate in samples per second.
 * @internal
 */
export function fitSchroederDecay(
  decay: Float64Array,
  sampleRate: number,
  startSample: number,
  endSample: number
): ReverberationTimeMeasurement | undefined {
  let decibelSum = 0;
  for (let sample = startSample; sample <= endSample; sample++) {
    decibelSum += decay[sample];
  }
  const meanDecibels = decibelSum / (endSample - startSample + 1);
  const meanSample = (startSample + endSample) / 2;
  let sampleVariance = 0;
  let levelVariance = 0;
  let covariance = 0;
  for (let sample = startSample; sample <= endSample; sample++) {
    const centeredSample = sample - meanSample;
    const centeredDecibels = decay[sample] - meanDecibels;
    sampleVariance += centeredSample ** 2;
    levelVariance += centeredDecibels ** 2;
    covariance += centeredSample * centeredDecibels;
  }
  if (covariance >= 0) {
    return undefined;
  }
  const decayRate = (covariance / sampleVariance) * sampleRate;
  return {
    reverberationTime: -60 / decayRate,
    decayRate,
    fitCorrelation: covariance / Math.sqrt(sampleVariance * levelVariance)
  };
}
