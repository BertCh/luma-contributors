// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  splitOctaveBands,
  OCTAVE_BAND_CENTER_FREQUENCIES
} from '../signal-processing/octave-band-filter';
import {computeSchroederDecay, fitSchroederDecay} from './reverberation-time';

/** All measured metrics for a broadband impulse response or one octave band. */
export interface RoomDecayMetrics {
  /** Reverberation time in seconds extrapolated from the −5 to −35 dB slope, or NaN without a fit. */
  reverberationTime: number;
  /** Early decay time in seconds extrapolated from the 0 to −10 dB slope, or NaN without a fit. */
  earlyDecayTime: number;
  /** Early-to-late energy ratio in dB, split at 80 ms after arrival. NaN for silence. */
  clarity80: number;
  /** Fraction of total energy arriving within 50 ms, from 0 to 1. NaN for silence. */
  definition50: number;
}

/** Impulse-response metrics for a single octave band. */
export interface RoomOctaveBandMetrics extends RoomDecayMetrics {
  /** Octave band center frequency in hertz. */
  centerFrequency: number;
}

/** Measured room-acoustic metrics of one impulse response channel. */
export interface RoomAcousticMetrics {
  /** One result per octave band, in ascending center frequency order. */
  bands: RoomOctaveBandMetrics[];
  /** Metrics measured on the unfiltered channel. */
  broadband: RoomDecayMetrics;
}

function findDirectArrival(response: Float32Array | Float64Array): number {
  let peak = 0;
  let peakSample = 0;
  for (let sample = 0; sample < response.length; sample++) {
    const pressure = Math.abs(response[sample]);
    if (!Number.isFinite(pressure)) {
      throw new RangeError('impulseResponse must contain finite pressure samples');
    }
    if (pressure > peak) {
      peak = pressure;
      peakSample = sample;
    }
  }
  const threshold = peak * 0.1;
  for (let sample = 0; sample < peakSample; sample++) {
    if (Math.abs(response[sample]) >= threshold) {
      return sample;
    }
  }
  return peakSample;
}

function measureDecayInterval(
  decay: Float64Array,
  sampleRate: number,
  startDecibels: number,
  endDecibels: number
): number {
  const start = decay.findIndex(level => level <= startDecibels);
  const crossing = decay.findIndex(level => level <= endDecibels);
  // Trailing silence is not a measured crossing of the lower fit level.
  if (start < 0 || !Number.isFinite(decay[crossing])) {
    return NaN;
  }
  const end = decay[crossing] === endDecibels ? crossing : crossing - 1;
  const fit = end > start ? fitSchroederDecay(decay, sampleRate, start, end) : undefined;
  return fit?.reverberationTime ?? NaN;
}

function measureRoomDecay(
  response: Float32Array | Float64Array,
  sampleRate: number
): RoomDecayMetrics {
  const decay = computeSchroederDecay(response);
  const definitionCutoff = Math.ceil(0.05 * sampleRate);
  const clarityCutoff = Math.ceil(0.08 * sampleRate);
  let definitionEnergy = 0;
  let energyBetweenCutoffs = 0;
  let lateEnergy = 0;
  for (let sample = 0; sample < response.length; sample++) {
    const energy = response[sample] ** 2;
    if (sample < definitionCutoff) {
      definitionEnergy += energy;
    } else if (sample < clarityCutoff) {
      energyBetweenCutoffs += energy;
    } else {
      lateEnergy += energy;
    }
  }
  const earlyEnergy = definitionEnergy + energyBetweenCutoffs;
  return {
    reverberationTime: measureDecayInterval(decay, sampleRate, -5, -35),
    earlyDecayTime: measureDecayInterval(decay, sampleRate, 0, -10),
    clarity80: 10 * Math.log10(earlyEnergy / lateEnergy),
    definition50: definitionEnergy / (earlyEnergy + lateEnergy)
  };
}

/**
 * Measures T30-based T60, EDT, C80, and D50 on a single pressure channel sampled in samples
 * per second. Time zero for all bands is the first broadband sample within 20 dB of the
 * absolute peak, or the peak itself if it is first. Octave filtering is zero-phase.
 */
export function computeRoomAcousticMetrics(
  impulseResponse: Float32Array | Float64Array,
  sampleRate: number
): RoomAcousticMetrics {
  if (!(sampleRate > 0 && Number.isFinite(sampleRate))) {
    throw new RangeError('sampleRate must be finite and positive in samples per second');
  }
  const onset = findDirectArrival(impulseResponse);
  const broadband = measureRoomDecay(impulseResponse.subarray(onset), sampleRate);
  const bands = splitOctaveBands(impulseResponse, sampleRate, {mode: 'analysis'}).map(
    (signal, bandIndex) => ({
      centerFrequency: OCTAVE_BAND_CENTER_FREQUENCIES[bandIndex],
      ...measureRoomDecay(signal.subarray(onset), sampleRate)
    })
  );
  return {bands, broadband};
}
