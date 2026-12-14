// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  computeInverseRealFourierTransform,
  createRealFourierTransformPlan,
  getNextPowerOfTwo
} from '../signal-processing/fourier-transform';
import {OCTAVE_BAND_CENTER_FREQUENCIES, type OctaveBandValues} from './room-types';

const BAND_COUNT = OCTAVE_BAND_CENTER_FREQUENCIES.length;
const CALIBRATION_SECONDS = 1;
const SYNTHESIS_CROSSOVER_ORDER = 6;

function createBandNoise(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    // Mulberry32.
    state = (state + 0x6d2b79f5) >>> 0;
    let mixed = Math.imul(state ^ (state >>> 15), 1 | state);
    mixed ^= mixed + Math.imul(mixed ^ (mixed >>> 7), 61 | mixed);
    return (((mixed ^ (mixed >>> 14)) >>> 0) + 0.5) / 2 ** 32;
  };
}

export function getLateWeight(time: number, mixingTime: number, crossfadeTime: number): number {
  if (time < mixingTime) return 0;
  if (time >= mixingTime + crossfadeTime) return 1;
  return Math.sin((Math.PI * (time - mixingTime)) / (2 * crossfadeTime)) ** 2;
}

/**
 * A diffuse shell has 4πr²c/(V × sampleRate) image arrivals per sample. Incoherent
 * pressure energy per image is 1/r². The spectrum therefore starts with this flat
 * total power, then each band's pressure falls according to its Eyring decay.
 */
export function createDiffuseTail(
  length: number,
  sampleRate: number,
  referencePower: number,
  reverberationTimes: OctaveBandValues,
  calibrationStart: number,
  seed: number
): {signal: Float64Array; getMeanPower: (start: number, end: number) => number} {
  const signal = new Float64Array(length);
  const calibrationLength = Math.max(1, Math.ceil(CALIBRATION_SECONDS * sampleRate));
  const size = getNextPowerOfTwo(Math.max(2, length, calibrationStart + calibrationLength));
  const plan = createRealFourierTransformPlan(size);
  const real = new Float64Array(plan.binCount);
  const imaginary = new Float64Array(plan.binCount);
  const bandNoise = new Float64Array(size);
  const bandPowers = new Float64Array(BAND_COUNT);
  const decayRates = reverberationTimes.map(time => (time > 0 ? (3 * Math.LN10) / time : 0));
  const crossovers = OCTAVE_BAND_CENTER_FREQUENCIES.slice(0, -1)
    .map(frequency => frequency * Math.SQRT2)
    .filter(frequency => frequency < sampleRate / 2);
  for (let band = 0; band <= crossovers.length; band++) {
    if (reverberationTimes[band] === 0) continue;
    const random = createBandNoise(seed + Math.imul(band, 0x85ebca6b));
    const lower = crossovers[band - 1];
    const upper = crossovers[band];
    for (let bin = 0; bin < plan.binCount; bin++) {
      const frequency = (bin * sampleRate) / size;
      // Differences of nested low passes partition unity in POWER. Taking the square
      // root gives the pressure gain for independent noises. This bank is for synthesis.
      const upperPower =
        upper === undefined ? 1 : 1 / (1 + (frequency / upper) ** (2 * SYNTHESIS_CROSSOVER_ORDER));
      const lowerPower =
        lower === undefined ? 0 : 1 / (1 + (frequency / lower) ** (2 * SYNTHESIS_CROSSOVER_ORDER));
      const power = upperPower - lowerPower;
      const magnitude = Math.sqrt(size * power);
      const phase = 2 * Math.PI * random();
      if (bin === 0 || bin === plan.binCount - 1) {
        real[bin] = phase < Math.PI ? magnitude : -magnitude;
        imaginary[bin] = 0;
        bandPowers[band] += power / size;
      } else {
        real[bin] = magnitude * Math.cos(phase);
        imaginary[bin] = magnitude * Math.sin(phase);
        bandPowers[band] += (2 * power) / size;
      }
    }
    computeInverseRealFourierTransform(plan, real, imaginary, bandNoise);
    // Match the Parseval power in a stationary second after the fade, including
    // for short renders. Applying the known envelope afterwards avoids giving
    // the first few cycles excessive influence on the normalization.
    let calibrationEnergy = 0;
    for (let sample = calibrationStart; sample < calibrationStart + calibrationLength; sample++) {
      calibrationEnergy += bandNoise[sample] ** 2;
    }
    if (calibrationEnergy === 0) continue;
    const scale = Math.sqrt(
      (referencePower * bandPowers[band] * calibrationLength) / calibrationEnergy
    );
    const decayPerSample = Math.exp(-decayRates[band] / sampleRate);
    let envelope = scale;
    for (let sample = 0; sample < length; sample++) {
      signal[sample] += envelope * bandNoise[sample];
      envelope *= decayPerSample;
    }
  }
  return {
    signal,
    getMeanPower: (start, end) =>
      bandPowers.reduce((sum, power, band) => {
        if (power === 0) return sum;
        const rate = 2 * decayRates[band];
        const meanEnvelope =
          rate === 0
            ? 1
            : (Math.exp(-rate * start) * -Math.expm1(-rate * (end - start))) /
              (rate * (end - start));
        return sum + power * meanEnvelope * referencePower;
      }, 0)
  };
}
