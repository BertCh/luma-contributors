// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createBiquadState,
  designBiquadFilter,
  processBiquadBlock
} from '../signal-processing/filters';
import {
  computeInverseRealFourierTransform,
  computeRealFourierTransform,
  createRealFourierTransformPlan,
  getNextPowerOfTwo
} from '../signal-processing/fourier-transform';
import type {RoomPressureResponse3D} from './hybrid-fdtd-room';

const RESAMPLER_HALF_WIDTH = 16;
const GAUSSIAN_SPECTRAL_FLOOR = 1e-3;
const DECONVOLUTION_TAPER_START = 0.8;
// Well below the 63 Hz octave. Smoothly suppresses DC when inverting a derivative
// from a finite recording, including legacy pressure with an excited uniform mode.
const DC_REJECTION_HZ = 24;

/**
 * Filters pressure with one causal Linkwitz–Riley fourth-order branch at frequency and sampleRate
 * in Hz. Following Linkwitz (https://www.linkwitzlab.com/filters.htm), each branch squares a
 * Butterworth section (Q = 1/√2).
 * The branches sum in phase to a unity-magnitude allpass. @internal
 */
export function filterRoomCrossoverBand(
  signal: Float32Array | Float64Array,
  sampleRate: number,
  frequency: number,
  type: 'lowpass' | 'highpass'
): Float64Array {
  const coefficients = designBiquadFilter({
    type,
    frequency,
    sampleRate,
    qualityFactor: Math.SQRT1_2
  });
  const output = new Float64Array(signal.length);
  processBiquadBlock(coefficients, createBiquadState(), signal, output);
  processBiquadBlock(coefficients, createBiquadState(), output, output);
  return output;
}

function sinc(value: number): number {
  return value === 0 ? 1 : Math.sin(Math.PI * value) / (Math.PI * value);
}

function resampleRoomPressure(
  signal: Float64Array,
  timeStep: number,
  sampleRate: number
): Float64Array {
  const gridStepsPerSample = 1 / (sampleRate * timeStep);
  const output = new Float64Array(Math.floor((signal.length - 1) / gridStepsPerSample) + 1);
  const cutoff = Math.min(1, 1 / gridStepsPerSample);
  const radius = RESAMPLER_HALF_WIDTH / cutoff;

  // Shannon interpolation with the Lanczos window sinc(x/a), a = 16 zero crossings.
  // The window leaves finite passband ripple and alias rejection. With the default 8 points
  // per wavelength the useful band occupies ~14% of grid Nyquist. Evaluating the complex
  // response of this kernel on sinusoids across that upsampling passband gives an error
  // of about 2.4e-4 away from the recording edges. Decimation widens the window to lowpass
  // at the lower Nyquist, with its own transition band near the new Nyquist limit.
  for (let sampleIndex = 0; sampleIndex < output.length; sampleIndex++) {
    const gridPosition = sampleIndex * gridStepsPerSample;
    const first = Math.ceil(gridPosition - radius);
    const last = Math.floor(gridPosition + radius);
    let pressure = 0;
    let weightSum = 0;
    for (let gridIndex = first; gridIndex <= last; gridIndex++) {
      const distance = cutoff * (gridPosition - gridIndex);
      const weight = sinc(distance) * sinc(distance / RESAMPLER_HALF_WIDTH);
      pressure += weight * (signal[gridIndex] ?? 0);
      weightSum += weight;
    }
    output[sampleIndex] = pressure / weightSum;
  }
  return output;
}

/**
 * Resamples pressure in Pa to sampleRate (samples/s), then removes the source wavelet in a zero-padded
 * FFT. The output is aligned with source emission and has usableLength audio samples. @internal
 */
export function deconvolveRoomPressure(
  signal: Float64Array,
  timeStep: number,
  sampleRate: number,
  sourcePulse: RoomPressureResponse3D['sourcePulse'],
  maximumValidFrequency: number,
  usableLength: number
): Float64Array {
  const {standardDeviation, delay, kind} = sourcePulse;
  const resampled = resampleRoomPressure(signal, timeStep, sampleRate);
  // Smooth the finite recording edge before inversion so high-frequency leakage there does
  // not receive the inverse-pulse boost. Padding separates the delay advance from the FFT wrap.
  const fadeSamples = Math.max(1, delay * sampleRate);
  for (
    let sampleIndex = Math.max(0, Math.ceil(resampled.length - 1 - fadeSamples));
    sampleIndex < resampled.length;
    sampleIndex++
  ) {
    const remaining = (resampled.length - 1 - sampleIndex) / fadeSamples;
    resampled[sampleIndex] *= 0.5 - 0.5 * Math.cos(Math.PI * remaining);
  }
  const cutoff = Math.min(maximumValidFrequency, 0.5 / timeStep, sampleRate / 2);
  const size = getNextPowerOfTwo(Math.max(2 * resampled.length, usableLength + 2 * fadeSamples, 2));
  const plan = createRealFourierTransformPlan(size);
  const real = new Float64Array(plan.binCount);
  const imaginary = new Float64Array(plan.binCount);
  computeRealFourierTransform(plan, resampled, real, imaginary);
  const taperStart = DECONVOLUTION_TAPER_START * cutoff;
  for (let binIndex = 0; binIndex < plan.binCount; binIndex++) {
    const frequency = (binIndex * sampleRate) / size;
    if (binIndex === 0 || frequency >= cutoff) {
      real[binIndex] = 0;
      imaginary[binIndex] = 0;
      continue;
    }
    const angle = 2 * Math.PI * frequency * delay;
    const gaussian = Math.exp(-2 * (Math.PI * frequency * standardDeviation) ** 2);
    const taper =
      frequency <= taperStart
        ? 1
        : 0.5 + 0.5 * Math.cos((Math.PI * (frequency - taperStart)) / (cutoff - taperStart));
    const highPass = 1 / (1 + (DC_REJECTION_HZ / frequency) ** 4);
    // The half-step difference has response 2i sin(πfΔt)/Δt. Remove its
    // magnitude and quarter-cycle phase along with the delayed Gaussian.
    const differentiated = kind === 'gaussian-derivative';
    const derivative = differentiated
      ? (2 * standardDeviation * Math.sin(Math.PI * frequency * timeStep)) / timeStep
      : 1;
    // Tikhonov inverse of the base Gaussian, with a floor at its design cutoff.
    const magnitude =
      (taper * highPass * gaussian) / ((gaussian ** 2 + GAUSSIAN_SPECTRAL_FLOOR ** 2) * derivative);
    const phase = differentiated ? angle - Math.PI / 2 : angle;
    const inverseReal = magnitude * Math.cos(phase);
    const inverseImaginary = magnitude * Math.sin(phase);
    const inputReal = real[binIndex];
    const inputImaginary = imaginary[binIndex];
    real[binIndex] = inputReal * inverseReal - inputImaginary * inverseImaginary;
    imaginary[binIndex] = inputReal * inverseImaginary + inputImaginary * inverseReal;
  }
  const output = new Float64Array(size);
  computeInverseRealFourierTransform(plan, real, imaginary, output);
  return output.subarray(0, usableLength);
}

/**
 * Measures squared pressure in the octave about frequency (Hz) from the first sampleCount samples,
 * sampled at sampleRate (samples/s). Uses a one-sided Parseval sum. @internal
 */
export function getCrossoverOctaveEnergy(
  signal: Float32Array | Float64Array,
  sampleCount: number,
  frequency: number,
  sampleRate: number
): number {
  if (sampleCount === 0) {
    return 0;
  }
  // Resolve the octave with up to 32 bins per crossover frequency. Limit extra padding
  // for short records whose spectral resolution is already set by the observation window.
  const desiredSize = Math.min(4 * sampleCount, (32 * sampleRate) / frequency);
  const size = getNextPowerOfTwo(Math.max(2, sampleCount, desiredSize));
  const plan = createRealFourierTransformPlan(size);
  const real = new Float64Array(plan.binCount);
  const imaginary = new Float64Array(plan.binCount);
  computeRealFourierTransform(plan, signal.subarray(0, sampleCount), real, imaginary);
  const lowestBin = Math.ceil((frequency * Math.SQRT1_2 * size) / sampleRate);
  const highestBin = Math.min(size / 2, Math.floor((frequency * Math.SQRT2 * size) / sampleRate));
  let energy = 0;
  for (let binIndex = lowestBin; binIndex <= highestBin; binIndex++) {
    const weight = binIndex === size / 2 ? 1 : 2;
    energy += weight * (real[binIndex] ** 2 + imaginary[binIndex] ** 2);
  }
  return energy / size;
}
