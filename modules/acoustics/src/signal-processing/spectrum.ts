// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  computeRealFourierTransform,
  createRealFourierTransformPlan,
  getNextPowerOfTwo,
  isPowerOfTwo
} from './fourier-transform';

/** Window names for dimensionless time-domain weights. */
export type WindowName = 'hann' | 'rectangular' | 'blackman-harris';

/** Creates dimensionless window weights, periodic by default. A one-sample symmetric window is 1. */
export function createWindow(name: WindowName, size: number, symmetric = false): Float64Array {
  if (!Number.isSafeInteger(size) || size < 0) {
    throw new RangeError('Window size must be a nonnegative integer sample count.');
  }
  const window = new Float64Array(size);
  if (name === 'rectangular' || (symmetric && size === 1)) {
    return window.fill(1);
  }
  const angleStep = (2 * Math.PI) / (symmetric ? size - 1 : size);
  for (let sampleIndex = 0; sampleIndex < size; sampleIndex++) {
    const angle = sampleIndex * angleStep;
    window[sampleIndex] =
      name === 'hann'
        ? 0.5 - 0.5 * Math.cos(angle)
        : 0.35875 -
          0.48829 * Math.cos(angle) +
          0.14128 * Math.cos(2 * angle) -
          0.01168 * Math.cos(3 * angle);
  }
  return window;
}

/** Options for a one-sided magnitude spectrum with an optional sample rate in Hz. */
export interface MagnitudeSpectrumOptions {
  /** FFT size in samples, defaulting to the next power of two at least as large as the signal. */
  fftSize?: number;
  /** Periodic window over the input samples, defaulting to Hann. */
  window?: WindowName;
  /** Sample rate in Hz. Omit it for frequencies in cycles per sample. */
  sampleRate?: number;
}

/** Unscaled linear DFT magnitude bins in ascending frequency, starting at DC. */
export interface MagnitudeSpectrum {
  magnitudes: Float64Array;
  /** FFT size in samples, with floor(fftSize / 2) + 1 returned bins. */
  fftSize: number;
  /** Bin spacing in Hz, or cycles per sample if no sample rate was specified. */
  binFrequencyStep: number;
}

/** Windows the signal over its own length in samples, then zero-pads it for a one-sided DFT. */
export function computeMagnitudeSpectrum(
  signal: ArrayLike<number>,
  options: MagnitudeSpectrumOptions = {}
): MagnitudeSpectrum {
  const {fftSize = getNextPowerOfTwo(signal.length), window = 'hann', sampleRate = 1} = options;
  if (fftSize < signal.length || !isPowerOfTwo(fftSize)) {
    throw new RangeError('Spectrum FFT size must be a power of two covering the signal.');
  }
  if (!Number.isFinite(sampleRate) || sampleRate <= 0) {
    throw new RangeError('Spectrum sample rate must be positive and finite.');
  }
  const binFrequencyStep = sampleRate / fftSize;
  let windowedSignal = signal;
  if (window !== 'rectangular') {
    const windowWeights = createWindow(window, signal.length);
    for (let sampleIndex = 0; sampleIndex < signal.length; sampleIndex++) {
      windowWeights[sampleIndex] *= signal[sampleIndex];
    }
    windowedSignal = windowWeights;
  }
  if (fftSize === 1) {
    return {
      magnitudes: Float64Array.of(Math.abs(windowedSignal[0] ?? 0)),
      fftSize,
      binFrequencyStep
    };
  }
  const plan = createRealFourierTransformPlan(fftSize);
  const magnitudes = new Float64Array(plan.binCount);
  const imaginary = new Float64Array(plan.binCount);
  computeRealFourierTransform(plan, windowedSignal, magnitudes, imaginary);
  for (let binIndex = 0; binIndex < plan.binCount; binIndex++) {
    magnitudes[binIndex] = Math.hypot(magnitudes[binIndex], imaginary[binIndex]);
  }
  return {magnitudes, fftSize, binFrequencyStep};
}

/** Periodic window and frame geometry for an STFT at a sample rate in Hz. */
export interface ShortTimeFourierTransformOptions {
  /** Positive power-of-two frame size in samples. */
  frameSize: number;
  /** Positive integer frame step in samples. */
  hopSize: number;
  /** Periodic window, defaulting to Hann. */
  window?: WindowName;
  /** Sample rate in Hz. */
  sampleRate: number;
}

/** Frame-major, one-sided linear DFT magnitudes and their start times. */
export interface Spectrogram {
  frameCount: number;
  binCount: number;
  /** Number of samples per frame, including zero padding. */
  frameSize: number;
  /** Number of samples between frame starts. */
  hopSize: number;
  /** Sample rate in Hz. */
  sampleRate: number;
  /** Unscaled magnitudes indexed by frameIndex * binCount + binIndex, from DC upward. */
  magnitudes: Float32Array;
  /** Start time of each frame in seconds. */
  frameTimes: Float64Array;
}

/**
 * Computes an STFT starting at sample zero, with max(1, 1 + ceil((length - frameSize) / hopSize))
 * frames. Samples beyond the signal are zero, and each frame uses the same full-frame window.
 */
export function computeShortTimeFourierTransform(
  signal: ArrayLike<number>,
  options: ShortTimeFourierTransformOptions
): Spectrogram {
  const {frameSize, hopSize, sampleRate, window = 'hann'} = options;
  if (!isPowerOfTwo(frameSize) || !Number.isSafeInteger(hopSize) || hopSize < 1) {
    throw new RangeError(
      'STFT requires a power-of-two frame size and a positive integer hop size.'
    );
  }
  if (!Number.isFinite(sampleRate) || sampleRate <= 0) {
    throw new RangeError('STFT sample rate must be positive and finite.');
  }
  const frameCount = Math.max(1, 1 + Math.ceil((signal.length - frameSize) / hopSize));
  const binCount = Math.floor(frameSize / 2) + 1;
  const magnitudes = computeFrameMagnitudes(signal, {frameSize, hopSize, frameCount, window});
  const frameTimes = new Float64Array(frameCount);
  for (let frameIndex = 0; frameIndex < frameCount; frameIndex++) {
    frameTimes[frameIndex] = (frameIndex * hopSize) / sampleRate;
  }
  return {frameCount, binCount, frameSize, hopSize, sampleRate, magnitudes, frameTimes};
}

type FrameGeometry = {
  frameSize: number;
  hopSize: number;
  frameCount: number;
  window: WindowName;
};

/** Reuses one window and transform plan for all validated frames. @internal */
export function computeFrameMagnitudes(
  signal: ArrayLike<number>,
  {frameSize, hopSize, frameCount, window}: FrameGeometry,
  gain = 1,
  floorDecibels?: number
): Float32Array {
  const binCount = Math.floor(frameSize / 2) + 1;
  const magnitudes = new Float32Array(frameCount * binCount);
  if (gain === 0 || signal.length === 0) {
    return floorDecibels === undefined ? magnitudes : magnitudes.fill(floorDecibels);
  }
  const plan = frameSize > 1 ? createRealFourierTransformPlan(frameSize) : undefined;
  const real = new Float64Array(binCount);
  const imaginary = new Float64Array(binCount);
  const frame = new Float64Array(frameSize);
  const windowWeights = createWindow(window, frameSize);
  for (let frameIndex = 0; frameIndex < frameCount; frameIndex++) {
    const start = frameIndex * hopSize;
    const outputStart = frameIndex * binCount;
    if (start >= signal.length) {
      if (floorDecibels !== undefined) magnitudes.fill(floorDecibels, outputStart);
      break;
    }
    if (plan) {
      for (let sampleIndex = 0; sampleIndex < frameSize; sampleIndex++) {
        const inputIndex = start + sampleIndex;
        frame[sampleIndex] =
          inputIndex < signal.length ? signal[inputIndex] * windowWeights[sampleIndex] : 0;
      }
      computeRealFourierTransform(plan, frame, real, imaginary);
    } else {
      // A one-sample STFT frame has only a real DC bin.
      real[0] = (signal[start] ?? 0) * windowWeights[0];
    }
    // Apply scaling to the float64 result before the single float32 rounding.
    if (floorDecibels === undefined) {
      for (let binIndex = 0; binIndex < binCount; binIndex++) {
        magnitudes[outputStart + binIndex] = gain * Math.hypot(real[binIndex], imaginary[binIndex]);
      }
    } else {
      for (let binIndex = 0; binIndex < binCount; binIndex++) {
        const magnitude = gain * Math.hypot(real[binIndex], imaginary[binIndex]);
        magnitudes[outputStart + binIndex] = convertMagnitudeToDecibels(magnitude, floorDecibels);
      }
    }
  }
  return magnitudes;
}

/** Converts linear amplitude to decibels relative to unity, clamped to the supplied floor. */
export function convertMagnitudeToDecibels(magnitude: number, floorDecibels = -120): number {
  return magnitude > 0 ? Math.max(floorDecibels, 20 * Math.log10(magnitude)) : floorDecibels;
}
