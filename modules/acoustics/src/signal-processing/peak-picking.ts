// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getNextPowerOfTwo} from './fourier-transform';
import {computeMagnitudeSpectrum, createWindow} from './spectrum';

/** A local spectral maximum in Hz, unscaled linear magnitude, and fractional FFT bins. */
export interface SpectralPeak {
  frequency: number;
  magnitude: number;
  binIndex: number;
}

/** Search bounds in Hz and amplitude decibels relative to the largest spectrum bin. */
export interface SpectralPeakOptions {
  /** Sample rate in Hz. */
  sampleRate: number;
  /** Transform size in samples, including padding. */
  fftSize: number;
  minimumFrequency?: number;
  maximumFrequency?: number;
  /** Minimum magnitude relative to the largest bin, default −60 dB. */
  relativeThresholdDecibels?: number;
  maximumPeakCount?: number;
}

/**
 * Fits a concave parabola through three unit-spaced values on their supplied scale.
 * Returns the vertex offset in bin units and value on the input scale.
 */
export function interpolateParabolicPeak(
  previous: number,
  center: number,
  next: number
): {offset: number; value: number} {
  const curvature = previous - center + (next - center);
  if (curvature >= 0) {
    return {offset: 0, value: center};
  }
  const offset = (previous - next) / (2 * curvature);
  return {offset, value: center + ((next - previous) * offset) / 4};
}

/** Finds interior local maxima by quadratic interpolation of log magnitudes, strongest first. */
export function findSpectralPeaks(
  magnitudes: ArrayLike<number>,
  options: SpectralPeakOptions
): SpectralPeak[] {
  const {
    sampleRate,
    fftSize,
    minimumFrequency = 0,
    maximumFrequency = sampleRate / 2,
    relativeThresholdDecibels = -60,
    maximumPeakCount
  } = options;
  if (
    !Number.isFinite(sampleRate) ||
    sampleRate <= 0 ||
    !Number.isSafeInteger(fftSize) ||
    fftSize < 1
  ) {
    throw new RangeError('Peak picking requires a positive sample rate and integer FFT size.');
  }
  const binFrequencyStep = sampleRate / fftSize;
  const binCount = Math.min(magnitudes.length, Math.floor(fftSize / 2) + 1);
  let maximum = 0;
  for (let binIndex = 0; binIndex < binCount; binIndex++) {
    maximum = Math.max(maximum, magnitudes[binIndex]);
  }
  const minimumMagnitude = maximum * 10 ** (relativeThresholdDecibels / 20);
  const peaks: SpectralPeak[] = [];
  const firstIndex = Math.max(1, Math.floor(minimumFrequency / binFrequencyStep));
  const lastIndex = Math.min(binCount - 2, Math.ceil(maximumFrequency / binFrequencyStep));
  for (let binIndex = firstIndex; binIndex <= lastIndex; binIndex++) {
    const center = magnitudes[binIndex];
    const previous = magnitudes[binIndex - 1];
    const next = magnitudes[binIndex + 1];
    if (center < minimumMagnitude || center <= previous || center < next || center <= 0) {
      continue;
    }
    const floor = Math.max(Number.MIN_VALUE, center * 1e-12);
    const {offset, value} = interpolateParabolicPeak(
      Math.log(Math.max(floor, previous)),
      Math.log(center),
      Math.log(Math.max(floor, next))
    );
    const fractionalIndex = binIndex + offset;
    const frequency = fractionalIndex * binFrequencyStep;
    if (frequency >= minimumFrequency && frequency <= maximumFrequency) {
      peaks.push({frequency, magnitude: Math.exp(value), binIndex: fractionalIndex});
    }
  }
  peaks.sort((first, second) => second.magnitude - first.magnitude);
  if (maximumPeakCount !== undefined) {
    peaks.length = Math.min(peaks.length, Math.max(0, Math.floor(maximumPeakCount)));
  }
  return peaks;
}

/** Pitch search bounds in Hz and an optional FFT length in samples. */
export interface FundamentalFrequencyOptions {
  /** Lowest allowed fundamental in Hz, default 27.5. */
  minimumFrequency?: number;
  /** Highest allowed fundamental in Hz, default 4200. */
  maximumFrequency?: number;
  /** FFT size in samples, covering the signal. The default uses at least 4× padding when possible. */
  fftSize?: number;
}

const MAXIMUM_HARMONIC = 10;

function findHarmonicMagnitude(
  peaks: SpectralPeak[],
  minimumFrequency: number,
  maximumFrequency: number
): number {
  let lowerIndex = 0;
  let upperIndex = peaks.length;
  while (lowerIndex < upperIndex) {
    const middleIndex = Math.floor((lowerIndex + upperIndex) / 2);
    if (peaks[middleIndex].frequency < minimumFrequency) {
      lowerIndex = middleIndex + 1;
    } else {
      upperIndex = middleIndex;
    }
  }
  let magnitude = 0;
  for (let peakIndex = lowerIndex; peakIndex < peaks.length; peakIndex++) {
    const peak = peaks[peakIndex];
    if (peak.frequency > maximumFrequency) {
      break;
    }
    magnitude = Math.max(magnitude, peak.magnitude);
  }
  return magnitude;
}

function computeFourierPower(signal: Float64Array, cyclesPerSample: number): number {
  const angle = 2 * Math.PI * cyclesPerSample;
  const stepReal = Math.cos(angle);
  const stepImaginary = Math.sin(angle);
  let phasorReal = 1;
  let phasorImaginary = 0;
  let real = 0;
  let imaginary = 0;
  for (let sampleIndex = 0; sampleIndex < signal.length; sampleIndex++) {
    const sample = signal[sampleIndex];
    real += sample * phasorReal;
    imaginary += sample * phasorImaginary;
    const nextReal = phasorReal * stepReal - phasorImaginary * stepImaginary;
    phasorImaginary = phasorImaginary * stepReal + phasorReal * stepImaginary;
    phasorReal = nextReal;
  }
  return real * real + imaginary * imaginary;
}

function refinePeakFrequency(
  signal: Float64Array,
  sampleRate: number,
  lowerFrequency: number,
  upperFrequency: number
): number {
  let lower = lowerFrequency;
  let upper = upperFrequency;
  const ratio = (Math.sqrt(5) - 1) / 2;
  let left = upper - ratio * (upper - lower);
  let right = lower + ratio * (upper - lower);
  let leftPower = computeFourierPower(signal, left / sampleRate);
  let rightPower = computeFourierPower(signal, right / sampleRate);
  for (let iteration = 0; iteration < 18; iteration++) {
    if (leftPower < rightPower) {
      lower = left;
      left = right;
      leftPower = rightPower;
      right = lower + ratio * (upper - lower);
      rightPower = computeFourierPower(signal, right / sampleRate);
    } else {
      upper = right;
      right = left;
      rightPower = leftPower;
      left = upper - ratio * (upper - lower);
      leftPower = computeFourierPower(signal, left / sampleRate);
    }
  }
  return (lower + upper) / 2;
}

function estimateNoiseAmplitude(magnitudes: Float64Array): number {
  // A median of subsampled bins is insensitive to the tone and its harmonics.
  const samples = new Float64Array(Math.ceil((magnitudes.length - 1) / 8));
  for (let index = 0; index < samples.length; index++) {
    samples[index] = magnitudes[1 + 8 * index];
  }
  samples.sort();
  return (samples[Math.floor(samples.length / 2)] ?? 0) / Math.sqrt(Math.LN2);
}

function windowPitchSignal(signal: ArrayLike<number>): Float64Array {
  const window = createWindow('hann', signal.length);
  const reference = signal[signal.length - 1];
  const quarterLength = Math.floor(signal.length / 4);
  let earlyEnergy = 0;
  let remainingEnergy = 0;
  for (let sampleIndex = 0; sampleIndex < signal.length; sampleIndex++) {
    const energy = (signal[sampleIndex] - reference) ** 2;
    if (sampleIndex < quarterLength) {
      earlyEnergy += energy;
    } else {
      remainingEnergy += energy;
    }
  }
  // A steeper onset taper keeps a rapid initial decay from broadening the partials
  // and biasing the first peak through leakage from nearby positive and negative frequencies.
  const rapidDecay = earlyEnergy > 200 * remainingEnergy;
  let weightedSum = 0;
  let weight = 0;
  for (let sampleIndex = 0; sampleIndex < signal.length; sampleIndex++) {
    if (rapidDecay) {
      window[sampleIndex] **= 4;
    }
    weightedSum += window[sampleIndex] * (signal[sampleIndex] - reference);
    weight += window[sampleIndex];
  }
  const meanOffset = weightedSum / weight;
  for (let sampleIndex = 0; sampleIndex < signal.length; sampleIndex++) {
    window[sampleIndex] *= signal[sampleIndex] - reference - meanOffset;
  }
  return window;
}

/**
 * Estimates the frequency in Hz of the first partial by scoring harmonic support for each peak.
 * Refines the selected peak on the windowed signal and returns NaN if no tone is detected.
 */
export function estimateFundamentalFrequency(
  signal: ArrayLike<number>,
  sampleRate: number,
  options: FundamentalFrequencyOptions = {}
): number {
  if (!Number.isFinite(sampleRate) || sampleRate <= 0) {
    throw new RangeError('Pitch estimation requires a positive, finite sample rate.');
  }
  const {minimumFrequency = 27.5, maximumFrequency = 4200} = options;
  const upperFrequency = Math.min(maximumFrequency, sampleRate / 2);
  if (signal.length < 3 || !(minimumFrequency > 0 && upperFrequency >= minimumFrequency)) {
    return NaN;
  }
  const fftSize =
    options.fftSize ??
    Math.max(
      getNextPowerOfTwo(signal.length),
      Math.min(2 ** 18, getNextPowerOfTwo(4 * signal.length))
    );
  const windowedSignal = windowPitchSignal(signal);
  const {magnitudes, binFrequencyStep} = computeMagnitudeSpectrum(windowedSignal, {
    fftSize,
    sampleRate,
    window: 'rectangular'
  });
  const spectralPeaks = findSpectralPeaks(magnitudes, {sampleRate, fftSize});
  if (spectralPeaks.length === 0) {
    return NaN;
  }
  const noiseAmplitude = estimateNoiseAmplitude(magnitudes);
  const resolution = sampleRate / signal.length;
  const noiseAllowance = 2.5 * noiseAmplitude;
  const peaks = spectralPeaks.filter(peak => peak.magnitude > noiseAllowance);
  peaks.sort((first, second) => first.frequency - second.frequency);

  let bestPeak: SpectralPeak | undefined;
  let bestScore = 0;
  for (const peak of peaks) {
    if (peak.frequency < minimumFrequency || peak.frequency > upperFrequency) {
      continue;
    }
    let score = peak.magnitude;
    const alignmentTolerance = 0.2 * resolution;
    for (let harmonic = 2; harmonic <= MAXIMUM_HARMONIC; harmonic++) {
      const expected = harmonic * peak.frequency;
      if (expected >= sampleRate / 2) {
        break;
      }
      // For a stiff string the partials stretch upward relative to the first partial.
      // The tolerance covers B around 10⁻⁴ without pulling the estimate off the first peak.
      const stretch = expected * 0.00006 * (harmonic ** 2 - 1);
      const magnitude = findHarmonicMagnitude(
        peaks,
        expected - alignmentTolerance,
        expected + alignmentTolerance + stretch
      );
      score += Math.max(0, magnitude - noiseAllowance) * Math.sqrt(2 / harmonic);
    }
    if (score > bestScore) {
      bestScore = score;
      bestPeak = peak;
    }
  }
  const searchBins = Math.max(10, (upperFrequency - minimumFrequency) / resolution);
  const detectionThreshold = noiseAmplitude * Math.sqrt(Math.log(100 * searchBins));
  if (!bestPeak || bestScore < detectionThreshold) {
    return NaN;
  }
  const refinementRadius = Math.min(binFrequencyStep, resolution / 2);
  return refinePeakFrequency(
    windowedSignal,
    sampleRate,
    Math.max(minimumFrequency, bestPeak.frequency - refinementRadius),
    Math.min(upperFrequency, bestPeak.frequency + refinementRadius)
  );
}

/** Search bounds for a partial near a known frequency. */
export interface PartialFrequencyOptions {
  /** Search radius in cents, default 100. Use zero to measure at the supplied frequency. */
  searchCents?: number;
}

/**
 * Estimates the strongest Hann-windowed spectral peak within the search radius, in Hz.
 * The approximate frequency must be positive and below Nyquist.
 * Magnitude is linear and scaled to 1 for an isolated unit-amplitude sinusoid away from DC
 * and Nyquist. A frame shorter than three samples returns NaN frequency and zero magnitude.
 */
export function estimatePartialFrequency(
  signal: ArrayLike<number>,
  sampleRate: number,
  approximateFrequency: number,
  options: PartialFrequencyOptions = {}
): {frequency: number; magnitude: number} {
  const {searchCents = 100} = options;
  if (!Number.isFinite(sampleRate) || sampleRate <= 0) {
    throw new RangeError('Partial estimation requires a positive, finite sample rate.');
  }
  const nyquistFrequency = sampleRate / 2;
  if (!(approximateFrequency > 0 && approximateFrequency < nyquistFrequency)) {
    throw new RangeError('Approximate partial frequency must be between DC and Nyquist.');
  }
  if (!Number.isFinite(searchCents) || searchCents < 0) {
    throw new RangeError('Partial search radius must be finite and nonnegative.');
  }
  if (signal.length < 3) {
    return {frequency: NaN, magnitude: 0};
  }
  const windowedSignal = createWindow('hann', signal.length, true);
  for (let sampleIndex = 0; sampleIndex < signal.length; sampleIndex++) {
    windowedSignal[sampleIndex] *= signal[sampleIndex];
  }
  const ratio = 2 ** (searchCents / 1200);
  const minimumFrequency = approximateFrequency / ratio;
  const maximumFrequency = Math.min(approximateFrequency * ratio, nyquistFrequency);
  let lowerFrequency = minimumFrequency;
  let upperFrequency = maximumFrequency;
  if (maximumFrequency - minimumFrequency > sampleRate / (2 * signal.length)) {
    const fftSize = getNextPowerOfTwo(4 * signal.length);
    const {magnitudes, binFrequencyStep} = computeMagnitudeSpectrum(windowedSignal, {
      fftSize,
      sampleRate,
      window: 'rectangular'
    });
    // Rank the interior peaks and the interval endpoints before refining in a local bracket.
    const [peak] = findSpectralPeaks(magnitudes, {
      fftSize,
      sampleRate,
      minimumFrequency,
      maximumFrequency,
      relativeThresholdDecibels: -Infinity,
      maximumPeakCount: 1
    });
    let centerFrequency = peak?.frequency ?? minimumFrequency;
    let centerPower = computeFourierPower(windowedSignal, centerFrequency / sampleRate);
    for (const endpoint of [minimumFrequency, maximumFrequency]) {
      const power = computeFourierPower(windowedSignal, endpoint / sampleRate);
      if (power > centerPower) {
        centerFrequency = endpoint;
        centerPower = power;
      }
    }
    lowerFrequency = Math.max(minimumFrequency, centerFrequency - binFrequencyStep);
    upperFrequency = Math.min(maximumFrequency, centerFrequency + binFrequencyStep);
  }
  const frequency =
    lowerFrequency === upperFrequency
      ? lowerFrequency
      : refinePeakFrequency(windowedSignal, sampleRate, lowerFrequency, upperFrequency);
  const power = computeFourierPower(windowedSignal, frequency / sampleRate);
  // The symmetric Hann weights sum to (length - 1) / 2. Double the one-sided amplitude.
  return {frequency, magnitude: (4 * Math.sqrt(power)) / (signal.length - 1)};
}

/** Converts the ratio of two positive frequencies in the same units to cents. */
export function convertFrequencyRatioToCents(measured: number, reference: number): number {
  return 1200 * Math.log2(measured / reference);
}
