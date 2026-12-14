// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  computeInverseRealFourierTransform,
  computeRealFourierTransform,
  createRealFourierTransformPlan,
  getNextPowerOfTwo
} from './fourier-transform';

/** Octave band center frequencies in hertz, ordered from low to high. */
export const OCTAVE_BAND_CENTER_FREQUENCIES = [125, 250, 500, 1000, 2000, 4000] as const;

const BAND_COUNT = OCTAVE_BAND_CENTER_FREQUENCIES.length;
const CROSSOVER_FREQUENCIES = OCTAVE_BAND_CENTER_FREQUENCIES.slice(0, -1).map((frequency, band) =>
  Math.sqrt(frequency * OCTAVE_BAND_CENTER_FREQUENCIES[band + 1])
);

function runButterworthPass(
  signal: Float64Array,
  direction: 1 | -1,
  numerator: number,
  firstFeedback: number,
  secondFeedback: number
): void {
  let firstState = 0;
  let secondState = 0;
  let sample = direction === 1 ? 0 : signal.length - 1;
  const stop = direction === 1 ? signal.length : -1;
  for (; sample !== stop; sample += direction) {
    const weightedInput = numerator * signal[sample];
    const output = weightedInput + firstState;
    firstState = 2 * weightedInput - firstFeedback * output + secondState;
    secondState = weightedInput - secondFeedback * output;
    signal[sample] = output;
  }
}

function computeCrossoverLowPass(
  input: Float64Array,
  work: Float64Array,
  sampleRate: number,
  frequency: number
): void {
  // Bilinear transform of the two-pole Butterworth prototype using the prewarped cutoff.
  const angle = (Math.PI * frequency) / sampleRate;
  const sine = Math.sin(angle);
  const cosine = Math.cos(angle);
  const damping = Math.SQRT2 * sine * cosine;
  const normalization = 1 + damping;
  const numerator = (sine * sine) / normalization;
  const firstFeedback = (-2 * Math.cos(2 * angle)) / normalization;
  const secondFeedback = (1 - damping) / normalization;
  work.set(input);
  runButterworthPass(work, 1, numerator, firstFeedback, secondFeedback);
  runButterworthPass(work, -1, numerator, firstFeedback, secondFeedback);
}

function splitSignal(
  signal: Float32Array | Float64Array,
  sampleRate: number,
  bandIndex?: number
): Float64Array[] {
  if (!(sampleRate > 0 && Number.isFinite(sampleRate))) {
    throw new RangeError('sampleRate must be finite and positive in samples per second');
  }
  // Leave a small guard band below Nyquist to bound settling time near the unit circle.
  const activeCrossovers = CROSSOVER_FREQUENCIES.filter(
    frequency => frequency < sampleRate / 2
  ).map(frequency => Math.min(frequency, 0.49 * sampleRate));
  // Zero-extend once for the entire cascade, scaling the padding with the slowest pole.
  const slowestFrequency = Math.min(
    activeCrossovers[0] ?? Infinity,
    sampleRate / 2 - (activeCrossovers.at(-1) ?? 0)
  );
  const padding = Math.max(4096, Math.ceil((8 * sampleRate) / slowestFrequency));
  const remaining = new Float64Array(signal.length + 2 * padding);
  remaining.set(signal, padding);
  const lowPass = new Float64Array(remaining.length);
  const bands: Float64Array[] = [];
  for (let band = 0; band < BAND_COUNT; band++) {
    const frequency = activeCrossovers[band];
    if (frequency !== undefined) {
      computeCrossoverLowPass(remaining, lowPass, sampleRate, frequency);
      if (bandIndex === undefined || bandIndex === band) {
        bands.push(lowPass.slice(padding, padding + signal.length));
      }
      // The squared Butterworth responses sum to one. The residual is algebraically
      // the forward-backward high pass and gives exact reconstruction up to roundoff.
      for (let sample = 0; sample < remaining.length; sample++) {
        remaining[sample] -= lowPass[sample];
      }
    } else if (bandIndex === undefined || bandIndex === band) {
      bands.push(
        band === activeCrossovers.length
          ? remaining.slice(padding, padding + signal.length)
          : new Float64Array(signal.length)
      );
    }
    if (bandIndex === band) {
      break;
    }
  }
  return bands;
}

/** Selects an amplitude-complementary split or a sharper zero-phase analysis. */
export interface OctaveBandFilterOptions {
  /** Defaults to synthesis. Analysis uses a sixth-order Butterworth prototype. */
  mode?: 'synthesis' | 'analysis';
}

function analyzeBands(
  signal: Float32Array | Float64Array,
  sampleRate: number,
  bandIndices: readonly number[]
): Float64Array[] {
  if (!(sampleRate > 0 && Number.isFinite(sampleRate))) {
    throw new RangeError('sampleRate must be finite and positive in samples per second');
  }
  // Zero padding accommodates the impulse response's tails on both sides. Its slowest
  // poles are in the 125 Hz band. Lower-frequency content in other bands is rejected.
  const padding = Math.ceil((32 * sampleRate) / OCTAVE_BAND_CENTER_FREQUENCIES[0]);
  const plan = createRealFourierTransformPlan(
    getNextPowerOfTwo(Math.max(2, signal.length + 2 * padding))
  );
  const work = new Float64Array(plan.size);
  work.set(signal, padding);
  const real = new Float64Array(plan.binCount);
  const imaginary = new Float64Array(plan.binCount);
  computeRealFourierTransform(plan, work, real, imaginary);
  const filteredReal = new Float64Array(plan.binCount);
  const filteredImaginary = new Float64Array(plan.binCount);
  const warpedFrequencies = Float64Array.from(real, (_, bin) =>
    Math.tan((Math.PI * bin) / plan.size)
  );
  return bandIndices.map(bandIndex => {
    const center = OCTAVE_BAND_CENTER_FREQUENCIES[bandIndex];
    const nyquist = sampleRate / 2;
    if (center >= nyquist) return new Float64Array(signal.length);
    const lower = Math.tan((Math.PI * center * Math.SQRT1_2) / sampleRate);
    const upper = center * Math.SQRT2;
    const hasUpperEdge = upper < nyquist;
    const warpedUpper = hasUpperEdge ? Math.tan((Math.PI * upper) / sampleRate) : 0;
    for (let bin = 0; bin < plan.binCount; bin++) {
      const warped = warpedFrequencies[bin];
      // Bilinear prewarping keeps the two -3 dB edges fixed. The low-pass prototype
      // frequency is (Ω² − Ω₀²)/(BΩ), with Ω₀² = lower × upper.
      const prototypeFrequency = hasUpperEdge
        ? (warped ** 2 - lower * warpedUpper) / ((warpedUpper - lower) * warped)
        : lower / warped;
      const gain = 1 / Math.sqrt(1 + prototypeFrequency ** 12);
      filteredReal[bin] = gain * real[bin];
      filteredImaginary[bin] = gain * imaginary[bin];
    }
    computeInverseRealFourierTransform(plan, filteredReal, filteredImaginary, work);
    return work.slice(padding, padding + signal.length);
  });
}

/**
 * Extracts one zero-phase octave band of a pressure signal sampled at sampleRate samples per second.
 * Band indices are zero-based in ascending frequency order. Crossovers at or above Nyquist are
 * skipped, leaving all residual energy in the last available band. Cutoffs just below Nyquist are
 * limited to 49% of the sample rate in synthesis mode. Analysis mode uses the Butterworth
 * magnitude as a zero-phase band-pass, with a high-pass for an octave whose upper edge crosses
 * Nyquist and silence when its centre is at or above Nyquist. Signal edges are zero-padded.
 */
export function filterOctaveBand(
  signal: Float32Array | Float64Array,
  sampleRate: number,
  bandIndex: number,
  {mode = 'synthesis'}: OctaveBandFilterOptions = {}
): Float64Array {
  if (!(Number.isInteger(bandIndex) && bandIndex >= 0 && bandIndex < BAND_COUNT)) {
    throw new RangeError(`bandIndex must be an integer from 0 through ${BAND_COUNT - 1}`);
  }
  return mode === 'analysis'
    ? analyzeBands(signal, sampleRate, [bandIndex])[0]
    : splitSignal(signal, sampleRate, bandIndex)[0];
}

/**
 * Splits a pressure signal sampled at sampleRate samples per second into six zero-phase bands.
 * The bands sum to the original pressure signal, and each split uses zero-padded edges.
 * Crossovers at or above Nyquist are skipped and the remaining upper bands are zero.
 * With analysis mode, the bands use the sharper filter and have independent responses.
 */
export function splitOctaveBands(
  signal: Float32Array | Float64Array,
  sampleRate: number,
  {mode = 'synthesis'}: OctaveBandFilterOptions = {}
): Float64Array[] {
  return mode === 'analysis'
    ? analyzeBands(
        signal,
        sampleRate,
        OCTAVE_BAND_CENTER_FREQUENCIES.map((_, bandIndex) => bandIndex)
      )
    : splitSignal(signal, sampleRate);
}
