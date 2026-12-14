// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Audio EQ Cookbook biquad responses, with a constant 0 dB peak for bandpass. */
export type BiquadFilterType =
  | 'lowpass'
  | 'highpass'
  | 'bandpass'
  | 'notch'
  | 'allpass'
  | 'peaking'
  | 'lowshelf'
  | 'highshelf';

/** Dimensionless coefficients with a0 = 1 and a1/a2 subtracted in the difference equation. */
export interface BiquadCoefficients {
  b0: number;
  b1: number;
  b2: number;
  a1: number;
  a2: number;
}

/** Audio EQ Cookbook filter settings with frequencies in Hz and boost/cut in decibels. */
export interface BiquadFilterOptions {
  type: BiquadFilterType;
  /** Cutoff, center or shelf midpoint in Hz, strictly between DC and Nyquist. */
  frequency: number;
  /** Sample rate in Hz. */
  sampleRate: number;
  /** Dimensionless Q, defaulting to 1/√2. Shelves use a slope of 1. */
  qualityFactor?: number;
  /** Boost or cut in decibels for peaking and shelves, defaulting to 0 dB. */
  gainDecibels?: number;
}

/** Designs an RBJ Audio EQ Cookbook biquad normalized to a0 = 1. */
export function designBiquadFilter(options: BiquadFilterOptions): BiquadCoefficients {
  const {type, frequency, sampleRate, qualityFactor = Math.SQRT1_2, gainDecibels = 0} = options;
  if (!Number.isFinite(sampleRate) || !(frequency > 0 && frequency < sampleRate / 2)) {
    throw new RangeError(
      'Biquad frequency must be between DC and Nyquist at a finite sample rate.'
    );
  }
  if (!Number.isFinite(qualityFactor) || qualityFactor <= 0 || !Number.isFinite(gainDecibels)) {
    throw new RangeError('Biquad Q must be positive and finite and gain must be finite.');
  }
  const angle = 2 * Math.PI * (frequency / sampleRate);
  const cosine = Math.cos(angle);
  const sine = Math.sin(angle);
  const alpha = sine / (2 * qualityFactor);
  let a0 = 1 + alpha;
  let a1 = -2 * cosine;
  let a2 = 1 - alpha;
  let b0: number;
  let b1: number;
  let b2: number;
  switch (type) {
    case 'lowpass':
      b0 = Math.sin(angle / 2) ** 2;
      b1 = 2 * b0;
      b2 = b0;
      break;
    case 'highpass':
      b0 = Math.cos(angle / 2) ** 2;
      b1 = -2 * b0;
      b2 = b0;
      break;
    case 'bandpass':
      b0 = alpha;
      b1 = 0;
      b2 = -alpha;
      break;
    case 'notch':
      b0 = 1;
      b1 = a1;
      b2 = 1;
      break;
    case 'allpass':
      b0 = a2;
      b1 = a1;
      b2 = a0;
      break;
    case 'peaking': {
      const gain = 10 ** (gainDecibels / 40);
      b0 = 1 + alpha * gain;
      b1 = a1;
      b2 = 1 - alpha * gain;
      a0 = 1 + alpha / gain;
      a2 = 1 - alpha / gain;
      break;
    }
    case 'lowshelf':
    case 'highshelf': {
      const gain = 10 ** (gainDecibels / 40);
      const sum = gain + 1;
      const difference = (gain - 1) * cosine;
      const slopeTerm = Math.sqrt(2 * gain) * sine;
      if (type === 'lowshelf') {
        b0 = gain * (sum - difference + slopeTerm);
        b1 = 2 * gain * (gain - 1 - sum * cosine);
        b2 = gain * (sum - difference - slopeTerm);
        a0 = sum + difference + slopeTerm;
        a1 = -2 * (gain - 1 + sum * cosine);
        a2 = sum + difference - slopeTerm;
      } else {
        b0 = gain * (sum + difference + slopeTerm);
        b1 = -2 * gain * (gain - 1 + sum * cosine);
        b2 = gain * (sum + difference - slopeTerm);
        a0 = sum - difference + slopeTerm;
        a1 = 2 * (gain - 1 - sum * cosine);
        a2 = sum - difference - slopeTerm;
      }
      break;
    }
  }
  return {b0: b0 / a0, b1: b1 / a0, b2: b2 / a0, a1: a1 / a0, a2: a2 / a0};
}

/** Input and output amplitudes one and two samples ago, for a Direct Form I biquad. */
export interface BiquadState {
  input1: number;
  input2: number;
  output1: number;
  output2: number;
}

/** Creates zero-initialized one- and two-sample histories. */
export function createBiquadState(): BiquadState {
  return {input1: 0, input2: 0, output1: 0, output2: 0};
}

/** Clears all delayed input and output samples. */
export function resetBiquadState(state: BiquadState): void {
  state.input1 = 0;
  state.input2 = 0;
  state.output1 = 0;
  state.output2 = 0;
}

/** Advances a Direct Form I biquad by one sample and returns the filtered amplitude. */
export function processBiquadSample(
  coefficients: BiquadCoefficients,
  state: BiquadState,
  input: number
): number {
  const output =
    coefficients.b0 * input +
    coefficients.b1 * state.input1 +
    coefficients.b2 * state.input2 -
    coefficients.a1 * state.output1 -
    coefficients.a2 * state.output2;
  state.input2 = state.input1;
  state.input1 = input;
  state.output2 = state.output1;
  state.output1 = output;
  return output;
}

/** Filters a block of samples with persistent state. The input and output may be the same array. */
export function processBiquadBlock(
  coefficients: BiquadCoefficients,
  state: BiquadState,
  input: Float32Array | Float64Array,
  output: Float32Array | Float64Array
): void {
  if (output.length < input.length) {
    throw new RangeError('Biquad output must fit all input samples.');
  }
  for (let sampleIndex = 0; sampleIndex < input.length; sampleIndex++) {
    output[sampleIndex] = processBiquadSample(coefficients, state, input[sampleIndex]);
  }
}

/** Returns the linear amplitude gain |H(e^jω)| at the specified frequency and sample rate in Hz. */
export function computeBiquadMagnitudeResponse(
  coefficients: BiquadCoefficients,
  frequency: number,
  sampleRate: number
): number {
  const {b0, b1, b2, a1, a2} = coefficients;
  const angle = 2 * Math.PI * (frequency / sampleRate);
  const cosine = Math.cos(angle);
  const sine = Math.sin(angle);
  // Rotate numerator and denominator by e^jω to use only one sine and cosine.
  return (
    Math.hypot(b1 + (b0 + b2) * cosine, (b0 - b2) * sine) /
    Math.hypot(a1 + (1 + a2) * cosine, (1 - a2) * sine)
  );
}

/** Dimensionless gains for y[n] = feedforward·x[n] + feedback·y[n−1]. */
export interface OnePoleCoefficients {
  feedforward: number;
  feedback: number;
}

/** Designs a unity-DC matched-pole lowpass using cutoff and sample rate in Hz. */
export function designOnePoleLowpass(
  cutoffFrequency: number,
  sampleRate: number
): OnePoleCoefficients {
  if (
    !Number.isFinite(cutoffFrequency) ||
    cutoffFrequency <= 0 ||
    !Number.isFinite(sampleRate) ||
    sampleRate <= 0
  ) {
    throw new RangeError('One-pole cutoff and sample rate must be positive and finite.');
  }
  const feedback = Math.exp(-2 * Math.PI * (cutoffFrequency / sampleRate));
  return {feedforward: 1 - feedback, feedback};
}

/** Filter history containing the output amplitude one sample ago. */
export interface OnePoleState {
  output1: number;
}

/** Creates a one-pole filter history at zero amplitude. */
export function createOnePoleState(): OnePoleState {
  return {output1: 0};
}

/** Advances the one-pole filter by one sample and returns its output amplitude. */
export function processOnePoleSample(
  coefficients: OnePoleCoefficients,
  state: OnePoleState,
  input: number
): number {
  const output = coefficients.feedforward * input + coefficients.feedback * state.output1;
  state.output1 = output;
  return output;
}

/** Filters a block of samples with persistent state. The input and output may be the same array. */
export function processOnePoleBlock(
  coefficients: OnePoleCoefficients,
  state: OnePoleState,
  input: Float32Array | Float64Array,
  output: Float32Array | Float64Array
): void {
  if (output.length < input.length) {
    throw new RangeError('One-pole output must fit all input samples.');
  }
  for (let sampleIndex = 0; sampleIndex < input.length; sampleIndex++) {
    output[sampleIndex] = processOnePoleSample(coefficients, state, input[sampleIndex]);
  }
}
