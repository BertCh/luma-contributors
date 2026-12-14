// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  computeBiquadMagnitudeResponse,
  createBiquadState,
  createOnePoleState,
  designBiquadFilter,
  designOnePoleLowpass,
  processBiquadBlock,
  processBiquadSample,
  processOnePoleBlock,
  processOnePoleSample,
  resetBiquadState
} from '@luma-contributors/acoustics/signal-processing';
import {expect, test, describe} from 'vitest';

const SAMPLE_RATE = 48000;

describe('biquad filters', () => {
  test('gives a Butterworth lowpass unity DC gain and −3.01 dB at its cutoff', () => {
    const cutoff = 2100;
    const filter = designBiquadFilter({
      type: 'lowpass',
      frequency: cutoff,
      sampleRate: SAMPLE_RATE
    });
    expect(computeBiquadMagnitudeResponse(filter, 0, SAMPLE_RATE)).toBeCloseTo(1, 12);
    const cutoffGain = computeBiquadMagnitudeResponse(filter, cutoff, SAMPLE_RATE);
    expect(20 * Math.log10(cutoffGain)).toBeCloseTo(-3.01029995664, 9);
  });

  test.each([9, -12])('gives a peaking filter %i dB at the center frequency', gainDecibels => {
    const frequency = 1300;
    const filter = designBiquadFilter({
      type: 'peaking',
      frequency,
      sampleRate: SAMPLE_RATE,
      gainDecibels,
      qualityFactor: 1.8
    });
    const amplitude = computeBiquadMagnitudeResponse(filter, frequency, SAMPLE_RATE);
    expect(20 * Math.log10(amplitude)).toBeCloseTo(gainDecibels, 10);
    expect(computeBiquadMagnitudeResponse(filter, 0, SAMPLE_RATE)).toBeCloseTo(1, 12);
  });

  test('matches the response with the measured amplitude of an in-place sine filter', () => {
    const frequency = 4600;
    const filter = designBiquadFilter({
      type: 'lowpass',
      frequency: 3100,
      sampleRate: SAMPLE_RATE,
      qualityFactor: 1.1
    });
    const state = createBiquadState();
    const samples = Float64Array.from({length: SAMPLE_RATE}, (_, sampleIndex) =>
      Math.sin((2 * Math.PI * frequency * sampleIndex) / SAMPLE_RATE)
    );
    const warmupLength = 24000;
    const firstHalf = samples.subarray(0, warmupLength);
    const secondHalf = samples.subarray(warmupLength);
    processBiquadBlock(filter, state, firstHalf, firstHalf);
    processBiquadBlock(filter, state, secondHalf, secondHalf);
    const measured = Math.sqrt(
      (2 * secondHalf.reduce((sum, sample) => sum + sample ** 2, 0)) / secondHalf.length
    );
    expect(
      Math.abs(measured - computeBiquadMagnitudeResponse(filter, frequency, SAMPLE_RATE))
    ).toBeLessThan(1e-3);
    resetBiquadState(state);
    expect(processBiquadSample(filter, state, 1)).toBe(filter.b0);
  });

  test.each([
    ['highpass', 0, Math.SQRT1_2, 1],
    ['bandpass', 0, 1, 0],
    ['notch', 1, 0, 1],
    ['allpass', 1, 1, 1],
    ['lowshelf', 4, 2, 1],
    ['highshelf', 1, 2, 4]
  ] as const)('matches the %s endpoint and center gains', (type, dcGain, centerGain, nyquistGain) => {
    const frequency = 4000;
    const filter = designBiquadFilter({
      type,
      frequency,
      sampleRate: SAMPLE_RATE,
      gainDecibels: 20 * Math.log10(4)
    });
    expect(computeBiquadMagnitudeResponse(filter, 0, SAMPLE_RATE)).toBeCloseTo(dcGain, 12);
    expect(computeBiquadMagnitudeResponse(filter, frequency, SAMPLE_RATE)).toBeCloseTo(
      centerGain,
      12
    );
    expect(computeBiquadMagnitudeResponse(filter, SAMPLE_RATE / 2, SAMPLE_RATE)).toBeCloseTo(
      nyquistGain,
      12
    );
  });
});

describe('one-pole lowpass', () => {
  test('converges to unity DC and attenuates a cutoff-frequency sine by roughly 3 dB', () => {
    const cutoff = 60;
    const coefficients = designOnePoleLowpass(cutoff, SAMPLE_RATE);
    const step = new Float64Array(SAMPLE_RATE).fill(1);
    processOnePoleBlock(coefficients, createOnePoleState(), step, step);
    expect(step[step.length - 1]).toBeCloseTo(1, 12);
    const samples = Float64Array.from({length: SAMPLE_RATE}, (_, sampleIndex) =>
      Math.sin((2 * Math.PI * cutoff * sampleIndex) / SAMPLE_RATE)
    );
    const state = createOnePoleState();
    processOnePoleBlock(coefficients, state, samples, samples);
    const steadyState = samples.subarray(samples.length / 2);
    const amplitude = Math.sqrt(
      (2 * steadyState.reduce((sum, value) => sum + value ** 2, 0)) / steadyState.length
    );
    expect(Math.abs(amplitude / Math.SQRT1_2 - 1)).toBeLessThan(0.02);
    expect(processOnePoleSample(coefficients, createOnePoleState(), 1)).toBeCloseTo(
      1 - Math.exp((-2 * Math.PI * cutoff) / SAMPLE_RATE),
      15
    );
  });
});
