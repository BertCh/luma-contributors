// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  applyPeakLimiter,
  computePeakAmplitude,
  normalizePeak
} from '@luma-contributors/acoustics/signal-processing';
import {expect, test, describe} from 'vitest';

describe('audio dynamics', () => {
  test('normalizes all channels to a shared linear peak and leaves silence alone', () => {
    const channels = [Float32Array.of(0.25, -2, 0), Float32Array.of(1, 0.125, -1.25)];
    expect(computePeakAmplitude(channels)).toBe(2);
    expect(normalizePeak(channels)).toBe(0.99 / 2);
    expect(computePeakAmplitude(channels)).toBeCloseTo(0.99, 7);
    expect(channels[1][0]).toBeCloseTo(0.99 / 2, 7);
    expect(normalizePeak([new Float32Array(8)])).toBe(1);
  });

  test('limits both channels at aligned peaks with smooth lookahead and recovery', () => {
    const sampleRate = 10000;
    const threshold = 0.95;
    const first = new Float32Array(16000).fill(0.25);
    const second = new Float32Array(16000).fill(-0.125);
    const firstPeak = 2000;
    const secondPeak = 5000;
    first[firstPeak] = 3;
    second[secondPeak] = -3;
    applyPeakLimiter([first, second], {
      sampleRate,
      threshold,
      lookaheadSeconds: 0.005,
      releaseSeconds: 0.08
    });

    expect(computePeakAmplitude([first, second])).toBeLessThanOrEqual(threshold + 1e-6);
    expect(first[firstPeak]).toBeCloseTo(threshold, 6);
    expect(second[secondPeak]).toBeCloseTo(-threshold, 6);
    expect(second[firstPeak]).toBeCloseTo((-0.125 * threshold) / 3, 7);
    expect(first[secondPeak]).toBeCloseTo((0.25 * threshold) / 3, 7);

    expect(first[firstPeak - 51]).toBeCloseTo(0.25, 7);
    expect(first[firstPeak - 25]).toBeLessThan(first[firstPeak - 49]);
    expect(first[firstPeak - 1]).toBeLessThan(first[firstPeak - 25]);
    expect(first[secondPeak + 400]).toBeLessThan(first[secondPeak + 800]);
    expect(Math.abs(first[100] - 0.25)).toBeLessThan(1e-3);
    expect(Math.abs(first[14000] - 0.25)).toBeLessThan(1e-3);
    expect(Math.abs(second[14000] + 0.125)).toBeLessThan(1e-3);
  });

  test('recovers exponentially from a leading peak with a zero-length lookahead', () => {
    const signal = new Float32Array(1001).fill(0.5);
    signal[0] = 3;
    const threshold = 0.9;
    const releaseSeconds = 0.1;
    const sampleRate = 1000;
    applyPeakLimiter([signal], {sampleRate, threshold, releaseSeconds, lookaheadSeconds: 0});
    expect(signal[0]).toBeCloseTo(threshold, 7);
    const expectedGain = 1 - (1 - threshold / 3) / Math.E;
    expect(signal[100]).toBeCloseTo(0.5 * expectedGain, 7);
  });

  test('keeps an impulse safe when gain sums span the Float32 amplitude range', () => {
    const signal = new Float32Array(1000).fill(0.5);
    signal[500] = 3e38;
    applyPeakLimiter([signal], {sampleRate: 10000, threshold: 0.98});
    expect(computePeakAmplitude([signal])).toBeLessThanOrEqual(0.980001);
  });
});
