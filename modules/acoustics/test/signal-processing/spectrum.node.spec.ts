// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  computeMagnitudeSpectrum,
  computeShortTimeFourierTransform,
  convertMagnitudeToDecibels,
  createWindow
} from '@luma-contributors/acoustics/signal-processing';
import {expect, test, describe} from 'vitest';

function findMaximumIndex(values: ArrayLike<number>): number {
  let maximumIndex = 0;
  for (let index = 1; index < values.length; index++) {
    if (values[index] > values[maximumIndex]) {
      maximumIndex = index;
    }
  }
  return maximumIndex;
}

describe('magnitude spectrum', () => {
  test('matches the periodic and symmetric Hann definitions', () => {
    const periodic = createWindow('hann', 4);
    const symmetric = createWindow('hann', 4, true);
    expect(periodic[0]).toBe(0);
    expect(periodic[1]).toBeCloseTo(0.5, 15);
    expect(periodic[2]).toBe(1);
    expect(periodic[3]).toBeCloseTo(0.5, 15);
    expect(symmetric[1]).toBeCloseTo(0.75, 15);
    expect(symmetric[2]).toBeCloseTo(0.75, 15);
    expect(symmetric[3]).toBe(0);
    expect(createWindow('hann', 1)[0]).toBe(0);
    expect(createWindow('hann', 1, true)[0]).toBe(1);
    const blackmanHarris = createWindow('blackman-harris', 8);
    expect(blackmanHarris[0]).toBeCloseTo(0.00006, 14);
    expect(blackmanHarris[4]).toBeCloseTo(1, 14);
    expect(convertMagnitudeToDecibels(0.1)).toBeCloseTo(-20, 12);
    expect(convertMagnitudeToDecibels(0)).toBe(-120);
    expect(convertMagnitudeToDecibels(1e-8, -90)).toBe(-90);
  });

  test('places a bin-centered sine at the correct frequency and unscaled magnitude', () => {
    const sampleRate = 48000;
    const size = 256;
    const peakBin = 17;
    const signal = Float64Array.from({length: size}, (_, index) =>
      Math.sin((2 * Math.PI * peakBin * index) / size)
    );
    const spectrum = computeMagnitudeSpectrum(signal, {sampleRate});
    expect(spectrum.binFrequencyStep).toBe(sampleRate / size);
    expect(spectrum.magnitudes.length).toBe(size / 2 + 1);
    expect(findMaximumIndex(spectrum.magnitudes)).toBe(peakBin);
    expect(spectrum.magnitudes[peakBin]).toBeCloseTo(size / 4, 12);
  });

  test('windows at the original signal length before padding', () => {
    const spectrum = computeMagnitudeSpectrum([1, 1, 1, 1, 1], {fftSize: 16});
    expect(spectrum.binFrequencyStep).toBe(1 / 16);
    expect(spectrum.magnitudes[0]).toBeCloseTo(2.5, 13);
  });
});

describe('short-time Fourier transform', () => {
  test('uses ascending frame starts and follows the instantaneous frequency of a linear chirp', () => {
    const sampleRate = 8000;
    const frameSize = 256;
    const hopSize = 128;
    const signalLength = 1088;
    const startingFrequency = 250;
    const sweepRate = 6000;
    const signal = Float64Array.from({length: signalLength}, (_, sampleIndex) => {
      const time = sampleIndex / sampleRate;
      return Math.sin(2 * Math.PI * (startingFrequency * time + (sweepRate * time ** 2) / 2));
    });
    const result = computeShortTimeFourierTransform(signal, {sampleRate, frameSize, hopSize});
    expect(result.frameCount).toBe(8);
    expect(result.binCount).toBe(129);
    let previousPeak = 0;
    for (let frameIndex = 0; frameIndex < result.frameCount; frameIndex++) {
      expect(result.frameTimes[frameIndex]).toBe((frameIndex * hopSize) / sampleRate);
      const offset = frameIndex * result.binCount;
      const peak = findMaximumIndex(result.magnitudes.subarray(offset, offset + result.binCount));
      const centerTime = result.frameTimes[frameIndex] + frameSize / (2 * sampleRate);
      const centerBin = ((startingFrequency + sweepRate * centerTime) * frameSize) / sampleRate;
      expect(Math.abs(peak - centerBin)).toBeLessThan(1);
      expect(peak).toBeGreaterThan(previousPeak);
      previousPeak = peak;
    }
  });

  test('pads short and partial frames and retains one frame for empty input', () => {
    const options = {sampleRate: 8, frameSize: 4, hopSize: 2, window: 'rectangular'} as const;
    const result = computeShortTimeFourierTransform([1, 2, 3, 4, 5], options);
    expect(result.frameCount).toBe(2);
    expect(Array.from(result.frameTimes)).toEqual([0, 0.25]);
    expect(result.magnitudes[0]).toBe(10);
    expect(result.magnitudes[result.binCount]).toBe(12);
    expect(computeShortTimeFourierTransform([3], options).magnitudes[0]).toBe(3);
    expect(computeShortTimeFourierTransform([], options).frameCount).toBe(1);
  });
});
