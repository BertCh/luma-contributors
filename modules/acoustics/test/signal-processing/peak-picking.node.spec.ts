// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  computeMagnitudeSpectrum,
  convertFrequencyRatioToCents,
  estimateFundamentalFrequency,
  estimatePartialFrequency,
  findSpectralPeaks,
  interpolateParabolicPeak
} from '@luma-contributors/acoustics/signal-processing';
import {expect, test, describe} from 'vitest';

const SAMPLE_RATE = 48000;
const TONE_LENGTH = SAMPLE_RATE / 2;
const STIFFNESS = 1e-4;
const FREQUENCIES = [41.2, 55, 110, 261.63, 440, 1000, 3520];

function createRandomGenerator(seed: number): () => number {
  let state = seed;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
}

function createTone(
  frequency: number,
  amplitudes: readonly number[],
  seed: number,
  stiffness = 0,
  decayTime = Infinity,
  sampleCount = TONE_LENGTH
): Float64Array {
  const random = createRandomGenerator(seed);
  const phases = amplitudes.map(() => 2 * Math.PI * random());
  const partials = amplitudes.map(
    (_, index) => (index + 1) * frequency * Math.sqrt(1 + stiffness * (index + 1) ** 2)
  );
  return Float64Array.from({length: sampleCount}, (_, sampleIndex) => {
    const time = sampleIndex / SAMPLE_RATE;
    let sample = 0;
    for (let partialIndex = 0; partialIndex < partials.length; partialIndex++) {
      if (partials[partialIndex] < SAMPLE_RATE / 2) {
        sample +=
          amplitudes[partialIndex] *
          Math.sin(2 * Math.PI * partials[partialIndex] * time + phases[partialIndex]);
      }
    }
    return sample * Math.exp(-time / decayTime);
  });
}

describe('spectral peaks', () => {
  test('recovers the vertex of a known parabola', () => {
    const valueAt = (coordinate: number) => 4 - 2 * (coordinate - 0.3) ** 2;
    const peak = interpolateParabolicPeak(valueAt(-1), valueAt(0), valueAt(1));
    expect(peak.offset).toBeCloseTo(0.3, 14);
    expect(peak.value).toBeCloseTo(4, 14);
  });

  test('resolves two off-bin sines to within 0.05 bins, in descending magnitude order', () => {
    const fftSize = 16384;
    const binFrequencyStep = SAMPLE_RATE / fftSize;
    const firstBin = 153.37;
    const secondBin = 177.79;
    const samples = Float64Array.from(
      {length: fftSize / 4},
      (_, sampleIndex) =>
        0.8 * Math.sin((2 * Math.PI * firstBin * sampleIndex) / fftSize + 1.2) +
        0.5 * Math.sin((2 * Math.PI * secondBin * sampleIndex) / fftSize + 2.5)
    );
    const {magnitudes} = computeMagnitudeSpectrum(samples, {fftSize});
    const peaks = findSpectralPeaks(magnitudes, {
      sampleRate: SAMPLE_RATE,
      fftSize,
      maximumPeakCount: 2
    });
    expect(peaks).toHaveLength(2);
    expect(peaks[0].magnitude).toBeGreaterThan(peaks[1].magnitude);
    expect(Math.abs(peaks[0].frequency / binFrequencyStep - firstBin)).toBeLessThan(0.05);
    expect(Math.abs(peaks[1].frequency / binFrequencyStep - secondBin)).toBeLessThan(0.05);
  });
});

describe('partial frequency', () => {
  test('recovers an off-bin unit sine to 0.01 cent and 1% amplitude', () => {
    const frequency = 437.31;
    const samples = createTone(frequency, [1], 1743);
    const partial = estimatePartialFrequency(samples, SAMPLE_RATE, 440);
    const centsError = Math.abs(convertFrequencyRatioToCents(partial.frequency, frequency));
    expect(centsError).toBeLessThan(0.01);
    expect(Math.abs(partial.magnitude - 1)).toBeLessThan(0.01);

    const exact = estimatePartialFrequency(samples, SAMPLE_RATE, frequency, {searchCents: 0});
    expect(exact.frequency).toBe(frequency);
    expect(Math.abs(exact.magnitude - 1)).toBeLessThan(0.01);
  });

  test('selects the stronger of two partials 50 cents apart', () => {
    const lowerFrequency = 731.29;
    const upperFrequency = lowerFrequency * 2 ** (50 / 1200);
    const weaker = createTone(lowerFrequency, [0.4], 8431);
    const stronger = createTone(upperFrequency, [0.8], 1743);
    const samples = weaker.map((sample, index) => sample + stronger[index]);
    const partial = estimatePartialFrequency(samples, SAMPLE_RATE, lowerFrequency, {
      searchCents: 60
    });
    expect(Math.abs(convertFrequencyRatioToCents(partial.frequency, upperFrequency))).toBeLessThan(
      0.01
    );
    expect(Math.abs(partial.magnitude / 0.8 - 1)).toBeLessThan(0.01);

    const narrow = estimatePartialFrequency(samples, SAMPLE_RATE, lowerFrequency, {
      searchCents: 10
    });
    expect(Math.abs(convertFrequencyRatioToCents(narrow.frequency, lowerFrequency))).toBeLessThan(
      0.01
    );
    expect(Math.abs(narrow.magnitude / 0.4 - 1)).toBeLessThan(0.01);
  });
});

describe('fundamental frequency', () => {
  const harmonicAmplitudes = Array.from({length: 10}, (_, index) => 1 / (index + 1));
  const weakFundamental = [0.075, 1, ...harmonicAmplitudes.slice(2)];
  const cases = [
    {name: 'sine', amplitudes: [1], stiffness: 0, decayTime: Infinity, tolerance: 1},
    {
      name: 'harmonics',
      amplitudes: harmonicAmplitudes,
      stiffness: 0,
      decayTime: Infinity,
      tolerance: 1
    },
    {
      name: 'weak fundamental',
      amplitudes: weakFundamental,
      stiffness: 0,
      decayTime: Infinity,
      tolerance: 1
    },
    {
      name: 'exponential decay',
      amplitudes: harmonicAmplitudes,
      stiffness: 0,
      decayTime: 0.04,
      tolerance: 1
    },
    {
      name: 'stiff string',
      amplitudes: harmonicAmplitudes,
      stiffness: STIFFNESS,
      decayTime: Infinity,
      tolerance: 0.03
    }
  ];

  test.each(
    cases
  )('is accurate without octave errors for $name at all reference frequencies', tone => {
    for (const [index, frequency] of FREQUENCIES.entries()) {
      const samples = createTone(
        frequency,
        tone.amplitudes,
        19087 + 179 * index,
        tone.stiffness,
        tone.decayTime
      );
      const actual = estimateFundamentalFrequency(samples, SAMPLE_RATE);
      const reference = frequency * Math.sqrt(1 + tone.stiffness);
      const error = Math.abs(convertFrequencyRatioToCents(actual, reference));
      expect(error, `${tone.name} at ${frequency} Hz (measured ${actual} Hz)`).toBeLessThan(
        tone.tolerance
      );
    }
  });

  test('finds the lower tone with just a weak first partial and a strong second partial', () => {
    const samples = createTone(55, [0.02, 1], 503);
    const measured = estimateFundamentalFrequency(samples, SAMPLE_RATE);
    expect(Math.abs(convertFrequencyRatioToCents(measured, 55))).toBeLessThan(1);
  });

  test('resolves rapidly decaying low partials across different starting phases', () => {
    for (const seed of [8427, 30127, 80881, 180241, 515311]) {
      const samples = createTone(41.2, harmonicAmplitudes, seed, 0, 0.01);
      const measured = estimateFundamentalFrequency(samples, SAMPLE_RATE);
      expect(Math.abs(convertFrequencyRatioToCents(measured, 41.2))).toBeLessThan(1);
    }
  });

  test('estimates a sine in white noise with a measured −30 dB signal-to-noise ratio', () => {
    const frequency = 261.63;
    const tone = createTone(frequency, [1], 1743, 0, Infinity, SAMPLE_RATE);
    const random = createRandomGenerator(2818);
    const noise = Float64Array.from(tone, () => random() * 2 - 1);
    const sumOfSquares = (samples: Float64Array) =>
      samples.reduce((sum, sample) => sum + sample ** 2, 0);
    const tonePower = sumOfSquares(tone);
    const noiseScale = Math.sqrt((1000 * tonePower) / sumOfSquares(noise));
    const mixture = tone.map((sample, index) => sample + noiseScale * noise[index]);
    expect(10 * Math.log10(tonePower / (sumOfSquares(noise) * noiseScale ** 2))).toBeCloseTo(
      -30,
      12
    );
    const measured = estimateFundamentalFrequency(mixture, SAMPLE_RATE);
    const error = Math.abs(convertFrequencyRatioToCents(measured, frequency));
    console.log(`Pitch error at −30 dB SNR: ${error.toFixed(3)} cents`);
    expect(error).toBeLessThan(5);
  });

  test('returns NaN for silence, a constant offset, and a white-noise-only frame', () => {
    const random = createRandomGenerator(2007);
    expect(estimateFundamentalFrequency(new Float32Array(800), SAMPLE_RATE)).toBeNaN();
    expect(estimateFundamentalFrequency(new Float32Array(901).fill(0.5), SAMPLE_RATE)).toBeNaN();
    const noise = Float64Array.from({length: TONE_LENGTH}, () => 2 * random() - 1);
    expect(estimateFundamentalFrequency(noise, SAMPLE_RATE)).toBeNaN();
  });
});
