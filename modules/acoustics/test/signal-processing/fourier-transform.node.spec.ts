// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  computeFourierTransform,
  computeInverseFourierTransform,
  computeInverseRealFourierTransform,
  computeRealFourierTransform,
  createFourierTransformPlan,
  createRealFourierTransformPlan,
  getNextPowerOfTwo,
  isPowerOfTwo
} from '@luma-contributors/acoustics/signal-processing';
import {expect, test, describe} from 'vitest';

function createRandomSamples(size: number, seed: number): Float64Array {
  let state = seed;
  return Float64Array.from({length: size}, () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 31 - 1;
  });
}

function computeDirectTransform(real: Float64Array, imaginary: Float64Array): Float64Array {
  const size = real.length;
  const interleaved = new Float64Array(2 * size);
  for (let binIndex = 0; binIndex < size; binIndex++) {
    for (let sampleIndex = 0; sampleIndex < size; sampleIndex++) {
      const angle = (-2 * Math.PI * binIndex * sampleIndex) / size;
      const cosine = Math.cos(angle);
      const sine = Math.sin(angle);
      interleaved[2 * binIndex] += real[sampleIndex] * cosine - imaginary[sampleIndex] * sine;
      interleaved[2 * binIndex + 1] += real[sampleIndex] * sine + imaginary[sampleIndex] * cosine;
    }
  }
  return interleaved;
}

function computeEnergy(real: Float64Array, imaginary: Float64Array): number {
  return real.reduce((energy, value, index) => energy + value ** 2 + imaginary[index] ** 2, 0);
}

describe('Fourier transform', () => {
  test.each([
    1, 2, 4, 8, 64, 1024
  ])('matches a direct DFT, Parseval and an inverse round trip for %i complex samples', size => {
    const inputReal = createRandomSamples(size, 859);
    const inputImaginary = createRandomSamples(size, 503);
    const expected = computeDirectTransform(inputReal, inputImaginary);
    const real = inputReal.slice();
    const imaginary = inputImaginary.slice();
    const plan = createFourierTransformPlan(size);
    computeFourierTransform(plan, real, imaginary);
    let maximumError = 0;
    for (let binIndex = 0; binIndex < size; binIndex++) {
      maximumError = Math.max(
        maximumError,
        Math.hypot(
          real[binIndex] - expected[2 * binIndex],
          imaginary[binIndex] - expected[2 * binIndex + 1]
        )
      );
    }
    expect(maximumError).toBeLessThan(1e-9 * size);
    const inputEnergy = computeEnergy(inputReal, inputImaginary);
    expect(Math.abs(computeEnergy(real, imaginary) / size / inputEnergy - 1)).toBeLessThan(1e-12);

    computeInverseFourierTransform(plan, real, imaginary);
    maximumError = 0;
    for (let sampleIndex = 0; sampleIndex < size; sampleIndex++) {
      maximumError = Math.max(
        maximumError,
        Math.hypot(
          real[sampleIndex] - inputReal[sampleIndex],
          imaginary[sampleIndex] - inputImaginary[sampleIndex]
        )
      );
    }
    expect(maximumError).toBeLessThan(1e-12);
  });

  test.each([
    2, 4, 64, 1024
  ])('matches the complex transform and reconstructs %i real samples with zero padding', size => {
    const input = createRandomSamples(size - 1, 32);
    const plan = createRealFourierTransformPlan(size);
    const real = new Float64Array(plan.binCount + 1).fill(123);
    const imaginary = new Float64Array(plan.binCount + 1).fill(456);
    const referenceReal = new Float64Array(size);
    referenceReal.set(input);
    const referenceImaginary = new Float64Array(size);
    computeFourierTransform(createFourierTransformPlan(size), referenceReal, referenceImaginary);
    computeRealFourierTransform(plan, input, real, imaginary);
    let maximumError = 0;
    for (let binIndex = 0; binIndex < plan.binCount; binIndex++) {
      maximumError = Math.max(
        maximumError,
        Math.hypot(
          real[binIndex] - referenceReal[binIndex],
          imaginary[binIndex] - referenceImaginary[binIndex]
        )
      );
    }
    expect(maximumError).toBeLessThan(1e-11);
    expect(imaginary[0]).toBe(0);
    expect(imaginary[size / 2]).toBe(0);
    expect(real[plan.binCount]).toBe(123);
    expect(imaginary[plan.binCount]).toBe(456);

    const output = new Float64Array(size);
    computeInverseRealFourierTransform(plan, real, imaginary, output);
    const sampleError = output.reduce(
      (largest, sample, sampleIndex) =>
        Math.max(largest, Math.abs(sample - (input[sampleIndex] ?? 0))),
      0
    );
    expect(sampleError).toBeLessThan(1e-12);
  });

  test('validates plan sizes and transform buffer lengths', () => {
    for (const size of [0, 3, -8, 1.5, Infinity, 2 ** 52 - 1]) {
      expect(isPowerOfTwo(size)).toBe(false);
      expect(() => createFourierTransformPlan(size)).toThrow(RangeError);
    }
    expect(getNextPowerOfTwo(0)).toBe(1);
    expect(getNextPowerOfTwo(33)).toBe(64);
    expect(getNextPowerOfTwo(2 ** 50 + 1)).toBe(2 ** 51);
    expect(() => createRealFourierTransformPlan(1)).toThrow(RangeError);
    const complexPlan = createFourierTransformPlan(4);
    const realPlan = createRealFourierTransformPlan(4);
    const exact = new Float64Array(4);
    const short = new Float64Array(2);
    expect(() => computeFourierTransform(complexPlan, exact, short)).toThrow(RangeError);
    expect(() => computeInverseFourierTransform(complexPlan, short, exact)).toThrow(RangeError);
    expect(() => computeRealFourierTransform(realPlan, exact, short, exact)).toThrow(RangeError);
    expect(() => computeRealFourierTransform(realPlan, new Float64Array(5), exact, exact)).toThrow(
      RangeError
    );
    expect(() => computeInverseRealFourierTransform(realPlan, exact, exact, short)).toThrow(
      RangeError
    );
  });
});
