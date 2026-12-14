// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {convolveSignals, OverlapAddConvolver} from '@luma-contributors/acoustics/signal-processing';
import {expect, test, describe} from 'vitest';

function createRandomSignal(length: number, seed: number): Float32Array {
  let state = seed;
  return Float32Array.from({length}, () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 31 - 1;
  });
}

function convolveDirectly(signal: Float32Array, impulseResponse: Float32Array): Float64Array {
  const result = new Float64Array(signal.length + impulseResponse.length - 1);
  for (let sampleIndex = 0; sampleIndex < signal.length; sampleIndex++) {
    for (let impulseIndex = 0; impulseIndex < impulseResponse.length; impulseIndex++) {
      result[sampleIndex + impulseIndex] += signal[sampleIndex] * impulseResponse[impulseIndex];
    }
  }
  return result;
}

function computeMaximumDifference(first: ArrayLike<number>, second: ArrayLike<number>): number {
  let maximumDifference = 0;
  for (let index = 0; index < first.length; index++) {
    maximumDifference = Math.max(maximumDifference, Math.abs(first[index] - second[index]));
  }
  return maximumDifference;
}

describe('FFT convolution', () => {
  test('matches direct convolution for random audio and impulse response', () => {
    const signal = createRandomSignal(3000, 52);
    const impulseResponse = createRandomSignal(700, 79);
    const expected = convolveDirectly(signal, impulseResponse);
    expect(expected).toHaveLength(3699);
    for (const options of [{}, {blockSize: 283}]) {
      const actual = convolveSignals(signal, impulseResponse, options);
      expect(actual).toHaveLength(expected.length);
      expect(computeMaximumDifference(actual, expected)).toBeLessThan(1e-5);
    }
  });

  test('streams partitioned convolution through the end of the impulse tail and resets', () => {
    const blockSize = 128;
    const signal = createRandomSignal(4217, 20);
    const impulseResponse = createRandomSignal(5000, 7);
    const expected = convolveSignals(signal, impulseResponse);
    const convolver = new OverlapAddConvolver(impulseResponse, blockSize);
    const block = new Float32Array(blockSize);
    const actual = new Float32Array(Math.ceil(expected.length / blockSize) * blockSize);
    for (let start = 0; start < actual.length; start += blockSize) {
      block.fill(0);
      block.set(signal.subarray(start, start + blockSize));
      convolver.processBlock(block, block);
      actual.set(block, start);
    }
    expect(computeMaximumDifference(actual.subarray(0, expected.length), expected)).toBeLessThan(
      1e-5
    );
    expect(actual.subarray(expected.length).every(sample => Math.abs(sample) < 1e-12)).toBe(true);

    convolver.reset();
    block.set(signal.subarray(0, blockSize));
    convolver.processBlock(block, block);
    expect(computeMaximumDifference(block, actual)).toBeLessThan(1e-12);
    expect(() => convolver.processBlock(new Float32Array(2), block)).toThrow(RangeError);
  });

  test('handles single-sample blocks and empty impulses', () => {
    const convolver = new OverlapAddConvolver([2, 3, 4], 1);
    const output = new Float32Array(1);
    for (const [sample, expected] of [
      [2, 4],
      [1, 8],
      [0, 11],
      [0, 4],
      [0, 0]
    ]) {
      convolver.processBlock(Float32Array.of(sample), output);
      expect(output[0]).toBe(expected);
    }
    new OverlapAddConvolver([], 1).processBlock(Float32Array.of(5), output);
    expect(output[0]).toBe(0);
    expect(convolveSignals([1], [])).toHaveLength(0);
  });

  test('convolves ten seconds of 48 kHz audio with a two-second impulse in under three seconds', () => {
    const sampleRate = 48000;
    const signal = createRandomSignal(10 * sampleRate, 827);
    const impulseResponse = createRandomSignal(2 * sampleRate, 1007);
    const start = performance.now();
    const output = convolveSignals(signal, impulseResponse);
    const elapsedMilliseconds = performance.now() - start;
    console.log(`48 kHz convolution (10 s × 2 s): ${elapsedMilliseconds.toFixed(1)} ms`);
    expect(output).toHaveLength(575999);
    expect(output[0]).toBeCloseTo(signal[0] * impulseResponse[0], 7);
    expect(
      Math.abs(
        output[output.length - 1] -
          signal[signal.length - 1] * impulseResponse[impulseResponse.length - 1]
      )
    ).toBeLessThan(1e-7);
    expect(elapsedMilliseconds).toBeLessThan(3000);
  });
});
