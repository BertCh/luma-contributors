// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect} from 'vitest';
import type {GlobalPoissonGLMFixture} from './global-poisson-glm-reference';

type ResultRows = Readonly<Record<string, Float32Array | Uint32Array | Int32Array>>;

export function expectGlobalPoissonGLMVector(
  actual: ArrayLike<number>,
  expected: ArrayLike<number>,
  tolerance: number
): void {
  expect(actual.length).toBe(expected.length);
  for (let index = 0; index < expected.length; index++) {
    if (Number.isNaN(expected[index])) {
      expect(Number.isNaN(actual[index]), `entry ${index}`).toBe(true);
    } else {
      expect(Number.isFinite(actual[index]), `entry ${index}`).toBe(true);
      expect(Math.abs(actual[index] - expected[index]), `entry ${index}`).toBeLessThanOrEqual(
        tolerance * Math.max(1, Math.abs(expected[index]))
      );
    }
  }
}

export function expectGlobalPoissonGLMFixture(
  actual: ResultRows,
  {expected, input, options}: GlobalPoissonGLMFixture,
  tolerance: number
): void {
  expectGlobalPoissonGLMVector(actual['fittedMeans'], expected.fittedMeans, tolerance);
  expectGlobalPoissonGLMVector(actual['coefficients'], expected.coefficients, tolerance);
  if (expected.code === 0) {
    const predicted = expected.fittedMeans.map((mean, row) => {
      if (Number.isNaN(mean)) return NaN;
      let linear = actual['coefficients'][0];
      for (let column = 0; column < options.predictorCount; column++) {
        linear +=
          input.predictors![row * options.predictorCount + column] *
          actual['coefficients'][column + 1];
      }
      return Math.exp(linear + (input.offset?.[row] ?? 0));
    });
    expectGlobalPoissonGLMVector(predicted, actual['fittedMeans'], tolerance);
  }
  expect(Array.from(actual['validity'])).toEqual([Number(expected.code === 0)]);
  for (const name of [
    'validCount',
    'invalidCount',
    'code',
    'converged',
    'iterationLimitReached'
  ] as const) {
    expect(Array.from(actual[name]), name).toEqual([expected[name]]);
  }
  expect(actual['iterationCount'].length).toBe(1);
  if (expected.iterationCount !== undefined) {
    expect(actual['iterationCount'][0]).toBe(expected.iterationCount);
  } else {
    expect(actual['iterationCount'][0]).toBeGreaterThan(0);
    expect(actual['iterationCount'][0]).toBeLessThan(options.maximumIterations!);
  }
}
