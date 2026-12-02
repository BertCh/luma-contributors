// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, expectTypeOf, it} from 'vitest';
import type {
  GPUGroupStatisticsColumnOutput,
  GPUGroupStatisticsOutput,
  GPUTemporalReductionOutput,
  GPUValueCubeOutput
} from '@luma-contributors/analysis/dataframe-analysis';
import type {GPUStopValueCubeRecipeOutput} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {computeGroupStatisticsOnCPU} from './group-statistics-oracle';

it('publishes the singular dataframe reduction ports', () => {
  expectTypeOf<keyof GPUGroupStatisticsColumnOutput>().toEqualTypeOf<
    | 'validCount'
    | 'fixedPointSum'
    | 'sum'
    | 'mean'
    | 'minimum'
    | 'maximum'
    | 'variance'
    | 'standardDeviation'
    | 'skewness'
    | 'kurtosis'
    | 'median'
    | 'quantiles'
    | 'modes'
    | 'uniqueCount'
    | 'zScores'
    | 'status'
  >();
  expectTypeOf<keyof GPUGroupStatisticsOutput>().toEqualTypeOf<'keys' | 'rowCount' | 'status'>();
  expectTypeOf<keyof GPUTemporalReductionOutput>().toEqualTypeOf<
    'validCount' | 'minimum' | 'maximum' | 'first' | 'last' | 'occupiedSlots'
  >();
  expectTypeOf<keyof GPUValueCubeOutput>().toEqualTypeOf<
    'validCount' | 'sum' | 'mean' | 'status'
  >();
  expectTypeOf<keyof GPUStopValueCubeRecipeOutput>().toEqualTypeOf<'validCount'>();
});

it.each([
  {variance: 'sample', expectedVariance: 8},
  {variance: 'population', expectedVariance: 4}
] as const)('separates admitted rows from finite values with $variance variance', fixture => {
  const result = computeGroupStatisticsOnCPU({
    keys: [1n, 1n],
    keyBits: 32,
    columns: [Float32Array.of(2, NaN), Float32Array.of(2, 6)],
    variance: fixture.variance,
    fractions: [],
    sumScale: 1,
    capacity: 1
  });
  expect(result.requiredCount).toBe(1);
  const [group] = result.groups;
  expect(group.rowCount).toBe(2);
  expect(group.columns[0].validCount).toBe(1);
  expect(group.columns[1].validCount).toBe(2);
  expect(group.columns[1].variance).toBe(fixture.expectedVariance);
  expect(group.columns[1].standardDeviation).toBe(Math.sqrt(fixture.expectedVariance));
});
