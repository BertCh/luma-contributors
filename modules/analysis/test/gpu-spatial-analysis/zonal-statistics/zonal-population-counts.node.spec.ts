// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, expectTypeOf, it} from 'vitest';
import type {GPUZonalStatisticsOutput} from '../../../src/gpu-spatial-analysis/zonal-statistics';
import {computeZonalStatistics} from './zonal-statistics-oracle';

it('exposes the point zonal reduction ports under their singular names', () => {
  expectTypeOf<
    Pick<
      GPUZonalStatisticsOutput,
      | 'pointCount'
      | 'validCount'
      | 'sum'
      | 'weightSum'
      | 'mean'
      | 'minimum'
      | 'maximum'
      | 'variance'
      | 'standardDeviation'
    >
  >().not.toBeNever();
  expectTypeOf<
    Extract<
      keyof GPUZonalStatisticsOutput,
      | 'counts'
      | 'valueCounts'
      | 'sums'
      | 'weightSums'
      | 'means'
      | 'minima'
      | 'maxima'
      | 'variances'
      | 'standardDeviations'
    >
  >().toBeNever();
});

it('counts all assigned points and only accepts finite values and weights', () => {
  const result = computeZonalStatistics({
    featureCount: 1,
    featureRows: [0, 0],
    values: [6, Number.NaN]
  });
  expect(result.pointCount).toEqual([2]);
  expect(result.validCount).toEqual([1]);
  expect(result.variance[0]).toBeNaN();

  const invalidWeight = computeZonalStatistics({
    featureCount: 1,
    featureRows: [0, 0],
    values: [6, 8],
    weights: [1, Number.NaN]
  });
  expect(invalidWeight.pointCount).toEqual([2]);
  expect(invalidWeight.validCount).toEqual([1]);
});

it('divides weighted squared deviations by V1 - V2 / V1', () => {
  const result = computeZonalStatistics({
    featureCount: 1,
    featureRows: [0, 0],
    values: [2, 6],
    weights: [1, 3]
  });

  // The mean is 5 and the weighted squared deviation is 12. V1 = 4, V2 = 10.
  expect(result.mean).toEqual([5]);
  expect(result.variance).toEqual([8]);
  expect(result.standardDeviation).toEqual([Math.sqrt(8)]);
});
