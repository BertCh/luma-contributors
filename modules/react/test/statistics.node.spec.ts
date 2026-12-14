// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readFileSync} from 'node:fs';
import {expect, test} from 'vitest';
import {getClassBreaks, getDistributionBins} from '../src/charts/distribution';
import {createMapStyle, getMapEncoding} from '../src/map/style';
import {
  getQuantiles,
  rankValues,
  standardizeValues,
  summarizeBoxPlot,
  summarizeDistribution
} from '../src/statistics/descriptive';
import {getEqualIntervalBoundary} from '../src/statistics/numeric';
import {summarizeRelationship} from '../src/statistics/relationship';
import {getSpatialLag} from '../src/statistics/spatial-lag';

test('host statistics sources and specs declare their SPDX license and copyright', () => {
  for (const path of [
    '../src/statistics/descriptive.ts',
    '../src/statistics/numeric.ts',
    '../src/statistics/relationship.ts',
    '../src/statistics/spatial-lag.ts',
    './statistics.node.spec.ts',
    './relationship.node.spec.ts'
  ]) {
    expect(readFileSync(new URL(path, import.meta.url), 'utf8').split('\n', 2), path).toEqual([
      '// SPDX-License-Identifier: MIT',
      '// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors'
    ]);
  }
});

test('quantiles preserve repeated requests, ties and original order', () => {
  const values = Float64Array.of(8, NaN, 2, 2, Infinity, 4);
  expect(getQuantiles(values, [1, 0.25, 0, 0.5, 0.75, 0.5])).toEqual([8, 2, 2, 3, 5, 3]);
  expect(values[0]).toBe(8);
  expect(getQuantiles([Infinity], [0, 1])).toEqual([NaN, NaN]);
  expect(getQuantiles([-1e308, 1e308], [0.5])).toEqual([0]);
  for (const probability of [-0.1, 1.1, NaN, Infinity]) {
    expect(() => getQuantiles([], [probability])).toThrow(RangeError);
  }
});

test('opposite-sign quantiles preserve a representable midpoint residual', () => {
  expect(getQuantiles([-1e16, 1e16 + 2], [0.25, 0.5])).toEqual([-5e15, 1]);
  expect(getQuantiles([-1e9, 1e9 + 2 ** -23], [0.5])).toEqual([2 ** -24]);
  expect(getQuantiles([-Number.MIN_VALUE, 2 * Number.MIN_VALUE], [0.5])).toEqual([0]);
});

test('mixed-sign equal intervals preserve thresholds and put boundary values in the higher bin', () => {
  const values = [-2, -1, 0, 1, 2, 3];
  expect(getClassBreaks(values, 5, 'equal')).toEqual([-1, 0, 1, 2]);
  const bins = getDistributionBins(values, 5);
  expect(bins.map(bin => bin.upper)).toEqual([-1, 0, 1, 2, 3]);
  expect(bins.map(bin => bin.count)).toEqual([1, 1, 1, 1, 2]);
});

test('mixed-sign decimal intervals place zero in the higher histogram bin and map category', () => {
  const values = [-0.4, -0.35, -0.25, -0.15, -0.05, 0, 0.1];
  const bins = getDistributionBins(values, 5);
  expect({
    upperBoundary: bins[3].upper,
    counts: bins.map(bin => bin.count)
  }).toEqual({upperBoundary: 0, counts: [2, 1, 1, 1, 2]});
  const {breaks, categories} = getMapEncoding(
    {...createMapStyle('value'), method: 'equal', classes: 5},
    values
  );
  expect({lastBreak: breaks.at(-1), categories}).toEqual({
    lastBreak: 0,
    categories: [0, 0, 1, 2, 3, 4, 4]
  });
});

test('equal intervals calculate their boundaries from the exact index and count', () => {
  expect([1, 2, 3, 4].map(index => getEqualIntervalBoundary(-0.4, 0.1, index, 5))).toEqual([
    -0.30000000000000004, -0.2, -0.1, 0
  ]);
  expect(getEqualIntervalBoundary(-1e16, 1e16 + 2, 1, 2)).toBe(1);
  expect(getEqualIntervalBoundary(-Number.MAX_VALUE, Number.MAX_VALUE, 3, 4)).toBe(
    Number.MAX_VALUE / 2
  );
});

test('opposite-sign quarter points retain residuals through cancellation', () => {
  const magnitude = 2 ** 30;
  const increment = 2 ** -22;
  const lower = -magnitude - increment;
  const upper = 3 * magnitude + 4 * increment;
  expect(getQuantiles([lower, upper], [0.25])).toEqual([increment / 4]);
  expect(getQuantiles([-upper, -lower], [0.75])).toEqual([-increment / 4]);
  expect(getQuantiles([-Number.MAX_VALUE, Number.MAX_VALUE], [0.25, 0.75])).toEqual([
    -Number.MAX_VALUE / 2,
    Number.MAX_VALUE / 2
  ]);
});

test('whiskers include exact fences and outlier ranges contain only observed tails', () => {
  const summary = summarizeBoxPlot([-8, -3, 0, 0, 1, 2, 2, 5, 8, NaN, -Infinity]);
  expect(summary).toMatchObject({
    count: 9,
    missingCount: 2,
    firstQuartile: 0,
    median: 1,
    thirdQuartile: 2,
    interquartileRange: 2,
    lowerWhisker: -3,
    upperWhisker: 5,
    lowerOutlierCount: 1,
    upperOutlierCount: 1,
    lowerOutliers: [-8, -8],
    upperOutliers: [8, 8]
  });
  expect(summarizeBoxPlot([3, 3, 3, 3, 9])).toMatchObject({
    interquartileRange: 0,
    lowerOutliers: null,
    upperWhisker: 3,
    upperOutliers: [9, 9]
  });
  expect(summarizeBoxPlot([NaN])).toMatchObject({
    count: 0,
    missingCount: 1,
    lowerWhisker: NaN,
    upperWhisker: NaN,
    lowerOutliers: null,
    upperOutliers: null
  });
});

test('box fences preserve classification when absolute quartiles round after translation', () => {
  const translation = 2 ** 52;
  const values = [0, 1, 1, 1, 2, 3];
  expect(summarizeBoxPlot(values)).toMatchObject({
    firstQuartile: 1,
    thirdQuartile: 1.75,
    interquartileRange: 0.75,
    upperWhisker: 2,
    upperOutlierCount: 1,
    upperOutliers: [3, 3]
  });
  expect(summarizeBoxPlot(values.map(value => value + translation))).toMatchObject({
    firstQuartile: translation + 1,
    thirdQuartile: translation + 2,
    interquartileRange: 0.75,
    upperWhisker: translation + 2,
    upperOutlierCount: 1,
    upperOutliers: [translation + 3, translation + 3]
  });
});

test('a value one step beyond the Tukey fence remains an outlier after translation', () => {
  const original = [-1.5 - Number.EPSILON, 1.5, 1.5, 3.5, 3.5];
  const translated = original.map(value => value + 3.5);
  for (const values of [original, translated]) {
    expect(summarizeBoxPlot(values)).toMatchObject({
      lowerWhisker: values[1],
      lowerOutliers: [values[0], values[0]]
    });
    expect(summarizeBoxPlot(values.map(value => -value))).toMatchObject({
      upperWhisker: -values[1],
      upperOutliers: [-values[0], -values[0]]
    });
  }
  expect(summarizeBoxPlot([2, 5, 5, 7, 7])).toMatchObject({
    lowerWhisker: 2,
    lowerOutliers: null
  });
  expect(summarizeBoxPlot([-7, -7, -5, -5, -2])).toMatchObject({
    upperWhisker: -2,
    upperOutliers: null
  });
});

test('an observation equal to a rounded fence is classified by the exact fence', () => {
  const values = [
    0,
    2 * Number.MIN_VALUE,
    2 * Number.MIN_VALUE,
    3 * Number.MIN_VALUE,
    3 * Number.MIN_VALUE
  ];
  expect(summarizeBoxPlot(values)).toMatchObject({lowerOutlierCount: 1});
  expect(summarizeBoxPlot(values.map(value => -value))).toMatchObject({upperOutlierCount: 1});
});

test('ranks and population scores stay aligned with missing and constant rows', () => {
  expect([...rankValues([9, NaN, 2, -Infinity, 2, 3])]).toEqual([4, NaN, 1.5, NaN, 1.5, 3]);
  expect([...standardizeValues([5, 5, NaN])]).toEqual([NaN, NaN, NaN]);
  expect([...standardizeValues([1e16, Infinity, 1e16 + 2])]).toEqual([-1, NaN, 1]);
  expect([...standardizeValues([-1e308, 1e308])]).toEqual([-1, 1]);
  expect([...standardizeValues([0, Number.MIN_VALUE])]).toEqual([-1, 1]);
  expect(summarizeDistribution([-1e308, 1, 1e308]).mean).toBeCloseTo(1 / 3);
});

test('a host mean retains a normal residual after extreme values cancel', () => {
  expect(summarizeDistribution([-1e308, 1e-20, 1e308]).mean).toBe(1e-20 / 3);
});

test('pairwise deletion precedes ranking and counts unmatched trailing rows', () => {
  const result = summarizeRelationship([1, 2, 2, 3, 3, 9], [10, 20, 30, NaN, 40]);
  expect(result.count).toBe(4);
  expect(result.missingCount).toBe(2);
  expect(result.slope).toBeCloseTo(15);
  expect(result.intercept).toBeCloseTo(-5);
  expect(result.spearman).toBeCloseTo(3 / Math.sqrt(10));
  const nonlinear = summarizeRelationship([1, 2, 3, 4], [100, 9, 4, 1]);
  expect(nonlinear.spearman).toBe(-1);
  expect(nonlinear.pearson).toBeGreaterThan(-0.9);
  expect(nonlinear.rSquared).toBeCloseTo(nonlinear.pearson ** 2);
});

test('regression in original units handles large offsets, overflowing spans and tiny spans', () => {
  const offset = 1e16;
  const tight = summarizeRelationship([offset, offset + 2], [offset + 2, offset + 4]);
  expect(tight).toMatchObject({pearson: 1, slope: 1, intercept: 2});
  const wide = summarizeRelationship([-1e308, 0, 1e308], [1e308, 0, -1e308]);
  expect(wide).toMatchObject({pearson: -1, slope: -1, intercept: 0});
  const mixed = summarizeRelationship([0, 1e-300], [0, 1e300]);
  expect(mixed).toMatchObject({pearson: 1, slope: NaN, intercept: 0});
  expect(summarizeRelationship([0, 1], [8, 8])).toMatchObject({
    slope: 0,
    intercept: 8,
    pearson: NaN,
    spearman: NaN,
    rSquared: NaN
  });
  const constant = 1.5 + 2 * Number.EPSILON;
  expect(summarizeRelationship([0, 1, 2], [constant, constant, constant])).toMatchObject({
    slope: 0,
    intercept: constant
  });
  for (const column of [[], [1], [1, 1], [Infinity, NaN]]) {
    expect(summarizeRelationship(column, [1, 2])).toMatchObject({
      slope: NaN,
      intercept: NaN,
      pearson: NaN,
      spearman: NaN,
      rSquared: NaN
    });
  }
});

test('lag drops missing and zero-weight neighbors and renormalizes each directed row', () => {
  const values = Float32Array.of(5, 10, NaN, 20, 1, 12);
  const graph = {
    offsets: Uint32Array.of(0, 4, 5, 6, 6, 7, 8),
    neighbors: Uint32Array.of(1, 2, 3, 4, 0, 1, 2, 5),
    weights: [1, 4, 3, 0, 2, 1, 1, 1]
  };
  expect([...getSpatialLag(values, graph)]).toEqual([17.5, 5, NaN, NaN, NaN, 12]);
  expect([...getSpatialLag(values, {...graph, weights: undefined})]).toEqual([
    31 / 3,
    5,
    NaN,
    NaN,
    NaN,
    12
  ]);
  expect([
    ...getSpatialLag([1e308, -1e308], {
      offsets: [0, 2, 2],
      neighbors: [0, 1],
      weights: [1e308, 1e308]
    })
  ]).toEqual([0, NaN]);
  expect(getSpatialLag([], {offsets: [0], neighbors: []})).toHaveLength(0);
});

test('a zero-weight extreme cannot contaminate the scaled neighbor sum', () => {
  const result = getSpatialLag([1e308, 1e-300, 3e-300], {
    offsets: [0, 3, 3, 3],
    neighbors: [0, 1, 2],
    weights: [0, 1, 1]
  });
  expect(result[0] / 1e-300).toBeCloseTo(2);
});

test('lag averages nearby float64 measurements before rounding back to the original units', () => {
  const timestamp = 1700000000000;
  const increment = 2 ** -12;
  const values = Float64Array.of(timestamp, timestamp, timestamp + 2 * increment);
  expect([
    ...getSpatialLag(values, {
      offsets: [0, 3, 4, 4],
      neighbors: [0, 1, 2, 2]
    })
  ]).toEqual([timestamp + increment, timestamp + 2 * increment, NaN]);
});

test('lag retains the contribution of a tiny positive weight across a wide same-sign range', () => {
  const topology = {offsets: [0, 2, 2], neighbors: [0, 1], weights: [2 ** -53, 1]};
  const expected = 2 - Number.EPSILON;
  expect([...getSpatialLag([2 ** 53, 1], topology)]).toEqual([expected, NaN]);
  expect([...getSpatialLag([-(2 ** 53), -1], topology)]).toEqual([-expected, NaN]);
});

test.each([
  {values: [0, 1e300], weights: [1e200, 1e-130], expected: 1e-30},
  {values: [0, 1e308], weights: [1e308, 1e-100], expected: 1e-100},
  {values: [1e200, -1e200, 1e-100], weights: [1e200, 1e200, 1e60], expected: 5e-241}
])('lag retains a weighted contribution of $expected through extreme scaling', ({
  values,
  weights,
  expected
}) => {
  const result = getSpatialLag(values, {
    offsets: [0, ...values.map(() => values.length)],
    neighbors: values.map((_, index) => index),
    weights
  });
  expect(result[0] / expected).toBeCloseTo(1, 14);
});

test('malformed topology is rejected even when the focal value is missing', () => {
  const graph = {offsets: [0, 1, 1], neighbors: [1]};
  for (const invalid of [
    {offsets: [0, 1]},
    {offsets: [1, 1, 1]},
    {offsets: [0, 0.5, 1]},
    {offsets: [0, 2, 1]},
    {neighbors: [2]},
    {neighbors: [0.5]},
    {weights: []},
    {weights: [-1]},
    {weights: [NaN]}
  ]) {
    expect(() => getSpatialLag([NaN, 2], {...graph, ...invalid})).toThrow(RangeError);
  }
});
