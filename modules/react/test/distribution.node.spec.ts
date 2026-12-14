// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement} from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import {expect, test} from 'vitest';
import {
  getBinRange,
  getClassBreaks,
  getDistributionBins,
  getDistributionSelection,
  isSameDistributionSelection,
  NaturalBreaksError,
  summarizeDistribution
} from '../src/charts/distribution';
import {DistributionChart, type DistributionChartProps} from '../src/charts/distribution-chart';
import {getRelationshipSeries} from '../src/inspection';
import {classifyMapValues} from '../src/map/style';
import {createLayer, resolveNumericRange} from '../src/workspace/session';

test('summary ignores non-finite observations and uses the population deviation', () => {
  const values = Float64Array.of(6, NaN, 2, Infinity, 0, -Infinity, 4);
  const summary = summarizeDistribution(values);
  expect(summary).toMatchObject({count: 4, min: 0, max: 6, mean: 3, median: 3});
  expect(summary.standardDeviation).toBeCloseTo(Math.sqrt(5));
  expect(values[0]).toBe(6);
  expect(summarizeDistribution({0: 9, 1: 1, 2: 3, length: 3}).median).toBe(3);
  expect(summarizeDistribution([8])).toMatchObject({mean: 8, median: 8, standardDeviation: 0});
  expect(summarizeDistribution([NaN, -Infinity])).toEqual({
    count: 0,
    min: NaN,
    max: NaN,
    mean: NaN,
    median: NaN,
    standardDeviation: NaN
  });
});

test('equal intervals and interpolated quantiles return internal thresholds only', () => {
  const values = [12, NaN, 0, 2, Infinity, 6];
  expect(getClassBreaks(values, 4, 'equal')).toEqual([3, 6, 9]);
  expect(getClassBreaks(values, 4, 'quantile')).toEqual([1.5, 4, 7.5]);
  expect(getClassBreaks([0, 0, 1, 1, 1, 1, 2, 2, 3], 4, 'quantile')).toEqual([1, 2]);
  for (const method of ['equal', 'quantile', 'natural'] as const) {
    expect(getClassBreaks(values, 1, method)).toEqual([]);
    expect(getClassBreaks([4, 4], 3, method)).toEqual([]);
    expect(getClassBreaks([NaN, Infinity], 3, method)).toEqual([]);
  }
});

test('Jenks preserves frequencies and returns the first observation of each upper class', () => {
  expect(getClassBreaks([9, 0, 7, 4], 2, 'natural')).toEqual([7]);
  expect(getClassBreaks([9, 0, 7, 4, 0, 0, 0, 0, NaN], 2, 'natural')).toEqual([4]);
  expect(getClassBreaks([5, 7, 8, 10, 50, 52, 54, 100, 104], 3, 'natural')).toEqual([50, 100]);
  expect(getClassBreaks([2, 1, 3, 2], 5, 'natural')).toEqual([2, 3]);
});

test('large offsets and outliers do not erase differences between nearby values', () => {
  const offset = 1e15;
  expect(getClassBreaks([-offset, 0, 1, 2, 40, 41], 3, 'natural')).toEqual([0, 40]);
  expect(getClassBreaks([0, 1, 2, 40, 41, offset], 3, 'natural')).toEqual([40, offset]);
  expect(summarizeDistribution([offset, offset + 1]).standardDeviation).toBe(0.5);
  expect(summarizeDistribution([-1e308, 1e308]).standardDeviation).toBe(1e308);
});

function getSquaredError(sorted: number[], first: number, last: number) {
  const centered = sorted.slice(first, last).map(value => value - sorted[first]);
  const mean = centered.reduce((sum, value) => sum + value, 0) / centered.length;
  return centered.reduce((sum, value) => sum + (value - mean) ** 2, 0);
}

function getMinimumSquaredError(sorted: number[], classes: number) {
  const costs = new Float64Array(sorted.length + 1).fill(Infinity);
  costs[0] = 0;
  for (let layer = 0; layer < classes; layer++) {
    for (let end = sorted.length; end > layer; end--) {
      let best = Infinity;
      for (let split = layer; split < end; split++) {
        if (split > 0 && sorted[split] === sorted[split - 1]) continue;
        best = Math.min(best, costs[split] + getSquaredError(sorted, split, end));
      }
      costs[end] = best;
    }
    costs[layer] = Infinity;
  }
  return costs[sorted.length];
}

test('Jenks retains the variance of tight classes far from the other observations', () => {
  for (const offset of [1e9, 1e10]) {
    const values = [0, 1, 2, 3, 4, offset, offset + 1, offset + 10];
    expect(getClassBreaks(values, 3, 'natural')).toEqual([offset, offset + 10]);
  }
  expect(getClassBreaks([0, 1, 2, 3, 4, 100, 101, 1e200], 3, 'natural')).toEqual([100, 1e200]);
  expect(getClassBreaks([0, 1e-200, 2e-200, 1e-198, 1e200], 3, 'natural')).toEqual([1e-198, 1e200]);
});

test('Jenks rejects scaling that would erase distinctions between input values', () => {
  const values = [0, 1e-200, 2e-200, 1e-198, 1e300];
  expect(() => getClassBreaks(values, 3, 'natural')).toThrow(
    expect.objectContaining({name: 'NaturalBreaksError', reason: 'precision'})
  );
  expect(getClassBreaks(values, 5, 'natural')).toEqual(values.slice(1));
});

test('both Jenks searches match independently centered exhaustive costs across scales', () => {
  let seed = 841;
  function randomInteger(limit: number) {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return Math.floor((seed / 2 ** 32) * limit);
  }

  for (const size of [20, 145]) {
    for (const scale of [2 ** -90, 1, 2 ** 90]) {
      for (const offset of [0, 1e10, 1e15]) {
        const values = Array.from({length: size}, (_, index) => {
          const separation = index % 2 ? offset : 0;
          return (separation + index * size + randomInteger(size)) * scale;
        });
        const classes = 2 + randomInteger(3);
        const breaks = getClassBreaks(values, classes, 'natural').map(value => value / scale);
        const sorted = values.map(value => value / scale).sort((left, right) => left - right);
        const cuts = [0, ...breaks.map(value => sorted.indexOf(value)), sorted.length];
        const actual = cuts
          .slice(1)
          .reduce((cost, end, index) => cost + getSquaredError(sorted, cuts[index], end), 0);
        const minimum = getMinimumSquaredError(sorted, classes);
        expect(breaks).toHaveLength(classes - 1);
        expect(actual).toBeCloseTo(minimum, 6);
      }
    }
  }
});

test('natural break and histogram requests have bounded host work', () => {
  for (const method of ['equal', 'quantile', 'natural'] as const) {
    expect(() => getClassBreaks([0, 1], 4097, method)).toThrow(/class or bin count.*4096/);
  }
  expect(() => getDistributionBins([0, 1], 2 ** 32)).toThrow(/class or bin count.*4096/);
  const overBudget = () =>
    getClassBreaks(
      Array.from({length: 7000}, (_, index) => index),
      2000,
      'natural'
    );
  expect(overBudget).toThrow(NaturalBreaksError);
  expect(overBudget).toThrow(
    expect.objectContaining({
      reason: 'budget',
      message: expect.stringContaining('Reduce the class count or input size')
    })
  );
  expect(getClassBreaks([0, 1, 2], 4096, 'natural')).toEqual([1, 2]);
});

test('inclusive brushes exclude adjacent edge values, keep the maximum and work in reverse', () => {
  const bins = getDistributionBins([0, 1, 2, 2, 5, 8, Infinity, NaN], 4);
  expect(bins.map(bin => bin.count)).toEqual([2, 2, 1, 1]);
  expect(getBinRange(bins, 0, 0)).toEqual([0, 1]);
  expect(getBinRange(bins, 1, 1)).toEqual([2, 2]);
  expect(getBinRange(bins, 3, 1)).toEqual([2, 8]);
  expect(getBinRange(bins, 1, 3)).toEqual([2, 8]);
  const sparse = getDistributionBins([-2, 2], 4);
  expect(getBinRange(sparse, 1, 2)).toBeNull();
  expect(getBinRange(sparse, 1, 3)).toEqual([2, 2]);
});

test('integer histogram edges place boundary observations in the upper bin and brush', () => {
  const values = Array.from({length: 109}, (_, value) => value);
  const bins = getDistributionBins(values, 24);
  expect(getClassBreaks(values, 24, 'equal')[13]).toBe(63);
  expect(bins[13]).toMatchObject({upper: 63, count: 4});
  expect(bins[14]).toMatchObject({lower: 63, count: 5});
  expect(getBinRange(bins, 13, 13)).toEqual([59, 62]);
  expect(getBinRange(bins, 14, 14)).toEqual([63, 67]);
});

test.each([
  {values: [-0.1, 0.1, 0.4], category: 2, precedingCount: 0},
  {values: [-0.3, 0, 1.2], category: 1, precedingCount: 1}
])('histogram bins and map classes agree at ordinary decimal boundaries ($values)', ({
  values,
  category,
  precedingCount
}) => {
  const bins = getDistributionBins(values, 5);
  expect(bins[category - 1]).toMatchObject({upper: values[1], count: precedingCount});
  expect(bins[category]).toMatchObject({lower: values[1], count: 1});
  expect(getBinRange(bins, category, category)).toEqual([values[1], values[1]]);
  expect(classifyMapValues(values, 'equal', 5).categories).toEqual([0, category, 4]);
});

function renderChart(props: Partial<DistributionChartProps> = {}) {
  return renderToStaticMarkup(
    createElement(DistributionChart, {
      values: [0, 1, 2, 4, NaN],
      bins: 2,
      range: [2, 2],
      onRangeChange: () => {},
      label: 'Rainfall',
      colors: ['red', 'green', 'blue'],
      breaks: [1, 3],
      ...props
    })
  );
}

test('chart labels bins, exposes selection and colors threshold midpoints in the upper class', () => {
  const markup = renderChart();
  expect(markup).toContain('aria-label="Rainfall"');
  expect(markup).toContain('aria-label="0 to under 2: 2 values" aria-pressed="false"');
  expect(markup).toContain('aria-label="2 to 4: 2 values" aria-pressed="true"');
  expect(markup).toContain('fill="green"');
  expect(markup).toContain('fill="blue"');
  expect(markup).not.toContain('fill="red"');
  expect(markup.match(/tabindex="0"/g)).toHaveLength(1);
  expect(markup).toMatch(/<text[^>]*>4<\/text>/);
});

test('displayed numeric boundaries preserve the exact sides of decimal and large thresholds', () => {
  const decimal = [0, 0.1, 0.2, 0.3, 0.4];
  const decimalBoundary = getClassBreaks(decimal, 4, 'equal')[2];
  expect(decimalBoundary).toBe(0.30000000000000004);
  expect(getDistributionBins(decimal, 4).map(bin => bin.count)).toEqual([1, 1, 2, 1]);
  expect(renderChart({values: decimal, bins: 4})).toContain(
    `aria-label="0.2 to under ${decimalBoundary}: 2 values"`
  );

  const large = [0, 3333, 3334, 10000];
  const largeBoundary = getClassBreaks(large, 3, 'equal')[0];
  expect(largeBoundary).toBeGreaterThan(3333);
  expect(renderChart({values: large, bins: 3})).toContain(
    `aria-label="0 to under ${largeBoundary}: 2 values"`
  );
});

test('constant data has one bin and missing data has no interactive targets', () => {
  const constant = renderChart({values: [2, 2, NaN]});
  expect(constant.match(/role="button"/g)).toHaveLength(1);
  expect(constant).toContain('aria-label="2: 2 values" aria-pressed="true"');
  const empty = renderChart({values: [NaN, Infinity]});
  expect(empty).toContain('No finite values');
  expect(empty).not.toContain('role="button"');
  expect(empty).not.toMatch(/NaN|Infinity/);
});

test('float32 relationships round user breaks and keep computed cuts exact', () => {
  const values = Float32Array.of(0.6, 0.7, 0.8);
  const style = {rows: [0, 1, 2], colors: ['low', 'high'], breaks: [0.7]};
  expect(getRelationshipSeries(values, style).fills).toEqual(['low', 'high', 'high']);
  expect(getRelationshipSeries(values, {...style, breaksAreComputed: true}).fills).toEqual([
    'low',
    'low',
    'high'
  ]);
  expect(getRelationshipSeries(Array.from(values), style).fills).toEqual(['low', 'high', 'high']);
});

test('a restored float32 maximum presses the last histogram bin', () => {
  const values = Float32Array.of(0.5, 0.6, 0.7);
  const range = [0.7, 0.7] as const;
  const markup = renderChart({values, range, bins: 24, breaks: []});
  expect(markup).toMatch(/1 value" aria-pressed="true"/);
  expect(markup.match(/aria-pressed="true"/g)).toHaveLength(1);
  expect(renderChart({values: Array.from(values), range, bins: 24, breaks: []})).toContain(
    'aria-pressed="true"'
  );
});

test('mixed workspace thresholds give identical stored values the same result', () => {
  const packed = Math.fround(0.7);
  const layer = createLayer(
    {
      name: 'Mixed measurements',
      style: {field: 'measurement'},
      features: [0.5, packed, packed].map((value, row) => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [row + 0.5, 0.5]},
        properties: {measurement: value}
      })),
      summary: [
        {
          label: 'grid',
          value: JSON.stringify({
            width: 3,
            height: 1,
            spacing: [1, 1],
            firstCenter: [0.5, 0.5],
            float32Bands: [],
            float32Cells: {measurement: [1]}
          })
        }
      ]
    },
    'measurements'
  );
  const values = layer.columns[0].values;
  const resolveRange = (bounds: readonly [number, number]) => resolveNumericRange(layer, bounds);
  const style = {rows: [0, 1, 2], colors: ['low', 'high'], breaks: [0.7], resolveRange};
  expect(getRelationshipSeries(values, style).fills).toEqual(['low', 'high', 'high']);
  const current = getDistributionSelection(values, [0.7, 0.7], resolveRange);
  const expanded = getDistributionSelection(values, [packed, packed], resolveRange);
  expect(current.bounds).toEqual([0.7, 0.7]);
  expect(isSameDistributionSelection(values, undefined, current, expanded)).toBe(true);
});

test('restoring an internal decimal boundary presses only the occupied bin with its rounded value', () => {
  const markup = renderChart({
    values: [0.5, Math.fround(0.7), 0.71, 0.9],
    range: [0.7, 0.7],
    bins: 24,
    breaks: []
  });
  expect(markup.match(/aria-pressed="true"/g)).toHaveLength(1);
  expect(markup).toMatch(/to under 0\.7: 1 value" aria-pressed="true"/);
  expect(markup).toMatch(/aria-label="0\.7 to under [^"]+: 1 value" aria-pressed="false"/);
});

test('four quartile range comparisons reuse the observation index across updates', () => {
  const packed = Math.fround(0.7);
  const observations = Array<number>(65536).fill(packed);
  let observationReads = 0;
  const values = new Proxy(observations, {
    get(array, property, receiver) {
      if (typeof property === 'string' && /^\d+$/.test(property)) observationReads++;
      return Reflect.get(array, property, receiver);
    }
  });
  const observed = {bounds: [packed, packed]} as const;
  const decimal = {bounds: [0.7, 0.7]} as const;
  expect(isSameDistributionSelection(values, undefined, decimal, observed)).toBe(true);
  expect(observationReads).toBe(observations.length);
  observationReads = 0;
  for (const range of [decimal, {bounds: [0, 0.7]} as const]) {
    for (let quartile = 0; quartile < 4; quartile++) {
      expect(isSameDistributionSelection(values, undefined, range, observed)).toBe(true);
    }
  }
  expect(isSameDistributionSelection(values, undefined, {...decimal, exact: true}, observed)).toBe(
    false
  );
  expect(observationReads).toBe(0);
});
