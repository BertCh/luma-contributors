// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {getRelationship} from '../src/charts/relationship';
import {summarizeRelationship} from '../src/statistics/relationship';

test('finite pairs retain original row indices and alone determine both domains', () => {
  const xValues = new Float64Array([NaN, 10, -200, 15, 20, 1000]);
  const result = getRelationship(xValues, [200, 6, Infinity, 4, 2]);
  expect(result.points).toEqual([
    {index: 1, horizontal: 0, vertical: 1},
    {index: 3, horizontal: 0.5, vertical: 0.5},
    {index: 4, horizontal: 1, vertical: 0}
  ]);
  expect(result.fit).toEqual({correlation: -1, start: 1, end: 0});
});

test('Pearson correlation and fitted endpoints are distinct from the slope', () => {
  const {fit} = getRelationship([0, 1, 2], [10, 10, 20]);
  expect(fit?.correlation).toBeCloseTo(Math.sqrt(3) / 2);
  expect(fit?.start).toBeCloseTo(-1 / 6);
  expect(fit?.end).toBeCloseTo(5 / 6);
});

test('the intercept preserves the residual of an exact line across a wide domain', () => {
  const predictors = [0, 1e16, 1e16 + 2];
  expect(
    summarizeRelationship(
      predictors,
      predictors.map(value => value + 4)
    )
  ).toMatchObject({
    slope: 1,
    intercept: 4
  });
});

test('the intercept retains a fitted product residual for an exact line with non-unit slope', () => {
  const predictors = [0, 4503599627370498, 4503599627370506];
  const responses = [2, 22517998136852492, 22517998136852532];
  expect(summarizeRelationship(predictors, responses)).toMatchObject({slope: 5, intercept: 2});
});

test('constant axes center the points and undefined correlations have no fit', () => {
  expect(getRelationship([NaN], [1]).points).toEqual([]);
  expect(getRelationship([3], [4]).fit).toBeNull();
  const result = getRelationship([3, 3], [1, 2]);
  expect(result.fit).toBeNull();
  expect(result.points.map(point => point.horizontal)).toEqual([0.5, 0.5]);
  expect(result.horizontalAxis.ticks).toEqual([{position: 0.5, label: '3'}]);
  expect(getRelationship([1, 2], [4, 4]).fit).toBeNull();
});

test('large offsets and overflowing spans retain finite positions and distinct ticks', () => {
  const result = getRelationship([1e12, 1e12 + 1, 1e12 + 2], [-1e308, 0, 1e308]);
  expect(result.points[1]).toEqual({index: 1, horizontal: 0.5, vertical: 0.5});
  expect(result.fit?.correlation).toBeCloseTo(1);
  expect(result.horizontalAxis.origin).toBe(1e12);
  const labels = result.horizontalAxis.ticks.map(tick => tick.label);
  expect(new Set(labels).size).toBe(labels.length);
});
