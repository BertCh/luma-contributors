// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {getDragBounds, getMoranBrushBounds, type MoranBrush} from '../src/charts/brush';

test('brush points use the scatterplot padding, invert lag and accept reverse drags', () => {
  // Interior dimensions are 300 × 120, in CSS pixels regardless of display scaling.
  expect(getDragBounds(312, 132, 56, 26, 206, 86)).toEqual([-2, -1, 1, 2]);
  expect(getDragBounds(312, 132, 206, 86, 56, 26)).toEqual([-2, -1, 1, 2]);
  expect(getDragBounds(312, 132, -90, -200, 410, 210)).toEqual(getMoranBrushBounds(null));
  expect(getDragBounds(312, 132, 100, 30, 102, 31)).toBeNull();
  expect(getDragBounds(312, 132, 100, 30, 100, 103)).toBeNull();
  expect(getDragBounds(312, 132, 310, 20, 402, 97)).toBeNull();
  expect(getDragBounds(0, 0, 0, 0, 80, 80)).toBeNull();
});

test('linked views use finite ordered bounds within the chart extent', () => {
  const bounds = [-2, -1, 1, 2] as const;
  expect(getMoranBrushBounds(bounds)).toBe(bounds);
  expect(getMoranBrushBounds()).toEqual([-3, -3, 3, 3]);
  expect(() => getMoranBrushBounds([0, 2, 1, -1])).toThrow(RangeError);
  expect(() => getMoranBrushBounds([-4, 0, 1, 2])).toThrow(RangeError);
  expect(() => getMoranBrushBounds([0, 0, Number.NaN, 2])).toThrow(RangeError);
});

test('rejects an omitted brush coordinate even when the sparse array has four slots', () => {
  const sparse = Array(4);
  sparse[1] = -1;
  sparse[2] = 2;
  sparse[3] = 3;
  expect(() => getMoranBrushBounds(sparse as unknown as MoranBrush)).toThrow(RangeError);
});
