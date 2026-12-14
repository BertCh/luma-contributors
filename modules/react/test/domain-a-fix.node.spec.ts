// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {dataframePipeline, type DataframeInput} from '../src/dataframe';
import {packDataframeTimeWindow} from '../src/dataframe/session';

it('keeps sparse histogram domains in column order', () => {
  const bounds = [0, 10] as const;
  const second: NonNullable<DataframeInput['domains']> = [, bounds];
  const first: NonNullable<DataframeInput['domains']> = [bounds, ,];
  const key = (domains: DataframeInput['domains']) =>
    dataframePipeline.inputKey!({columns: [], domains});

  expect(key(second)).toEqual(key([undefined, bounds]));
  expect(key(first)).toEqual(key([bounds, undefined]));
  expect(key(first)).not.toEqual(key(second));
});

it('packs decimal bounds inward for inclusive float32 timestamp comparisons', () => {
  const packed = packDataframeTimeWindow([0.7, 12.1]);
  expect([...packed]).toEqual([0.7000000476837158, 0, 12.09999942779541, 0, 0, 0, 0, 0]);
  expect([...packDataframeTimeWindow([-12.1, -0.7])].slice(0, 4)).toEqual([
    -12.09999942779541, 0, -0.7000000476837158, 0
  ]);
  expect([...packDataframeTimeWindow([1.25, 1.25])].slice(0, 4)).toEqual([1.25, 0, 1.25, 0]);
  expect([...packDataframeTimeWindow([0.1, 0.1])].slice(0, 4)).toEqual([1, 0, 0, 0]);
  expect([...packDataframeTimeWindow([2, 1])].slice(0, 4)).toEqual([1, 0, 0, 0]);
  expect([...packDataframeTimeWindow([Number.MIN_VALUE, 2 ** -149])].slice(0, 4)).toEqual([
    2 ** -149,
    0,
    2 ** -149,
    0
  ]);
  expect([...packDataframeTimeWindow([-(2 ** -149), -Number.MIN_VALUE])].slice(0, 4)).toEqual([
    -(2 ** -149),
    0,
    -(2 ** -149),
    0
  ]);
  expect(() => packDataframeTimeWindow([0, Infinity])).toThrow('finite float32');
});
