// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core/api';
import {expect, test} from 'vitest';
import {rememberBrushMask, validateProfileRows} from '../src/inspection/brush-mask';
import {packProfileValues, summarizeProfileBoxPlot} from '../src/inspection/use-inspection';
import {summarizeBoxPlot} from '../src/statistics/descriptive';

test('inspector keeps small populations and lossy or extreme observations on the host', () => {
  expect(packProfileValues([1, 2, 3])).toBeUndefined();
  const values = Float64Array.from({length: 65536}, (_, row) => row);
  values[2] = Infinity;
  const packed = packProfileValues(values)!;
  expect(packed).toBeInstanceOf(Float32Array);
  expect(packed[2]).toBeNaN();
  expect(packed[65535]).toBe(65535);
  for (const value of [1 + Number.EPSILON, 2 ** -60, 2 ** 64]) {
    values[1] = value;
    expect(packProfileValues(values)).toBeUndefined();
  }
});

test('GPU quartile brackets reproduce exact host fence decisions in both tails', () => {
  const small = 2 ** -20;
  const large = 2 ** 38;
  const positive = [
    ...Array<number>(32768).fill(small),
    ...Array<number>(32767).fill(large),
    2.5 * large
  ];
  for (const sign of [1, -1]) {
    const values = positive.map(value => value * sign);
    const host = summarizeBoxPlot(values);
    const bracket = (value: number, quarters: number) => ({lower: value, higher: value, quarters});
    const quartileBrackets =
      sign === 1
        ? ([bracket(small, 3), bracket(large, 1)] as const)
        : ([bracket(-large, 3), bracket(-small, 1)] as const);
    const summary = summarizeProfileBoxPlot(values, {...host, quartileBrackets});
    expect(summary).toMatchObject({
      lowerWhisker: host.lowerWhisker,
      upperWhisker: host.upperWhisker,
      lowerOutlierCount: host.lowerOutlierCount,
      upperOutlierCount: host.upperOutlierCount,
      lowerOutliers: host.lowerOutliers,
      upperOutliers: host.upperOutliers,
      interquartileRange: host.interquartileRange
    });
  }
});

test('column changes reuse ingested selections and brush-produced row IDs skip validation', () => {
  let traversals = 0;
  function rows(values: number[]) {
    return new Proxy(values, {
      get(target, property, receiver) {
        if (property === Symbol.iterator) traversals++;
        return Reflect.get(target, property, receiver);
      }
    });
  }
  const first = rows([0, 2]);
  validateProfileRows(first, 3);
  validateProfileRows(first, 3);
  expect(traversals).toBe(1);
  for (const values of [
    [1, 2],
    [0, 2]
  ]) {
    const selection = rows(values);
    rememberBrushMask(selection, [3, 4, 5], {
      mask: {byteLength: 12} as Buffer,
      isCurrent: () => true,
      retain: () => () => {}
    });
    validateProfileRows(selection, 3);
  }
  expect(traversals).toBe(1);
  expect(() => validateProfileRows(first, 2)).toThrow(/distinct indices/);
  expect(() => validateProfileRows([1, 1], 3)).toThrow(/distinct indices/);
});
