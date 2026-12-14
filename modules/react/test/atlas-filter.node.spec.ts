// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import type {Device} from '@luma.gl/core/api';
import {createMapRangeSession} from '../src/workspace/gpu-filter';
import {mapRangeBounds, packMapRangeValues} from '../src/workspace/gpu-filter-values';
import {processingTools, runTool} from '../src/workspace/processing/registry';
import {createLayer} from '../src/workspace/session';

test('withdrawing during range imports prevents graph creation', async () => {
  const device = {
    type: 'webgpu',
    isLost: false,
    limits: {maxBufferSize: 1024, maxStorageBufferBindingSize: 1024}
  } as Device;
  const controller = new AbortController();
  const opening = createMapRangeSession(device, {values: [1]}, controller.signal);
  const reason = new Error('Withdrawn during setup');
  controller.abort(reason);
  await expect(opening).rejects.toBe(reason);
});

test('crossfilter rectangles preserve JS comparison boundaries across signs and adjacent doubles', () => {
  const endpoints = [
    -Number.MAX_VALUE,
    -1.0000000000000002,
    -1,
    -Number.MIN_VALUE,
    -0,
    0,
    Number.MIN_VALUE,
    0.1,
    0.10000000000000002,
    1,
    1.0000000000000002,
    1.0000009536743164,
    1735689600000,
    1735689600001,
    Number.MAX_VALUE
  ];
  const values = [...endpoints, NaN, Infinity, -Infinity];
  const {upper, lower} = packMapRangeValues(values);
  for (const minimum of endpoints) {
    for (const maximum of endpoints) {
      if (minimum > maximum) continue;
      for (const excludeMinimum of [true, false]) {
        for (const excludeMaximum of [true, false]) {
          const rectangles = mapRangeBounds({
            minimum,
            maximum,
            excludeMinimum,
            excludeMaximum,
            exact: true
          });
          const selected = values.filter((_, index) =>
            rectangles.some(
              ([left, bottom, right, top]) =>
                upper[index] >= left &&
                upper[index] <= right &&
                lower[index] >= bottom &&
                lower[index] <= top
            )
          );
          expect(selected).toEqual(
            values.filter(
              value =>
                (excludeMinimum ? value > minimum : value >= minimum) &&
                (excludeMaximum ? value < maximum : value <= maximum)
            )
          );
        }
      }
    }
  }
  expect(() => mapRangeBounds({minimum: 3, maximum: 2})).toThrow(/ordered/);
  expect(() => mapRangeBounds({maximum: Infinity})).toThrow(/finite/);
});

test('text and presence filters use CPU without trying to initialize a device', async () => {
  const layer = createLayer(
    {
      name: 'Stations',
      features: ['A', 'B', null].map((code, index) => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [index, 0]},
        properties: {code}
      }))
    },
    'sites'
  );
  const tool = processingTools.find(item => item.id === 'filter')!;
  for (const operator of ['equals', 'missing']) {
    const input = {
      layer,
      layers: [layer],
      rows: [2, 1, 0],
      kind: layer.kind,
      signal: new AbortController().signal,
      values: {operator, field: 'code', value: 'a'}
    };
    const result = await runTool(tool, input);
    expect(result.features).toEqual([layer.features[operator === 'equals' ? 0 : 2]]);
    expect(result.summary).toContainEqual({label: 'Engine', value: 'CPU'});
    await expect(runTool(tool, {...input, engine: 'WebGPU'})).rejects.toThrow(/support/);
  }
});
