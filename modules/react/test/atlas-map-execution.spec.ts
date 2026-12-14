// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, test, vi} from 'vitest';
import {runMapOperation} from '../src/workspace/map-execution';
import {runMapRecipe, type MapRecipe} from '../src/workspace/recipe';
import {createLayer} from '../src/workspace/session';

const layer = createLayer(
  {
    name: 'Sites',
    features: [3, '9007199254740993', 3.000000001, 5, null].map((score, row) => ({
      type: 'Feature',
      geometry: {type: 'Point', coordinates: [row, 0]},
      properties: {score}
    }))
  },
  'sites'
);

test('map recipes keep the rounded threshold tie, then use GPU ranks as standardization input', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Map recipes require WebGPU.');
  const recipe: MapRecipe = {
    name: 'Selected scores',
    steps: [
      {type: 'filter', field: 'score', operator: 'atLeast', value: 3.000000001},
      {type: 'rank', field: 'score'},
      {type: 'standardize', field: 'Rank · score'}
    ]
  };
  const submit = vi.spyOn(device, 'submit');
  try {
    const result = await runMapRecipe(layer, recipe, [3, 2, 1, 0, 4], {device});
    expect(submit).toHaveBeenCalled();
    expect(result.trace.map(entry => entry.engine)).toEqual(['WebGPU', 'WebGPU', 'WebGPU']);
    expect(result.preview.summary).toContainEqual({label: 'Input', value: 'GPU rank buffer'});
    expect(result.dataset.features.map(item => item.properties['Rank · score'])).toEqual([3, 2, 1]);
    const scores = result.dataset.features.map(item => item.properties['Z-score · Rank · score']);
    expect(scores[0]).toBeCloseTo(Math.sqrt(1.5), 5);
    expect(scores[1]).toBeCloseTo(0, 5);
    expect(scores[2]).toBeCloseTo(-Math.sqrt(1.5), 5);
    submit.mockClear();
    const host = await runMapRecipe(layer, recipe, [3, 2, 1, 0, 4], {device, engine: 'CPU'});
    expect(host.dataset.features.map(item => item.properties['Rank · score'])).toEqual([3, 2, 1]);
    expect(submit).not.toHaveBeenCalled();
  } finally {
    submit.mockRestore();
  }
}, 60000);

test('quick nearest uses the borrowed device and reports completion in source rows', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Quick map operations require WebGPU.');
  const onProgress = vi.fn();
  const result = await runMapOperation(layer, {type: 'nearest', target: layer}, [3, 0, 2], {
    device,
    onProgress,
    engine: 'WebGPU'
  });
  expect(result.summary).toContainEqual({label: 'Engine', value: 'WebGPU'});
  expect(result.features.map(item => item.properties['nearestIndex'])).toEqual([2, 2, 3]);
  expect(onProgress).toHaveBeenLastCalledWith(3, 3);
  expect(device.isLost).toBe(false);
}, 60000);

test('the same calculated decimal column filters inclusively on CPU and WebGPU', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Quick map operations require WebGPU.');
  const input = createLayer(
    {
      name: 'Operands',
      features: [7, 8, 6].map((numerator, row) => ({
        ...layer.features[row],
        properties: {numerator, denominator: 10}
      }))
    },
    'operands'
  );
  const calculated = await runMapOperation(
    input,
    {
      type: 'calculate',
      field: 'ratio',
      expression: {operator: 'divide', left: {field: 'numerator'}, right: {field: 'denominator'}}
    },
    undefined,
    {device, engine: 'WebGPU'}
  );
  const scores = createLayer(calculated, 'ratios');
  expect(scores.features[0].properties['ratio']).toBe(Math.fround(0.7));
  const operation = {type: 'filter', field: 'ratio', operator: 'atLeast', value: 0.7} as const;
  for (const engine of ['CPU', 'WebGPU'] as const) {
    const result = await runMapOperation(scores, operation, [1, 2, 0, 0], {engine, device});
    expect(result.features).toEqual([scores.features[1], scores.features[0], scores.features[0]]);
    expect(result.summary).toContainEqual({label: 'Engine', value: engine});
  }
}, 60000);
