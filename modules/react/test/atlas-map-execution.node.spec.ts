// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {runMapOperation} from '../src/workspace/map-execution';
import {runMapRecipe} from '../src/workspace/recipe';
import {createLayer} from '../src/workspace/session';

const layer = createLayer(
  {
    name: 'Sites',
    features: [3, '9007199254740993', 8, null].map((score, row) => ({
      type: 'Feature',
      geometry: {type: 'Point', coordinates: [row, 0]},
      properties: {score}
    }))
  },
  'sites'
);

test('map recipes keep numeric validity, duplicate rows and host error messages', async () => {
  const step = {type: 'filter' as const, field: 'score', operator: 'atLeast' as const, value: 3};
  const result = await runMapRecipe(layer, {name: 'Keep', steps: [step]}, [2, 1, 0, 3, 2], {
    engine: 'CPU'
  });
  expect(result.dataset.features.map(feature => feature.properties['score'])).toEqual([8, 3, 8]);
  expect(result.trace).toMatchObject([{step: 1, engine: 'CPU', input: 5, output: 3}]);
  await expect(runMapOperation(layer, step, [1, 3])).rejects.toThrow(/No matches/);
  await expect(runMapOperation(layer, {...step, field: 'missing'})).rejects.toThrow(
    /Unknown numeric field/
  );
  await expect(runMapOperation(layer, step, [4])).rejects.toThrow(/Unknown row/);
});

test('map expressions keep host-only operations local unless WebGPU is required', async () => {
  const operation = {
    type: 'calculate' as const,
    field: 'doubled',
    expression: {operator: 'multiply' as const, left: {field: 'score'}, right: 2}
  };
  const dataset = await runMapOperation(layer, operation, [2, 0]);
  expect(dataset.features.map(feature => feature.properties['doubled'])).toEqual([16, 6]);
  expect(dataset.summary).toContainEqual({label: 'Engine', value: 'CPU'});
  await expect(runMapOperation(layer, operation, undefined, {engine: 'WebGPU'})).rejects.toThrow(
    /WebGPU/
  );
  const controller = new AbortController();
  controller.abort();
  await expect(
    runMapOperation(layer, operation, undefined, {signal: controller.signal})
  ).rejects.toMatchObject({name: 'AbortError'});
});

test('a distinct target sharing a layer ID cannot silently become a self query', async () => {
  const target = createLayer({name: 'Other', features: [layer.features[0]]}, layer.id);
  const operation = {type: 'nearest' as const, target};
  const dataset = await runMapOperation(layer, operation, [0]);
  expect(dataset.features[0].properties).toMatchObject({nearestIndex: 0, nearestMeters: 0});
  await expect(runMapOperation(layer, operation, [0], {engine: 'WebGPU'})).rejects.toThrow(
    /WebGPU/
  );
});

test('the public CPU filter rounds thresholds for float32 output fields', async () => {
  const scores = createLayer(
    {
      name: 'Calculated scores',
      summary: [{label: 'float32Fields', value: '["score"]'}],
      features: [0.7, 0.1, 0.05].map((value, row) => ({
        ...layer.features[row],
        properties: {score: Math.fround(value)}
      }))
    },
    'scores'
  );
  for (const engine of ['CPU', undefined] as const) {
    const [atLeast, atMost] = await Promise.all([
      runMapOperation(
        scores,
        {type: 'filter', field: 'score', operator: 'atLeast', value: 0.7},
        undefined,
        {engine}
      ),
      runMapOperation(
        scores,
        {type: 'filter', field: 'score', operator: 'atMost', value: 0.1},
        [2, 1, 1, 0],
        {engine}
      )
    ]);
    expect(atLeast.features).toEqual([scores.features[0]]);
    expect(atMost.features).toEqual([scores.features[2], scores.features[1], scores.features[1]]);
    expect(atLeast.summary).toContainEqual({label: 'Engine', value: 'CPU'});
  }
});
