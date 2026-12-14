// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, test, vi} from 'vitest';
import {createLayer, type MapLayer} from '../src/workspace/session';
import {processingTools, runTool} from '../src/workspace/processing/registry';
import {gridPolygon} from '../src/workspace/processing/raster-grid';
import type {ToolValues} from '../src/workspace/processing/types';

async function compareColumn(
  id: string,
  layer: MapLayer,
  rows: number[],
  options: ToolValues = {}
) {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Column analysis requires WebGPU.');
  const tool = processingTools.find(item => item.id === id)!;
  const input = {
    layer,
    layers: [layer],
    rows,
    kind: layer.kind,
    values: {field: 'value', ...options},
    signal: new AbortController().signal
  };
  const reference = await tool.engines!.CPU!.run({...input, engine: 'CPU'});
  const submit = vi.spyOn(device, 'submit');
  try {
    const result = await runTool(tool, {...input, device, engine: 'WebGPU'});
    expect(submit).toHaveBeenCalled();
    expect(device.isLost).toBe(false);
    expect(result.name).toEqual(reference.name);
    expect(result.style).toEqual(reference.style);
    expect(result.features).toHaveLength(rows.length);
    expect(result.spatialWeights?.offsets).toEqual(reference.spatialWeights?.offsets);
    const values = result.features.map((feature, index) => {
      expect(feature.geometry).toEqual(reference.features[index].geometry);
      const expected = reference.features[index].properties[reference.name];
      const actual = feature.properties[reference.name];
      if (expected === null || id === 'rank') expect(actual).toEqual(expected);
      else expect(actual).toBeCloseTo(Number(expected), 5);
      return actual;
    });
    return values;
  } finally {
    submit.mockRestore();
  }
}

function pointLayer(values: (number | null)[]) {
  return createLayer(
    {
      name: 'Observations',
      features: values.map((value, index) => ({
        type: 'Feature' as const,
        geometry: {type: 'Point' as const, coordinates: [index / 100, 1]},
        properties: {value}
      }))
    },
    'observations'
  );
}

test('WebGPU ranks exact double keys, midranks ties and restores filtered row order', async () => {
  const layer = pointLayer([1, -1, 1 + Number.EPSILON, -0, 0, null, -1, 100]);
  expect(await compareColumn('rank', layer, [2, 0, 3, 4, 6, 5, 1])).toEqual([
    6,
    5,
    3.5,
    3.5,
    1.5,
    null,
    1.5
  ]);
  const repeated = Array.from({length: 509}, (_, index) => (index % 7) - 3);
  await compareColumn(
    'rank',
    pointLayer(repeated),
    repeated.map((_, index) => index)
  );
}, 60000);

test('WebGPU standardizes finite rows at offsets where float32 input would lose variation', async () => {
  const origin = 1e12;
  const layer = pointLayer([origin, origin + 1, origin + 2, null, -100]);
  const values = await compareColumn('standardize', layer, [3, 2, 0, 1]);
  expect(values[0]).toBeNull();
  expect(values[1]).toBeCloseTo(Math.sqrt(1.5), 5);
}, 60000);

test('WebGPU builds distance and exact-order neighborhoods before reducing valid pairs', async () => {
  const layer = createLayer(
    {
      name: 'Strip',
      features: [1, 0, -1, null, 3, 5, -10, 9].map((value, index) => ({
        type: 'Feature' as const,
        geometry: gridPolygon([0, 0, 8, 1], 8, 1, index),
        properties: {value}
      }))
    },
    'strip'
  );
  const rows = [0, 1, 2, 3, 4, 5, 7];
  const expected = [0, 0, 0, null, 5, 3, null];
  expect(await compareColumn('lag', layer, rows, {meters: 120000})).toEqual(expected);
  expect(
    await compareColumn('contiguity-lag', layer, rows, {
      criterion: 'rook',
      order: 1
    })
  ).toEqual(expected);
  expect(
    await compareColumn('contiguity-lag', layer, rows, {
      criterion: 'queen',
      order: 2
    })
  ).toEqual([-1, null, 2, null, -1, null, null]);
}, 120000);
