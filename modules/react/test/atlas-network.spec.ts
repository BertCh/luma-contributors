// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test, vi} from 'vitest';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {createLayer} from '../src/workspace/session';
import {getToolDefaults, processingTools, runTool} from '../src/workspace/processing/registry';
import type {ToolEngine, ToolValues} from '../src/workspace/processing/types';

function points(name: string, nodes: number[]) {
  return createLayer(
    {
      name,
      features: nodes.map((node, row) => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [node, 0]},
        properties: {name: name + row, people: (row + 1) * 10}
      }))
    },
    name
  );
}

// Two parallel one-way links, one two-way link, a disconnected street and repeated targets.
const layer = createLayer(
  {
    name: 'Streets',
    features: [0, 1, 1, 2, 4].map(node => ({
      type: 'Feature',
      geometry: {
        type: 'LineString',
        coordinates: [
          [node, 0],
          [node + 1, 0]
        ]
      },
      properties: {oneWay: Number(node !== 2), minutes: 1, closed: Number(node === 1)}
    }))
  },
  'streets'
);
const layers = [layer, points('Service', [0, 3]), points('Demand', [1, 2, 4, 2])];
const input = {layer, layers, kind: layer.kind, rows: [0, 1, 2, 3, 4]};

async function run(task: string, engine: ToolEngine, overrides: ToolValues = {}) {
  const tool = processingTools.find(item => item.id === 'network-' + task)!;
  const values = getToolDefaults(tool, input, {
    cost: 'field',
    minutes: 'minutes',
    weight: 'people',
    opportunities: 'people',
    budget: 2,
    bands: '1, 2',
    destination: 2,
    ...overrides
  });
  const run = {...input, engine, values, signal: new AbortController().signal};
  if (engine === 'CPU') return tool.engines!.CPU!.run(run);
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Street analysis requires WebGPU.');
  const submit = vi.spyOn(device, 'submit');
  try {
    const result = await runTool(tool, {...run, device});
    expect(submit).toHaveBeenCalled();
    expect(device.isLost).toBe(false);
    return result;
  } finally {
    submit.mockRestore();
  }
}

test.each([
  'junctions',
  'route',
  'nearest',
  'bands',
  'catchment',
  'disruption'
])('Atlas WebGPU network %s agrees with CPU on directed trips and disconnected targets', async task => {
  const expected = await run(task, 'CPU');
  const actual = await run(task, 'WebGPU');
  expect(actual.summary).toContainEqual({label: 'Engine', value: 'WebGPU'});
  expect(actual.features).toEqual(expected.features);
  expect(actual.table).toEqual(expected.table);
  if (task === 'junctions')
    expect(actual.features[1].properties).toMatchObject({degree: 2, incoming: 1, outgoing: 2});
  if (task === 'disruption')
    expect(actual.features[0].properties).toMatchObject({
      cutOff: true,
      travelMinutes: 2,
      afterMinutes: null,
      accessLost: 20
    });
}, 60000);

test('Atlas WebGPU routing rejects a forbidden direction and compares inclusive float32 budgets', async () => {
  await expect(run('route', 'WebGPU', {origin: 2, destination: 1})).rejects.toThrow(
    /No directed route/
  );
  const below = await run('catchment', 'WebGPU', {budget: 1 - 2 ** -24});
  expect(below.features[1].properties).toMatchObject({pointsReached: 0, reachableDemand: 0});
  const rounded = await run('catchment', 'WebGPU', {budget: 1 - Number.EPSILON});
  expect(rounded.features[1].properties).toMatchObject({pointsReached: 2, reachableDemand: 60});
  const inclusive = await run('catchment', 'WebGPU', {budget: 1});
  expect(inclusive.features[1].properties).toMatchObject({pointsReached: 2, reachableDemand: 60});
}, 60000);
