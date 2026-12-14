// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {beforeAll, expect, test} from 'vitest';
import {processingTools, runTool} from '../src/workspace/processing/registry';
import {getToolDefaults} from '../src/workspace/processing/parameters';
import type {ToolInput, ToolValues} from '../src/workspace/processing/types';
import {createLayer} from '../src/workspace/session';

const TIMEOUT_MILLISECONDS = 60_000;
let device: Device;

beforeAll(async () => {
  const available = await getWebGPUTestDevice();
  if (!available) throw new Error('Reachability and cloud engine parity requires WebGPU.');
  device = available;
}, TIMEOUT_MILLISECONDS);

async function compareEngines(id: string, input: ToolInput, overrides: ToolValues) {
  const tool = processingTools.find(candidate => candidate.id === id);
  if (!tool?.engines?.CPU || !tool.engines.WebGPU)
    throw new Error('Expected both engines for ' + id);
  const values = getToolDefaults(tool, input, overrides);
  const signal = new AbortController().signal;
  const cpu = await runTool(tool, {...input, engine: 'CPU', values, signal});
  const gpu = await runTool(tool, {...input, engine: 'WebGPU', values, signal, device});
  expect(cpu.summary?.[0]).toEqual({label: 'Engine', value: 'CPU'});
  expect(gpu.summary?.[0]).toEqual({label: 'Engine', value: 'WebGPU'});
  expect(cpu.summary?.slice(1)).toEqual(gpu.summary?.slice(1));
  expect(cpu.name).toBe(gpu.name);
  expect(cpu.style).toEqual(gpu.style);
  expect(cpu.features).toEqual(gpu.features);
  expect(device.isLost).toBe(false);
  return {cpu, gpu};
}

test(
  'reachability worker and WebGPU agree at an inclusive decimal budget',
  async () => {
    const layer = createLayer(
      {
        name: 'Streets',
        features: [
          [-0.001, 0],
          [0, 0.002],
          [0.002, 0.003],
          [1, 1.001]
        ].map(([west, east]) => ({
          type: 'Feature',
          geometry: {
            type: 'LineString',
            coordinates: [
              [west, 0],
              [east, 0]
            ]
          },
          properties: {Minutes: 0.2, OneWay: 1}
        }))
      },
      'streets'
    );
    const facilities = createLayer(
      {
        name: 'Start',
        features: [
          {type: 'Feature', geometry: {type: 'Point', coordinates: [0.001, 0]}, properties: {}}
        ]
      },
      'start'
    );
    const {cpu, gpu} = await compareEngines(
      'network-reachability',
      {layer, layers: [layer, facilities], kind: layer.kind, rows: [0, 1, 2, 3]},
      {
        facilities: facilities.id,
        cost: 'field',
        minutes: 'Minutes',
        oneWay: 'OneWay',
        snap: 1,
        budget: 0.1
      }
    );
    expect(cpu.features.map(({properties}) => properties['travelMinutes'])).toEqual([
      null,
      null,
      Math.fround(0.1),
      Math.fround(0.3),
      null,
      null,
      0
    ]);
    expect(cpu.features.map(({properties}) => properties['withinBudget'])).toEqual([
      false,
      false,
      true,
      false,
      false,
      false,
      true
    ]);
    expect(cpu.summary).toContainEqual({label: 'float32Fields', value: '["travelMinutes"]'});
    expect(cpu.source).toContain('CPU · Start row 1');
    expect(gpu.source).toContain('WebGPU · Start row 1');
  },
  TIMEOUT_MILLISECONDS
);

test.each(['cloud-surfaces', 'cloud-heights'])(
  '%s worker and WebGPU agree on filtered classified returns',
  async id => {
    const layer = createLayer(
      {
        name: 'Survey',
        summary: [{label: 'float32Fields', value: '["Estimate"]'}],
        features: [
          [0, 0, 0, 2],
          [0, 0, 6, 5],
          [0, 0.001, -3, 2],
          [0.001, 0.001, 5, 5],
          [0.001, 0, -10, 2]
        ].map(([longitude, latitude, elevation, classification], row) => ({
          type: 'Feature',
          id: row,
          geometry: {type: 'Point', coordinates: [longitude, latitude, elevation]},
          properties: {Classification: classification, Estimate: Math.fround(0.1)}
        }))
      },
      'survey'
    );
    const {cpu, gpu} = await compareEngines(
      id,
      {layer, layers: [layer], kind: layer.kind, rows: [3, 2, 1, 0]},
      {meters: 100, classification: 'Classification'}
    );
    expect(cpu.source).toBe(gpu.source);
    if (id === 'cloud-surfaces') {
      const grid = cpu.summary?.find(({label}) => label === 'grid')?.value;
      expect(JSON.parse(String(grid))).toMatchObject({
        width: 2,
        height: 2,
        float32Bands: ['canopy', 'surface', 'terrain']
      });
    } else {
      expect(cpu.summary).toContainEqual({
        label: 'float32Fields',
        value: '["Estimate","heightMeters"]'
      });
    }
  },
  TIMEOUT_MILLISECONDS
);
