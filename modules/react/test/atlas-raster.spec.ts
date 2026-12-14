// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import type {MapFeature} from '../src/map/features';
import {createLayer} from '../src/workspace/session';
import {gridPolygon} from '../src/workspace/processing/raster-grid';
import {getToolDefaults, processingTools, runTool} from '../src/workspace/processing/registry';
import type {ToolInput, ToolValues} from '../src/workspace/processing/types';
import {emptyWorkflow, runWorkflow} from '../src/workspace/processing/workflow-model';

function gridInput(samples: (number | null)[], rows = samples.map((_, index) => index)) {
  const features = samples.map(
    (value, index): MapFeature => ({
      type: 'Feature',
      geometry: gridPolygon([0, 0, 3, 3], 3, 3, index),
      properties: {value, previous: index === 7 ? null : 4, baseline: 4}
    })
  );
  const layer = createLayer({name: 'Surface', features}, 'surface');
  const zones = createLayer(
    {
      name: 'Zones',
      features: [
        {
          type: 'Feature',
          geometry: gridPolygon([0, 0, 3, 3], 1, 1, 0),
          properties: {}
        }
      ]
    },
    'zones'
  );
  return {layer, layers: [layer, zones], rows, kind: layer.kind};
}

async function compareEngines(id: string, input: ToolInput, overrides: ToolValues) {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Atlas raster analysis requires WebGPU.');
  const tool = processingTools.find(item => item.id === id)!;
  const values = getToolDefaults(tool, input, {field: 'value', ...overrides});
  const run = {...input, values, signal: new AbortController().signal};
  const cpu = await tool.engines!.CPU!.run({...run, engine: 'CPU'});
  const result = await runTool(tool, {...run, engine: 'WebGPU', device});
  expect(result.summary).toContainEqual({label: 'Engine', value: 'WebGPU'});
  expect(result.style).toEqual(cpu.style);
  expect(result.features).toHaveLength(cpu.features.length);
  for (const [index, feature] of cpu.features.entries()) {
    const actual = result.features[index];
    expect(actual.geometry).toEqual(feature.geometry);
    for (const [key, value] of Object.entries(feature.properties)) {
      if (key === 'Changed km²' && typeof value === 'number') {
        // Zonal areas are accumulated and returned in float32.
        expect(Math.abs(Number(actual.properties[key]) - value)).toBeLessThanOrEqual(
          Math.abs(value) * 2 ** -22
        );
      } else if (typeof value === 'number')
        expect(actual.properties[key], id + ' · ' + key + ' at ' + index).toBeCloseTo(value, 5);
      else expect(actual.properties[key]).toEqual(value);
    }
  }
  return result.features.map(feature => feature.properties);
}

it('clips WebGPU windows, averages even ranks and preserves missing centers for every statistic', async () => {
  const input = gridInput([1, 2, 3, 4, 8, 10, 0, -1, null]);
  const median = await compareEngines('raster-focal', input, {
    statistic: 'Median'
  });
  expect(median[0]).toMatchObject({'Focal median': 3, 'Window count': 4});
  expect(median[8]).toMatchObject({
    'Focal median': null,
    'Window count': null
  });
  for (const statistic of [
    'Mean',
    'Minimum',
    'Maximum',
    'Range',
    'Standard deviation',
    'Relative position'
  ])
    await compareEngines('raster-focal', input, {statistic, radius: 2});
}, 60000);

it('preserves original samples, simultaneous passes and filtered holes on WebGPU', async () => {
  const samples = [0.1, null, null, null, null, null, null, null, null];
  const filled = await compareEngines('raster-fill', gridInput(samples), {
    passes: 2,
    minimum: 1
  });
  expect(filled[0]).toMatchObject({Filled: 0.1, 'Fill pass': 0});
  expect(filled[8]).toMatchObject({'Fill pass': 2, 'Still missing': 0});
  const filtered = gridInput(samples, [0, 2, 3, 5, 6, 8]);
  const sparse = await compareEngines('raster-fill', filtered, {
    passes: 3,
    minimum: 1
  });
  expect(sparse[5]).toMatchObject({'Still missing': 1, 'Fill pass': null});
  await compareEngines('raster-fill', gridInput(samples), {
    passes: 2,
    minimum: 2
  });
}, 60000);

it('applies an inclusive absolute change threshold on common cells for maps and zones', async () => {
  const input = gridInput([2, 6, null, 3, 4, 7, 8, 9, 4]);
  const values = {before: 'surface', earlier: 'previous', threshold: 2};
  const changes = await compareEngines('raster-change', input, {
    ...values,
    zones: ''
  });
  expect(changes.map(change => change['Changed'])).toEqual([1, 1, null, 0, 0, 1, 1, null, 0]);
  const summary = await compareEngines('raster-change', input, {
    ...values,
    zones: 'zones'
  });
  expect(summary[0]).toMatchObject({
    'Observed cells': 7,
    'Above threshold': 4
  });
}, 60000);

it('rasterizes sample counts and statistics on dense group IDs with empty and missing observations', async () => {
  const features = [
    [0, 0, 1],
    [0.25, 0, 3],
    [2, 2, 7],
    [0, 2, null]
  ].map(
    ([longitude, latitude, value]): MapFeature => ({
      type: 'Feature',
      geometry: {type: 'Point', coordinates: [longitude!, latitude!]},
      properties: {value}
    })
  );
  const layer = createLayer({name: 'Points', features}, 'points');
  const input = {layer, layers: [layer], rows: [0, 1, 2, 3], kind: layer.kind};
  for (const statistic of ['count', 'sum', 'min', 'max', 'mean']) {
    const output = await compareEngines('rasterize-points', input, {
      statistic,
      width: 2,
      height: 2
    });
    if (statistic === 'count') expect(output.map(row => row['Cell value'])).toEqual([1, 1, 2, 0]);
    if (statistic === 'mean')
      expect(output.map(row => row['Cell value'])).toEqual([null, 7, 2, null]);
  }
}, 60000);

it('links complete WebGPU surfaces directly to terrain with the same results as separate runs', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Atlas terrain requires WebGPU.');
  const input = gridInput([1, 2, 3, 4, 5, 6, 7, 8, 9]);
  const signal = new AbortController().signal;
  const terrainTool = processingTools.find(tool => tool.id === 'terrain-derivatives')!;
  for (const {toolId, field, values} of [
    {toolId: 'raster-fill', field: 'Filled', values: {field: 'previous', passes: 2, minimum: 2}},
    {toolId: 'raster-focal', field: 'Focal mean', values: {field: 'value', statistic: 'Mean'}},
    {
      toolId: 'raster-change',
      field: 'Change',
      values: {field: 'value', before: 'self', earlier: 'baseline', zones: ''}
    }
  ] as {toolId: string; field: string; values: ToolValues}[]) {
    const results = await runWorkflow(
      {
        ...emptyWorkflow(),
        steps: [
          {id: 'step-1', name: 'Surface', keep: false, toolId, source: 'active', values},
          {
            id: 'step-2',
            name: 'Terrain',
            keep: true,
            toolId: terrainTool.id,
            source: 'step-1',
            values: {field}
          }
        ]
      },
      input,
      {processingTools, runTool: (tool, run) => runTool(tool, {...run, device, engine: 'WebGPU'})},
      {signal}
    );
    const surface = results.get('step-1')!.layer;
    const linked = results.get('step-2')!.layer;
    expect(linked.summary?.some(entry => entry.label === 'Elevation input')).toBe(true);
    const independent = {...input, layer: surface, layers: [surface]};
    const reference = await runTool(terrainTool, {
      ...independent,
      signal,
      device,
      values: getToolDefaults(terrainTool, independent, {field})
    });
    expect(linked.features).toEqual(reference.features);
  }
}, 60000);
