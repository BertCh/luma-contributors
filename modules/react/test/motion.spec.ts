// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, test, vi} from 'vitest';
import {loadMapProject, saveMapProject} from '../src/workspace/project';
import {createLayer, DEFAULT_FILTERS} from '../src/workspace/session';
import {motionTools} from '../src/workspace/processing/motion';
import {getToolDefaults, getToolIssue} from '../src/workspace/processing/parameters';
import {getGrid} from '../src/workspace/processing/raster-grid';
import {vectorTools} from '../src/workspace/processing/vector';

test('WebGPU XYZ products preserve missing terrain, map north first and publish heights on the filtered original rows', async () => {
  const layer = createLayer(
    {
      name: 'Survey',
      features: [
        [0, 0, 0, 2],
        [0, 0, 6, 5],
        [0, 0.001, -3, 2],
        [0.001, 0.001, 5, 5],
        [0.001, 0, -10, 2]
      ].map(([longitude, latitude, elevation, classification]) => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [longitude, latitude, elevation]},
        properties: {Classification: classification}
      }))
    },
    'survey'
  );
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Cloud processing requires WebGPU');
  const input = {layer, kind: layer.kind, layers: [layer], rows: [3, 2, 1, 0], device};
  async function run(id: string) {
    const tool = motionTools.find(item => item.id === id)!;
    const values = {...getToolDefaults(tool, input), meters: 100};
    expect(getToolIssue(tool, input, values)).toBeUndefined();
    const submit = vi.spyOn(input.device, 'submit');
    const destroy = vi.spyOn(input.device, 'destroy');
    try {
      const result = await tool.run({...input, values, signal: new AbortController().signal});
      expect(submit).toHaveBeenCalled();
      expect(destroy).not.toHaveBeenCalled();
      return result;
    } finally {
      submit.mockRestore();
      destroy.mockRestore();
    }
  }
  const surfaces = createLayer(await run('cloud-surfaces'), 'raster');
  expect(surfaces.summary).toEqual([
    {label: 'Grid', value: '2 × 2'},
    {label: 'Occupied cells', value: 3},
    {label: 'Ground cells', value: 2},
    {label: 'grid', value: expect.any(String)}
  ]);
  expect(surfaces.features.map(({properties}) => properties)).toEqual([
    {terrain: -3, surface: -3, canopy: 0, coverage: 3},
    {terrain: null, surface: 5, canopy: null, coverage: 1},
    {terrain: 0, surface: 6, canopy: 6, coverage: 3},
    {terrain: null, surface: null, canopy: null, coverage: 0}
  ]);
  const grid = getGrid({
    layer: surfaces,
    kind: surfaces.kind,
    layers: [surfaces],
    rows: [0, 1, 2, 3]
  });
  expect(grid).toMatchObject({
    width: 2,
    height: 2,
    rows: new Int32Array([0, 1, 2, 3]),
    float32Bands: ['canopy', 'surface', 'terrain']
  });
  const heights = await run('cloud-heights');
  expect(heights.features.map(item => item.properties['heightMeters'])).toEqual([null, 0, 6, 0]);
  expect(heights.features.map(item => item.properties['heightStatus'])).toEqual([2, 0, 0, 0]);
  expect(heights.features[0].geometry).toBe(layer.features[3].geometry);
}, 60000);

test('WebGPU heights retain inclusive thresholds and copied precision after reopening', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Cloud processing requires WebGPU');
  const layer = createLayer(
    {
      name: 'Survey',
      features: [0, 0.7, 1].map(elevation => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [0, 0, elevation]},
        properties: {signalStrength: Math.fround(elevation), heightStatus: Math.fround(0.7)}
      })),
      summary: [{label: 'float32Fields', value: '["signalStrength","heightStatus"]'}]
    },
    'survey'
  );
  const tool = motionTools.find(candidate => candidate.id === 'cloud-heights')!;
  const input = {layer, layers: [layer], kind: layer.kind, rows: [1, 0]};
  const signal = new AbortController().signal;
  const dataset = await tool.run({...input, values: getToolDefaults(tool, input), signal, device});
  const heights = createLayer(dataset, 'heights');
  const [restored] = loadMapProject(
    saveMapProject(
      {layers: [heights], active: heights.id, filters: DEFAULT_FILTERS, selected: null},
      {
        camera: {longitude: 0, latitude: 0, zoom: 3},
        basemap: 'None',
        showLabels: false,
        showGrid: false,
        comparison: '',
        split: 0.5
      }
    )
  ).layers;
  expect(restored.summary).toContainEqual({
    label: 'float32Fields',
    value: '["signalStrength","heightMeters"]'
  });
  expect(restored.features.map(feature => feature.properties['heightMeters'])).toEqual([
    Math.fround(0.7),
    0
  ]);
  const filter = vectorTools.find(candidate => candidate.id === 'filter')!;
  for (const field of ['heightMeters', 'signalStrength']) {
    const selected = await filter.run({
      layer: restored,
      layers: [restored],
      kind: restored.kind,
      rows: [0, 1],
      signal,
      values: {field, operator: 'atLeast', value: '0.7'}
    });
    expect(selected.features).toEqual(restored.features.slice(0, 1));
  }
}, 60000);
