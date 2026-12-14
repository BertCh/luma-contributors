// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, test, vi} from 'vitest';
import {parseMapFeatures} from '../src/map/features';
import {createLayer} from '../src/workspace/session';
import {getToolDefaults} from '../src/workspace/processing/parameters';
import {pointTools} from '../src/workspace/processing/points';

test('geographic interpolation returns numeric estimates and sample diagnostics from filtered rows', async () => {
  const layer = createLayer(
    {
      name: 'Stations',
      features: parseMapFeatures(
        'lon,lat,rain\n0,0,10\n0.01,0.01,10\n0.01,0,10\n0,0.01,10\n0.005,0.005,100'
      )
    },
    'stations'
  );
  const input = {
    layer,
    layers: [layer],
    kind: layer.kind,
    rows: [0, 1, 2, 3],
    signal: new AbortController().signal
  };
  for (const id of ['idw-surface', 'kriging-with-diagnostics']) {
    const tool = pointTools.find(item => item.id === id)!;
    const result = await tool.run({
      ...input,
      values: {...getToolDefaults(tool, input), resolution: 4, radius: 5, manual: true, range: 1}
    });
    expect(result.features).toHaveLength(16);
    const gridMetadata = result.summary?.find(entry => entry.label === 'grid')?.value;
    expect(JSON.parse(String(gridMetadata))).toMatchObject({
      width: 4,
      height: 4,
      float32Bands: id === 'idw-surface' ? ['Estimate'] : ['Estimate', 'Variance']
    });
    for (const feature of result.features) {
      expect(feature.properties['Estimate']).toBeCloseTo(10, 3);
      if (id === 'idw-surface') expect(feature.properties['Sample count']).toBe(4);
      else expect(feature.properties['Variance']).toBeGreaterThan(0);
    }
    if (id === 'kriging-with-diagnostics') {
      expect(result.table).toHaveLength(4);
      for (const row of result.table!) expect(row['Held-out estimate']).toBeCloseTo(10, 3);
      expect(result.summary).toContainEqual({
        label: 'Numerically unresolved raster cells',
        value: 0
      });
      expect(result.summary).toContainEqual({
        label: 'Raster cells lacking support or valid settings',
        value: 0
      });
    }
  }
}, 60000);

function closeStationsInput() {
  const layer = createLayer(
    {
      name: 'Close stations',
      features: parseMapFeatures('lon,lat,rain\n0,0,10\n0.00006364,0.00006364,20')
    },
    'close-stations'
  );
  return {
    layer,
    layers: [layer],
    kind: layer.kind,
    rows: [0, 1],
    signal: new AbortController().signal
  };
}

test.each([
  'idw-surface',
  'kriging-with-diagnostics'
])('%s submits on the borrowed device and leaves it live', async id => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Interpolation requires WebGPU');
  const submit = vi.spyOn(device, 'submit');
  try {
    const input = {...closeStationsInput(), device};
    const tool = pointTools.find(item => item.id === id)!;
    const result = await tool.run({
      ...input,
      values: {
        ...getToolDefaults(tool, input),
        minimum: 2,
        resolution: 4,
        manual: true,
        model: 'exponential',
        nugget: 0.1
      }
    });
    expect(result.features[0].properties['Estimate']).toBeTypeOf('number');
    expect(submit).toHaveBeenCalled();
    expect(device.isLost).toBe(false);
  } finally {
    submit.mockRestore();
  }
}, 60000);

test('kriging reports numerically unresolved raster cells separately', async () => {
  const input = closeStationsInput();
  const kriging = pointTools.find(tool => tool.id === 'kriging-with-diagnostics')!;
  await expect(
    kriging.run({
      ...input,
      values: {
        ...getToolDefaults(kriging, input),
        resolution: 4,
        radius: 1,
        minimum: 2,
        neighbors: 2,
        manual: true,
        model: 'gaussian',
        range: 50,
        sill: 1,
        nugget: 0
      }
    })
  ).rejects.toThrow(/16 cells had numerically unresolved kriging systems.*nugget/);
}, 60000);
