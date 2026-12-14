// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {createLayer} from '../src/workspace/session';
import {getResultEngine, processingTools, runTool} from '../src/workspace/processing/registry';

test('DBSCAN retains CPU precision outside the supported geographic GPU range', async () => {
  const layer = createLayer(
    {
      name: 'Close points',
      features: [40, 40.000002].map(latitude => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [-74, latitude]},
        properties: {}
      }))
    },
    'sites'
  );
  const tool = processingTools.find(item => item.id === 'dbscan')!;
  const input = {
    layer,
    kind: layer.kind,
    layers: [layer],
    rows: [0, 1],
    signal: new AbortController().signal
  };
  for (const radius of [0.0001, 20016]) {
    const run = {...input, values: {minimum: 2, radius}};
    expect(tool.engines?.WebGPU?.supports?.(run)).toBe(false);
    const result = await runTool(tool, run);
    expect(getResultEngine(result)).toBe('CPU');
    expect(result.features.map(feature => feature.properties['Cluster'])).toEqual(
      radius === 20016 ? [1, 1] : [0, 0]
    );
    await expect(runTool(tool, {...run, engine: 'WebGPU'})).rejects.toThrow(/WebGPU/);
  }
});
