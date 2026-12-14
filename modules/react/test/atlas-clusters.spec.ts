// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, test, vi} from 'vitest';
import {createLayer} from '../src/workspace/session';
import {processingTools, runTool} from '../src/workspace/processing/registry';
import {clusterPoints} from '../src/workspace/processing/points-clusters';

async function prepareInput() {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Atlas clustering requires WebGPU.');
  const layer = createLayer(
    {
      name: 'Locations',
      features: [
        {
          type: 'Feature',
          properties: {name: 'Group'},
          geometry: {
            type: 'MultiPoint',
            coordinates: [
              [0, 0],
              [0.005, 0],
              [0, 0.005]
            ]
          }
        },
        {
          type: 'Feature',
          properties: {name: 'Excluded'},
          geometry: {type: 'Point', coordinates: [0.012, 0]}
        },
        {
          type: 'Feature',
          properties: {name: 'Noise'},
          geometry: {type: 'Point', coordinates: [1, 1]}
        },
        {
          type: 'Feature',
          properties: {name: 'Border'},
          geometry: {type: 'Point', coordinates: [0.012, 0]}
        },
        {
          type: 'Feature',
          properties: {name: 'Seam'},
          geometry: {
            type: 'MultiPoint',
            coordinates: [
              [179.999, 0],
              [-179.999, 0],
              [179.999, 0]
            ]
          }
        }
      ]
    },
    'locations'
  );
  return {
    layer,
    layers: [layer],
    rows: [2, 0, 3, 4],
    kind: layer.kind,
    signal: new AbortController().signal,
    device,
    values: {radius: 1, minimum: 3},
    engine: 'WebGPU' as const
  };
}

test('Atlas runs geographic DBSCAN on the borrowed device and preserves selected point and hull rows', async () => {
  const run = await prepareInput();
  const submit = vi.spyOn(run.device, 'submit');
  try {
    for (const id of ['dbscan', 'cluster-footprints']) {
      const tool = processingTools.find(item => item.id === id)!;
      const footprints = id === 'cluster-footprints';
      const expected = await clusterPoints({...run, engine: 'CPU'}, footprints);
      submit.mockClear();
      const result = await runTool(tool, run);
      expect(submit).toHaveBeenCalled();
      // GPUGeometryMeasures publishes float32 areas and lengths. Compare the
      // geometry, IDs, membership, nulls and every other property exactly.
      const table = expected.table?.map(record => ({
        ...record,
        'Area (km²)':
          typeof record['Area (km²)'] === 'number' ? expect.closeTo(record['Area (km²)'], 6) : null,
        'Perimeter (km)':
          typeof record['Perimeter (km)'] === 'number'
            ? expect.closeTo(record['Perimeter (km)'], 6)
            : null
      }));
      expect(result.features).toEqual(
        footprints
          ? expected.features.map((feature, index) => ({...feature, properties: table![index]}))
          : expected.features
      );
      expect(result.table).toEqual(table);
      expect(result.table?.[1]).toMatchObject({
        Members: 3,
        Footprint: expect.stringContaining('date line')
      });
      if (footprints) expect(result.features).toHaveLength(1);
      else {
        expect(result.features.map(feature => feature.properties['Membership'])).toEqual([
          'Noise',
          'Core',
          'Core',
          'Core',
          'Border',
          'Core',
          'Core',
          'Core'
        ]);
        expect(result.features.map(feature => feature.properties['Cluster'])).toEqual([
          0, 1, 1, 1, 1, 2, 2, 2
        ]);
      }
    }
    expect(run.device.isLost).toBe(false);
  } finally {
    submit.mockRestore();
  }
}, 60000);

test('Atlas WebGPU DBSCAN handles a zero-span extent and counts the point itself', async () => {
  const run = await prepareInput();
  const tool = processingTools.find(item => item.id === 'dbscan')!;
  const result = await runTool(tool, {...run, rows: [2], values: {radius: 1, minimum: 1}});
  expect(result.features[0].properties).toMatchObject({Cluster: 1, Membership: 'Core', Members: 1});
  expect(result.table?.[0]).toMatchObject({Footprint: 'Degenerate'});
}, 60000);
