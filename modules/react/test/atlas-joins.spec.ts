// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import type {MapFeature} from '../src/map/features';
import {ownsPointJoinCount} from '../src/workspace/operations';
import {createLayer, type MapLayer} from '../src/workspace/session';
import {getToolDefaults, processingTools, runTool} from '../src/workspace/processing/registry';
import type {ToolValues} from '../src/workspace/processing/types';

function area(start: number, hole = false): MapFeature {
  const shell = [
    [start, 0],
    [start + 2, 0],
    [start + 2, 2],
    [start, 2],
    [start, 0]
  ];
  const interior = [
    [0.5, 0.5],
    [0.5, 1.5],
    [1.5, 1.5],
    [1.5, 0.5],
    [0.5, 0.5]
  ];
  return {
    type: 'Feature',
    geometry: {
      type: 'Polygon',
      coordinates: hole ? [shell, interior] : [shell]
    },
    properties: {start}
  };
}

const areas = createLayer(
  {
    name: 'Areas',
    features: [area(0, true), area(2), area(5), area(9)]
  },
  'areas'
);

const points = createLayer(
  {
    name: 'Samples',
    features: [
      {
        type: 'Feature',
        geometry: {
          type: 'MultiPoint',
          coordinates: [
            [0, 0],
            [2, 1],
            [1, 1]
          ]
        },
        properties: {value: 2}
      },
      {
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [0.5, 1]},
        properties: {value: 8}
      },
      {
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [3, 1]},
        properties: {value: null}
      },
      {
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [6, 1]},
        properties: {value: null}
      },
      {
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [1, 1]},
        properties: {value: 40}
      }
    ]
  },
  'points'
);

async function compare(
  id: string,
  layer: MapLayer,
  target: MapLayer,
  overrides: ToolValues = {},
  rows = layer.features.map((_, index) => index)
) {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Atlas polygon joins require WebGPU.');
  const tool = processingTools.find(item => item.id === id)!;
  const input = {layer, layers: [layer, target], kind: layer.kind, rows};
  const values = getToolDefaults(tool, input, {
    ...overrides,
    target: target.id
  });
  const run = {...input, values, signal: new AbortController().signal};
  const expected = await tool.engines!.CPU!.run(run);
  const actual = await runTool(tool, {...run, engine: 'WebGPU', device});
  expect(actual.summary).toContainEqual({label: 'Engine', value: 'WebGPU'});
  expect(actual.style).toEqual(expected.style);
  const contributors =
    id === 'select-intersecting'
      ? tool.engines!.WebGPU!.contributors!.join(', ')
      : values['field']
        ? 'GPUSpatialPredicateJoin, GPUPairGather, GPUGroupStatistics'
        : 'GPUPointInPolygonJoin';
  expect(actual.source).toBe(`${expected.source} · WebGPU (${contributors})`);
  expect(actual.name).toBe(expected.name);
  expect(actual.features).toEqual(expected.features);
  return actual;
}

it('counts positions in every matching polygon and keeps shared-edge values in both groups', async () => {
  const result = await compare('join', areas, points, {field: 'value'}, [1, 0, 2, 3]);
  expect(result.features.map(feature => feature.properties['count'])).toEqual([2, 3, 1, 0]);
  expect(result.features[1].properties).toMatchObject({
    sum: 12,
    mean: 4,
    min: 2,
    max: 8
  });
  expect(result.features[2].properties).toMatchObject({
    validCount: 0,
    sum: null,
    min: null
  });
  const counted = await compare('join', createLayer(result, 'joined'), points, {
    field: ''
  });
  expect(counted.features[0].properties).not.toHaveProperty('mean');
  expect(ownsPointJoinCount(counted.features[0])).toBe(true);
  await compare('join', createLayer(structuredClone(counted), 'recount'), points, {field: 'value'});
  await compare('join-areas', points, areas, {field: 'value'}, [2, 0]);
}, 60000);

it('uses expanded memberships for linear quantiles and includes no-data and empty zones', async () => {
  const result = await compare('distribution-by-zone', areas, points, {
    field: 'value'
  });
  expect(result.features[0].properties).toMatchObject({
    validCount: 3,
    lowerQuantile: 2,
    median: 2,
    upperQuantile: 5
  });
  expect(result.features[3].properties).toMatchObject({
    count: 0,
    median: null
  });
}, 60000);

it('selects whole features in either direction and preserves filtered row order', async () => {
  await compare('select-intersecting', points, areas, {}, [4, 3, 1, 0]);
  await compare('select-intersecting', areas, points);
  await compare('select-intersecting', areas, {...areas, id: 'second'}, {}, [2, 0, 1]);
}, 60000);

it('grows a sparse candidate allocation instead of returning a truncated prefix', async () => {
  const overlapping = createLayer(
    {
      name: 'Overlapping areas',
      features: Array.from({length: 12}, () => area(0))
    },
    'overlapping'
  );
  const result = await compare('join-areas', points, overlapping, {field: 'value'}, [1]);
  expect(result.features.every(feature => feature.properties['sum'] === 8)).toBe(true);
}, 60000);
