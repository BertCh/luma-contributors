// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import type {MapFeature} from '../src/map/features';
import {EARTH_CIRCUMFERENCE_METERS} from '../src/map/projection';
import catchment from '../src/workspace/processing/gpu/catchment';
import joinAreas from '../src/workspace/processing/gpu/join-areas';
import join from '../src/workspace/processing/gpu/join';
import nearest from '../src/workspace/processing/gpu/nearest';
import {processingTools, runTool} from '../src/workspace/processing/registry';
import type {ToolRun, ToolValues} from '../src/workspace/processing/types';
import {vectorTools} from '../src/workspace/processing/vector';
import {createLayer, type MapLayer} from '../src/workspace/session';

function point(longitude: number, latitude: number, value: number | null = null): MapFeature {
  return {
    type: 'Feature',
    geometry: {type: 'Point', coordinates: [longitude, latitude]},
    properties: {value}
  };
}

function rectangle(left: number, right: number, south = 0, north = 1): MapFeature {
  return {
    type: 'Feature',
    geometry: {
      type: 'Polygon',
      coordinates: [
        [
          [left, south],
          [right, south],
          [right, north],
          [left, north],
          [left, south]
        ]
      ]
    },
    properties: {}
  };
}

function input(
  device: Device,
  layer: MapLayer,
  target: MapLayer,
  values: ToolValues = {},
  rows = layer.features.map((_, row) => row)
): ToolRun {
  return {
    device,
    layer,
    rows,
    kind: layer.kind,
    layers: [layer, target],
    signal: new AbortController().signal,
    values: {target: target.id, ...values}
  };
}

async function webgpu() {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('The workspace engine parity tests require WebGPU.');
  return device;
}

function cpu(id: string, run: ToolRun) {
  const tool = vectorTools.find(candidate => candidate.id === id);
  if (!tool) throw new Error(`Missing CPU tool ${id}.`);
  return tool.run({...run, engine: 'CPU', device: undefined});
}

it.each([
  ['join', join],
  ['join-areas', joinAreas]
] as const)(
  '%s retains shared-edge matches, missing values and refresh provenance',
  async (id, implementation) => {
    const device = await webgpu();
    const points = createLayer(
      {
        name: 'Observations',
        features: [
          point(0.5, 0.5, 4),
          point(1, 0.5),
          {
            type: 'Feature',
            geometry: {
              type: 'MultiPoint',
              coordinates: [
                [1.5, 0.5],
                [9, 9]
              ]
            },
            properties: {value: 0.1}
          }
        ]
      },
      'points'
    );
    const areas = createLayer(
      {name: 'Areas', features: [rectangle(0, 1), rectangle(1, 2), rectangle(3, 4)]},
      'areas'
    );
    const [layer, target] = id === 'join' ? [areas, points] : [points, areas];
    const numeric = input(device, layer, target, {field: 'value'});
    const expected = await cpu(id, numeric);
    const actual = await implementation.run(numeric);
    expect(actual.name).toBe(expected.name);
    expect(actual.style).toEqual(expected.style);
    expect(actual.summary).toEqual([
      {label: 'float32Fields', value: JSON.stringify(['sum', 'mean', 'min', 'max'])}
    ]);
    expect(actual.source).toContain('WebGPU (GPUSpatialPredicateJoin');
    expect(actual.features.map(feature => feature.geometry)).toEqual(
      expected.features.map(feature => feature.geometry)
    );
    expect(actual.features.map(({properties}) => properties['count'])).toEqual([2, 2, 0]);
    expect(actual.features[0].properties).toEqual(expected.features[0].properties);
    expect(actual.features[2].properties).toEqual(expected.features[2].properties);
    const partial = actual.features[1].properties;
    expect(partial['validCount']).toBe(1);
    for (const field of ['sum', 'mean', 'min', 'max']) {
      expect(partial[field]).toBe(Math.fround(0.1));
      expect(
        Math.abs(Number(partial[field]) - Number(expected.features[1].properties[field]))
      ).toBeLessThan(1e-7);
    }

    const countOnly = input(device, layer, target);
    const counts = await implementation.run(countOnly);
    expect(counts.features[0]).toHaveProperty('lumaPointJoinFields', new Set(['count']));
    expect(counts.features).toEqual((await cpu(id, countOnly)).features);
    expect(counts.source).toContain('WebGPU (GPUPointInPolygonJoin)');
    const refreshed = createLayer(actual, 'refreshed');
    const outside = createLayer({name: 'Outside', features: [point(9, 9)]}, 'outside');
    const refresh =
      id === 'join' ? input(device, refreshed, outside) : input(device, outside, refreshed);
    const cleared = await implementation.run(refresh);
    expect(cleared.features).toEqual((await cpu(id, refresh)).features);
    expect(cleared.features.map(({properties}) => properties)).toEqual([
      {count: 0},
      {count: 0},
      {count: 0}
    ]);
    expect(device.isLost).toBe(false);
  },
  120000
);

it('matches empty polygon selections and exposes float32 decisions near a sloped edge', async () => {
  const device = await webgpu();
  const points = createLayer(
    {name: 'Edge points', features: [point(0.5, 0.50000001, 1)]},
    'points'
  );
  const boundary = createLayer({name: 'Exact edge', features: [point(0.5, 0.5, 2)]}, 'exact');
  const areas = createLayer(
    {
      name: 'Triangle',
      features: [
        {
          type: 'Feature',
          geometry: {
            type: 'Polygon',
            coordinates: [
              [
                [0, 0],
                [1, 0],
                [1, 1],
                [0, 0]
              ]
            ]
          },
          properties: {}
        }
      ]
    },
    'areas'
  );
  const emptyPoints = input(device, points, areas, {field: 'value'}, []);
  const emptyAreas = input(device, areas, points, {}, []);
  expect((await joinAreas.run(emptyPoints)).features).toEqual(
    (await cpu('join-areas', emptyPoints)).features
  );
  expect((await join.run(emptyAreas)).features).toEqual((await cpu('join', emptyAreas)).features);

  const cases = [
    {id: 'join', implementation: join, run: input(device, areas, points)},
    {
      id: 'join-areas',
      implementation: joinAreas,
      run: input(device, points, areas, {field: 'value'})
    }
  ] as const;
  for (const {id, implementation, run} of cases) {
    expect((await cpu(id, run)).features[0].properties['count']).toBe(0);
    expect((await implementation.run(run)).features[0].properties['count']).toBe(1);
  }
  const exactCases = [
    {id: 'join', implementation: join, run: input(device, areas, boundary, {field: 'value'})},
    {
      id: 'join-areas',
      implementation: joinAreas,
      run: input(device, boundary, areas, {field: 'value'})
    }
  ] as const;
  for (const {id, implementation, run} of exactCases) {
    const expected = await cpu(id, run);
    expect(expected.features[0].properties).toMatchObject({count: 1, validCount: 1, sum: 2});
    expect((await implementation.run(run)).features).toEqual(expected.features);
  }
}, 120000);

it('joins polar point locations through the shared planar packer in both directions', async () => {
  const device = await webgpu();
  const points = createLayer(
    {name: 'Polar observations', features: [point(0.5, 90, 2), point(0.5, 89.5, 3)]},
    'polar-points'
  );
  const areas = createLayer(
    {name: 'Polar area', features: [rectangle(0, 1, 89, 90)]},
    'polar-area'
  );
  const cases = [
    {id: 'join', run: input(device, areas, points, {field: 'value'})},
    {id: 'join-areas', run: input(device, points, areas, {field: 'value'})}
  ];
  for (const {id, run} of cases) {
    const tool = processingTools.find(candidate => candidate.id === id);
    if (!tool) throw new Error(`Missing registered tool ${id}.`);
    const actual = await runTool(tool, run);
    expect(actual.summary).toContainEqual({label: 'Engine', value: 'WebGPU'});
    expect(actual.features).toEqual((await cpu(id, run)).features);
    expect(actual.features[0].properties).toMatchObject({count: 2, validCount: 2, sum: 5});
  }
}, 120000);

it('automatically uses WebGPU for the filtered 1 km count and includes each origin', async () => {
  const device = await webgpu();
  const degreesPerMeter = 360 / EARTH_CIRCUMFERENCE_METERS;
  const points = createLayer(
    {
      name: 'Filtered sites',
      features: [0, 500, 998, 2100].map(meters => point(meters * degreesPerMeter, 0))
    },
    'filtered-sites'
  );
  const tool = processingTools.find(candidate => candidate.id === 'count-within-distance');
  if (!tool) throw new Error('Missing registered distance-count tool.');
  const run = {
    ...input(device, points, points, {}, [3, 2, 0]),
    layers: [points],
    values: {meters: 1000}
  };
  const expected = await runTool(tool, {...run, engine: 'CPU'});
  const actual = await runTool(tool, run);
  expect(actual.summary).toContainEqual({label: 'Engine', value: 'WebGPU'});
  expect(actual.features).toEqual(expected.features);
  expect(actual.features.map(feature => feature.properties['count'])).toEqual([1, 2, 2]);
}, 120000);

it('keeps complete dense counts beyond the GPU neighbor storage capacity', async () => {
  const device = await webgpu();
  const points = createLayer(
    {name: 'Coincident points', features: Array.from({length: 1002}, () => point(0, 0))},
    'dense-points'
  );
  const run = {
    ...input(device, points, points),
    layers: [points],
    values: {meters: 100}
  };
  const distance = processingTools.find(candidate => candidate.id === 'count-within-distance');
  if (!distance) throw new Error('Missing registered distance-count tool.');
  const published = await runTool(distance, run);
  expect(published.summary).toContainEqual({label: 'Engine', value: 'WebGPU'});
  expect(published.source).toContain('WebGPU (GPUNeighborSearch)');
  expect(published.features.map(feature => feature.properties['count'])).toEqual(
    new Array<number>(1002).fill(1002)
  );
  const radius = await catchment.run({...run, values: {target: points.id, meters: 100}});
  expect(radius.features.map(feature => feature.properties['nearbyCount'])).toEqual(
    new Array<number>(1002).fill(1001)
  );
}, 120000);

it('separates one multipart origin from 999 dense singleton origins without reordering results', async () => {
  const device = await webgpu();
  const first = point(0, 0);
  const multipart: MapFeature = {
    ...point(0, 0, 11),
    geometry: {
      type: 'MultiPoint',
      coordinates: [
        [0, 0],
        [0, 0]
      ]
    }
  };
  const points = createLayer(
    {
      name: 'Mixed dense locations',
      features: [multipart, ...Array.from({length: 999}, () => first)]
    },
    'mixed-dense-locations'
  );
  const rows = [999, 0, ...Array.from({length: 998}, (_, index) => index + 1)];
  const tool = processingTools.find(candidate => candidate.id === 'count-within-distance');
  if (!tool) throw new Error('Missing registered distance-count tool.');
  const run = input(device, points, points, {meters: 100}, rows);
  const actual = await runTool(tool, run);
  expect(actual.summary).toContainEqual({label: 'Engine', value: 'WebGPU'});
  expect(actual.features).toEqual((await cpu('count-within-distance', run)).features);
  expect(actual.features[1].geometry).toEqual(multipart.geometry);
  expect(actual.features.map(feature => feature.properties['count'])).toEqual(
    new Array<number>(1000).fill(1001)
  );
}, 120000);

it('deduplicates target positions per multipart origin on WebGPU', async () => {
  const device = await webgpu();
  const origins = createLayer(
    {
      name: 'Origins',
      features: [
        {
          ...point(0, 0),
          geometry: {
            type: 'MultiPoint',
            coordinates: [
              [0, 0],
              [0.001, 0]
            ]
          }
        },
        point(0, 0)
      ]
    },
    'origins'
  );
  const targets = createLayer(
    {name: 'Targets', features: [0, 0, 0.001, 0.002, 1].map(longitude => point(longitude, 0))},
    'targets'
  );
  const tool = processingTools.find(candidate => candidate.id === 'count-within-distance');
  if (!tool) throw new Error('Missing registered distance-count tool.');
  const run = input(device, origins, targets, {meters: 130}, [1, 0]);
  const actual = await runTool(tool, run);
  expect(actual.summary).toContainEqual({label: 'Engine', value: 'WebGPU'});
  expect(actual.source).toContain('GPUOffsetExpansion, GPUGroupStatistics');
  expect(actual.features).toEqual((await cpu('count-within-distance', run)).features);
  expect(actual.features.map(feature => feature.properties['count'])).toEqual([3, 4]);
}, 120000);

it('finds spherical nearest centers, excludes the selected row and resolves exact ties by original index', async () => {
  const device = await webgpu();
  const layer = createLayer(
    {
      name: 'Date line',
      features: [point(179.875, 0), point(0, 0), point(179.875, 0), point(-179.875, 0)]
    },
    'centers'
  );
  const settings = input(device, layer, layer, {}, [3, 2, 0]);
  const expected = await cpu('nearest', settings);
  const actual = await nearest.run(settings);
  expect(actual.name).toBe(expected.name);
  expect(actual.style).toEqual(expected.style);
  expect(actual.summary).toEqual([{label: 'float32Fields', value: '["nearestMeters"]'}]);
  expect(actual.source).toContain('WebGPU (GPUNearestFeatureJoin)');
  expect(actual.features.map(({properties}) => properties['nearestIndex'])).toEqual([0, 0, 2]);
  for (const [index, feature] of actual.features.entries()) {
    const reference = expected.features[index].properties;
    expect(feature.properties['nearestLabel']).toBe(reference['nearestLabel']);
    // At these exact float32 coordinates the spherical results agree to 0.05 m.
    expect(
      Math.abs(Number(feature.properties['nearestMeters']) - Number(reference['nearestMeters']))
    ).toBeLessThan(0.05);
  }
  const empty = input(device, layer, layer, {}, []);
  await expect(cpu('nearest', empty)).rejects.toThrow('Select at least one feature');
  await expect(nearest.run(empty)).rejects.toThrow('Select at least one feature');
  expect(device.isLost).toBe(false);
}, 120000);

it('can break a near tie differently once two centers round to the same float32 position', async () => {
  const device = await webgpu();
  const source = createLayer({name: 'Source', features: [point(120, 0)]}, 'source');
  const target = createLayer(
    {name: 'Targets', features: [point(120.000002, 0), point(120, 0)]},
    'targets'
  );
  const settings = input(device, source, target);
  const expected = await cpu('nearest', settings);
  const actual = await nearest.run(settings);
  expect(expected.features[0].properties['nearestIndex']).toBe(1);
  expect(actual.features[0].properties).toMatchObject({nearestIndex: 0, nearestMeters: 0});
}, 120000);

it('keeps same-layer catchment membership and optional summaries on WebGPU', async () => {
  const device = await webgpu();
  const layer = createLayer(
    {
      name: 'Catchment locations',
      features: [point(179.875, 0, 0.1), point(-179.875, 0), point(179.75, 0, 6), point(45, 0, 99)]
    },
    'locations'
  );
  const settings = input(device, layer, layer, {meters: 31000, field: 'value'}, [3, 1, 0, 2]);
  const expected = await cpu('catchment', settings);
  const actual = await catchment.run(settings);
  expect(actual.name).toBe(expected.name);
  expect(actual.style).toEqual(expected.style);
  const resultLayer = createLayer(actual, 'catchment-results');
  expect(actual.summary).toContainEqual({
    label: 'float32Fields',
    value: JSON.stringify(['nearbySum', 'nearbyMean', 'nearbyMin', 'nearbyMax'])
  });
  const filtered = await cpu(
    'filter',
    input(device, resultLayer, resultLayer, {field: 'nearbyMean', operator: 'atMost', value: '0.1'})
  );
  expect(filtered.features).toEqual([actual.features[1], actual.features[3]]);
  expect(actual.source).toContain(
    'WebGPU (GPUNeighborSearch, GPUOffsetExpansion, GPUGroupStatistics)'
  );
  expect(actual.features.map(({properties}) => properties['nearbyCount'])).toEqual([0, 1, 2, 1]);
  expect(actual.features.map(({properties}) => properties['nearbyValid'])).toEqual([0, 1, 1, 1]);
  expect(actual.features[0].properties).toEqual(expected.features[0].properties);
  expect(actual.features[2].properties).toEqual(expected.features[2].properties);
  for (const index of [1, 3]) {
    for (const field of ['nearbySum', 'nearbyMean', 'nearbyMin', 'nearbyMax']) {
      expect(actual.features[index].properties[field]).toBe(Math.fround(0.1));
      expect(
        Math.abs(
          Number(actual.features[index].properties[field]) -
            Number(expected.features[index].properties[field])
        )
      ).toBeLessThan(1e-7);
    }
  }
  const empty = input(device, layer, layer, {meters: 31000}, []);
  await expect(cpu('catchment', empty)).rejects.toThrow('Select at least one feature');
  await expect(catchment.run(empty)).rejects.toThrow('Select at least one feature');
}, 120000);

it('includes an exact float32 radius and exposes membership changes from rounded centers', async () => {
  const device = await webgpu();
  const equator = createLayer({name: 'Equator', features: [point(0, 0)]}, 'equator');
  const pole = createLayer({name: 'Pole', features: [point(0, 90)]}, 'pole');
  // A quarter-circle is 10,007,557.221 m in double precision and 10,007,558 m
  // with the float32 angle and Earth radius used by GPUNeighborSearch.
  for (const [meters, count] of [
    [10007557.9, 1],
    [10007556, 0]
  ]) {
    const settings = input(device, equator, pole, {meters});
    const actual = await catchment.run(settings);
    expect(actual.features).toEqual((await cpu('catchment', settings)).features);
    expect(actual.features[0].properties['nearbyCount']).toBe(count);
  }
  const origin = createLayer({name: 'Origin', features: [point(120, 0)]}, 'origin');
  const close = createLayer({name: 'Close', features: [point(120.000002, 0)]}, 'close');
  const small = input(device, origin, close, {meters: 0.1});
  expect((await cpu('catchment', small)).features[0].properties['nearbyCount']).toBe(0);
  expect((await catchment.run(small)).features[0].properties['nearbyCount']).toBe(1);
}, 120000);

it('retries with the complete GPU pair count before publishing polygon and catchment summaries', async () => {
  const device = await webgpu();
  const points = createLayer(
    {name: 'Observations', features: Array.from({length: 10}, () => point(0.5, 0.5, 2))},
    'points'
  );
  const areas = createLayer(
    {name: 'Overlapping polygons', features: Array.from({length: 10}, () => rectangle(0, 1))},
    'areas'
  );
  const report: number[] = [];
  const polygonRun = {
    ...input(device, points, areas, {field: 'value'}, [0]),
    progress: (fraction: number) => report.push(fraction)
  };
  const actualJoin = await joinAreas.run(polygonRun);
  expect(actualJoin.features).toEqual((await cpu('join-areas', polygonRun)).features);
  expect(actualJoin.features.map(({properties}) => properties['sum'])).toEqual(
    Array.from({length: 10}, () => 2)
  );
  expect(report).toContain(0.65);

  const controller = new AbortController();
  const radiusRun = input(device, points, points, {meters: 100, field: 'value'});
  // Each row reaches nine other rows, which is above the initial eight-slot estimate.
  await expect(
    catchment.run({
      ...radiusRun,
      signal: controller.signal,
      progress: fraction => {
        if (fraction === 0.65) controller.abort(new Error('Canceled before the capacity retry'));
      }
    })
  ).rejects.toThrow('Canceled before the capacity retry');
  const actualCatchment = await catchment.run(radiusRun);
  expect(actualCatchment.features).toEqual((await cpu('catchment', radiusRun)).features);
  expect(actualCatchment.features[0].properties).toMatchObject({nearbyCount: 9, nearbySum: 18});
}, 120000);
