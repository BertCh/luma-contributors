// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it, vi} from 'vitest';
import type {MapFeature} from '../src/map/features';
import {projectWorkerInput} from '../src/workspace/processing/cpu/worker-input';
import {getToolDefaults, processingTools, runTool} from '../src/workspace/processing/registry';
import type {ToolRun, ToolValues} from '../src/workspace/processing/types';
import {gridPolygon} from '../src/workspace/processing/raster-grid';
import {createLayer, type MapDataset, type MapLayer} from '../src/workspace/session';

async function getDevice() {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('The raster engine parity tests require WebGPU.');
  return device;
}

function grid(id: string, properties: MapFeature['properties'][], longitudes = [0, 1, 2]) {
  return createLayer(
    {
      name: id,
      features: [1, 0].flatMap((latitude, row) =>
        longitudes.map(
          (longitude, column): MapFeature => ({
            type: 'Feature',
            geometry: {type: 'Point', coordinates: [longitude, latitude]},
            properties: properties[row * longitudes.length + column]
          })
        )
      )
    },
    id
  );
}

function zones(boundary = 1) {
  return createLayer(
    {
      name: 'zones',
      features: [
        gridPolygon([-0.5, -0.5, boundary, 1.5], 1, 1, 0),
        gridPolygon([boundary, -0.5, 3, 1.5], 1, 1, 0),
        gridPolygon([5, 5, 6, 6], 1, 1, 0)
      ].map(
        (geometry, row): MapFeature => ({
          type: 'Feature',
          geometry,
          properties: {name: 'Zone ' + (row + 1)}
        })
      )
    },
    'zones'
  );
}

function runInput(
  device: Device,
  layer: MapLayer,
  values: ToolValues,
  secondary: MapLayer[] = []
): ToolRun {
  return {
    device,
    layer,
    layers: [layer, ...secondary],
    kind: layer.kind,
    rows: layer.features.map((_, row) => row),
    signal: new AbortController().signal,
    values
  };
}

function engines(id: string) {
  const tool = processingTools.find(tool => tool.id === id)!;
  expect(tool.engine).toBe('WebGPU');
  expect(tool.engines?.WebGPU?.contributors?.length).toBeGreaterThan(0);
  return {cpu: tool.engines!.CPU!, gpu: tool.engines!.WebGPU!};
}

function column(dataset: MapDataset, field: string) {
  return dataset.features.map(({properties}) => properties[field]);
}

// Area and density packing plus the GPU float32 sum can each round once.
function expectRelative(actual: unknown, expected: unknown, tolerance = 2e-6) {
  expect(typeof actual).toBe('number');
  expect(typeof expected).toBe('number');
  expect(Math.abs(Number(actual) - Number(expected))).toBeLessThanOrEqual(
    tolerance * Math.abs(Number(expected))
  );
}

function expectZones(cpu: MapDataset, gpu: MapDataset, approximate: string[]) {
  expect(gpu.name).toBe(cpu.name);
  expect(gpu.style).toEqual(cpu.style);
  const report = ({summary = []}: MapDataset) =>
    summary.filter(({label}) => label !== 'grid' && label !== 'float32Fields');
  expect(report(gpu)).toEqual(report(cpu));
  expect(gpu.features).toHaveLength(cpu.features.length);
  for (const [index, feature] of gpu.features.entries()) {
    expect(feature.geometry).toEqual(cpu.features[index].geometry);
    const expected = {...cpu.features[index].properties};
    const actual = {...feature.properties};
    for (const name of approximate) {
      if (expected[name] !== null) expectRelative(actual[name], expected[name]);
      else expect(actual[name]).toBeNull();
      delete expected[name];
      delete actual[name];
    }
    expect(actual).toEqual(expected);
  }
}

it('labels exact classes with both connectivities and measures missing and outer faces', async () => {
  const device = await getDevice();
  const value = 16_777_216;
  const layer = grid(
    'patches',
    [value, value + 1, value, null, value, value + 1].map(classCode => ({classCode}))
  );
  const {cpu, gpu} = engines('raster-patches');
  const submissions = vi.spyOn(device, 'submit');
  const destroy = vi.spyOn(device, 'destroy');
  try {
    for (const diagonal of [false, true]) {
      const input = runInput(device, layer, {field: 'classCode', diagonal});
      const baseline = await cpu.run(input);
      const result = await gpu.run(input);
      expect(result.source).toContain('WebGPU (GPURasterConnectedComponents');
      expect(result.features.map(({geometry}) => geometry)).toEqual(
        baseline.features.map(({geometry}) => geometry)
      );
      expect(result.name).toBe(baseline.name);
      expect(result.style).toEqual(baseline.style);
      expect(column(result, 'Patch ID')).toEqual(
        diagonal ? [1, 2, 1, null, 1, 2] : [1, 2, 3, null, 4, 5]
      );
      for (const field of ['Patch ID', 'Patch cells', 'Patches in class'])
        expect(column(result, field)).toEqual(column(baseline, field));
      expect(column(result, 'Patch km²')[3]).toBeNull();
      expect(column(result, 'Patch edge km')[3]).toBeNull();
      // The first cell has four exposed sides with either connectivity.
      // WGS84 gives a smaller area and perimeter than the CPU sphere near the equator.
      for (const field of ['Patch km²', 'Patch edge km']) {
        const actual = Number(column(result, field)[0]);
        const expected = Number(column(baseline, field)[0]);
        expectRelative(actual, expected, 0.005);
        expect(actual).toBeLessThan(expected);
      }
    }
    await expect(
      Promise.resolve().then(() =>
        gpu.run({...runInput(device, layer, {field: 'classCode'}), rows: []})
      )
    ).rejects.toThrow(/No valid Patch cells/);
    expect(submissions).toHaveBeenCalled();
    expect(destroy).not.toHaveBeenCalled();
  } finally {
    submissions.mockRestore();
    destroy.mockRestore();
  }
}, 60000);

it('reduces zone counts, exposure and densities with first-owner boundaries and missing observations', async () => {
  const device = await getDevice();
  const population = [5, 0, null, 10, 20, 0];
  const layer = grid(
    'hazard',
    [1, 2, 3, null, 4, 0].map((hazard, row) => ({hazard, population: population[row]}))
  );
  const {cpu, gpu} = engines('raster-zones');
  const zoneLayer = zones();
  for (const density of [false, true]) {
    const input = runInput(
      device,
      layer,
      {field: 'hazard', zones: zoneLayer.id, threshold: 2, population: 'population', density},
      [zoneLayer]
    );
    const baseline = await cpu.run(input);
    const result = await gpu.run(input);
    expect(result.source).toContain('WebGPU (GPUPointInPolygonJoin');
    expect(column(result, 'Assigned cells')).toEqual([4, 2, 0]);
    expect(column(result, 'Observed cells')).toEqual([3, 2, 0]);
    expect(column(result, 'Zone sum')).toEqual([7, 3, null]);
    expect(column(result, 'Above threshold')).toEqual([2, 1, null]);
    expect(column(result, 'Population cells')).toEqual([4, 1, 0]);
    expect(column(result, 'Exposed population')[1]).toBe(0);
    if (!density) expect(column(result, 'Exposed population')).toEqual([20, 0, null]);
    expectZones(baseline, result, [
      'Zone mean',
      'Above threshold km²',
      'Total population',
      'Observed population',
      'Exposed population',
      'Exposed share (%)'
    ]);
  }
  const input = runInput(device, layer, {field: 'hazard', zones: zoneLayer.id, threshold: 2}, [
    zoneLayer
  ]);
  await expect(gpu.run({...input, rows: []})).rejects.toThrow(/No selected cell centers/);
  const filtered = {...input, rows: [1, 2, 3]};
  expectZones(await cpu.run(filtered), await gpu.run(filtered), ['Above threshold km²']);
}, 60000);

it('subtracts only overlapping valid cells and computes regional change from those comparisons', async () => {
  const device = await getDevice();
  const later = grid(
    'later',
    [100, 4, 1, 200, null, 8].map(value => ({value}))
  );
  const earlier = grid(
    'earlier',
    [3, 3, 25, 2, null, 18].map(value => ({value})),
    [1, 2, 3]
  );
  const zoneLayer = zones();
  const input = runInput(
    device,
    later,
    {field: 'value', before: earlier.id, earlier: 'value', threshold: 2},
    [earlier, zoneLayer]
  );
  const {cpu, gpu} = engines('raster-change');
  const baseline = await cpu.run(input);
  const result = await gpu.run(input);
  expect(result.source).toContain('WebGPU (GPURasterArithmetic');
  expect(result.style).toEqual(baseline.style);
  expect(result.features).toEqual(baseline.features);
  expect(result.summary?.map(({label}) => label)).toEqual(
    baseline.summary?.map(({label}) => label)
  );
  expect(column(result, 'Change')).toEqual([null, 1, -2, null, null, null]);
  expect(column(result, 'Changed')).toEqual([null, 0, 1, null, null, null]);
  const regional = {...input, values: {...input.values, zones: zoneLayer.id}};
  const regionalResult = await gpu.run(regional);
  expect(regionalResult.source).toContain('GPURasterZonalStatistics');
  expect(column(regionalResult, 'Coverage (%)')).toEqual([25, 50, null]);
  expect(column(regionalResult, 'Mean change')).toEqual([1, -2, null]);
  expect(column(regionalResult, 'Above threshold')).toEqual([0, 1, null]);
  expectZones(await cpu.run(regional), regionalResult, ['Changed km²']);
  await expect(gpu.run({...regional, rows: []})).rejects.toThrow(/No selected cell centers/);
}, 60000);

it('uses closed float32 geometry and inclusive float32 thresholds in exposure and regional change', async () => {
  const device = await getDevice();
  const layer = grid(
    'boundary',
    [1, 1, 1, 1, 1, 1].map((_, row) => ({
      hazard: row === 2 ? 1.00000003 : 2,
      before: 0
    })),
    [0, 1.00000001, 2.00000002]
  );
  const zoneLayer = zones();
  const values = {
    field: 'hazard',
    zones: zoneLayer.id,
    threshold: 1.00000004,
    before: layer.id,
    earlier: 'before'
  };
  const input = runInput(device, layer, values, [zoneLayer]);
  for (const id of ['raster-zones', 'raster-change']) {
    const {cpu, gpu} = engines(id);
    const baseline = await cpu.run(input);
    const result = await gpu.run(input);
    // The middle longitude is east of 1 in double precision and on the shared boundary in float32.
    expect(column(baseline, 'Assigned cells')).toEqual([2, 4, 0]);
    expect(column(result, 'Assigned cells')).toEqual([4, 2, 0]);
    // The observation and threshold both round to 1 on WebGPU.
    expect(column(baseline, 'Above threshold')).toEqual([2, 3, null]);
    expect(column(result, 'Above threshold')).toEqual([4, 2, null]);
  }
  const change = engines('raster-change');
  const precision = grid(
    'precision',
    Array.from({length: 6}, () => ({later: 16_777_217, earlier: 16_777_216}))
  );
  const comparison = runInput(device, precision, {
    field: 'later',
    before: precision.id,
    earlier: 'earlier',
    threshold: 1
  });
  expect(column(await change.cpu.run(comparison), 'Change')).toEqual(Array(6).fill(1));
  expect(column(await change.gpu.run(comparison), 'Change')).toEqual(Array(6).fill(0));
}, 60000);

it('refuses float32 subtraction overflow in both cell and regional results', async () => {
  const device = await getDevice();
  const layer = grid(
    'overflow',
    Array.from({length: 6}, () => ({later: 3e38, earlier: -3e38}))
  );
  const zoneLayer = zones();
  const {cpu, gpu} = engines('raster-change');
  const input = runInput(
    device,
    layer,
    {field: 'later', before: layer.id, earlier: 'earlier', threshold: 0},
    [zoneLayer]
  );
  expect(column(await cpu.run(input), 'Change')).toEqual(Array(6).fill(6e38));
  await expect(gpu.run(input)).rejects.toThrow(/Raster change exceeds float32 range/);
  await expect(gpu.run({...input, values: {...input.values, zones: zoneLayer.id}})).rejects.toThrow(
    /Raster change exceeds float32 range/
  );
}, 60000);

it('assigns perturbed point centers to the first zone on their original boundary', async () => {
  const device = await getDevice();
  const boundary = 0.1000003;
  const layer = grid(
    'original centers',
    Array.from({length: 6}, () => ({value: 1, earlier: 0})),
    [0, boundary, 0.2]
  );
  const zoneLayer = createLayer(
    {
      name: 'east first',
      // Both rings use the original center as the shared edge without recomputing either endpoint.
      features: [
        [boundary, 0.3],
        [-0.1, boundary]
      ].map(
        ([west, east]): MapFeature => ({
          type: 'Feature',
          geometry: {
            type: 'Polygon',
            coordinates: [
              [
                [west, -0.5],
                [east, -0.5],
                [east, 1.5],
                [west, 1.5],
                [west, -0.5]
              ]
            ]
          },
          properties: {}
        })
      )
    },
    'east-first'
  );
  const input = runInput(
    device,
    layer,
    {
      field: 'value',
      threshold: 1,
      before: layer.id,
      earlier: 'earlier',
      zones: zoneLayer.id
    },
    [zoneLayer]
  );
  for (const id of ['raster-zones', 'raster-change']) {
    const {cpu, gpu} = engines(id);
    expect(column(await cpu.run(input), 'Assigned cells')).toEqual([4, 2]);
    expect(column(await gpu.run(input), 'Assigned cells')).toEqual([4, 2]);
  }
}, 60000);

it('retains signed totals for both cancellation orders', async () => {
  const device = await getDevice();
  const zoneLayer = createLayer(
    {
      name: 'zone strips',
      features: [0, 1].map(
        (row): MapFeature => ({
          type: 'Feature',
          geometry: gridPolygon([-0.5, -0.5, 2.5, 1.5], 1, 2, row),
          properties: {}
        })
      )
    },
    'zone-strips'
  );
  for (const magnitude of [1e8, 1e16]) {
    const layer = grid(
      'signed values',
      [magnitude, 1, -magnitude, magnitude, -magnitude, 1].map(value => ({value, earlier: 0}))
    );
    const input = runInput(
      device,
      layer,
      {
        field: 'value',
        threshold: 0,
        before: layer.id,
        earlier: 'earlier',
        zones: zoneLayer.id
      },
      [zoneLayer]
    );
    for (const [id, field] of [
      ['raster-zones', 'Zone mean'],
      ['raster-change', 'Mean change']
    ]) {
      const {cpu, gpu} = engines(id);
      const result = await gpu.run(input);
      expect(column(result, 'Zone sum')).toEqual([1, 1]);
      for (const value of column(result, field)) expectRelative(value, 1 / 3);
      if (magnitude === 1e8) expect(column(await cpu.run(input), 'Zone sum')).toEqual([1, 1]);
    }
  }
}, 60000);

it('runs a GPU zone result through CPU worker projection and an inclusive raster threshold', async () => {
  const device = await getDevice();
  const layer = grid(
    'threshold values',
    Array.from({length: 6}, (_, row) => ({
      value: row < 3 ? 0.7 : null,
      earlier: 0
    }))
  );
  const zoneLayer = createLayer(
    {
      name: 'regular zone grid',
      features: [0, 1, 2].map(
        (column): MapFeature => ({
          type: 'Feature',
          geometry: gridPolygon([-0.5, -0.5, 2.5, 1.5], 3, 1, column),
          properties: {}
        })
      )
    },
    'zone-grid'
  );
  const catchment = createLayer(
    {
      name: 'covering zone',
      features: [
        {type: 'Feature', geometry: gridPolygon([-0.5, -0.5, 2.5, 1.5], 1, 1, 0), properties: {}}
      ]
    },
    'catchment'
  );
  const input = runInput(
    device,
    layer,
    {
      field: 'value',
      threshold: 0.7,
      before: layer.id,
      earlier: 'earlier',
      zones: zoneLayer.id
    },
    [zoneLayer]
  );
  for (const [id, field] of [
    ['raster-zones', 'Zone mean'],
    ['raster-change', 'Mean change']
  ]) {
    const result = await engines(id).gpu.run(input);
    expect(column(result, field)).toEqual(Array(3).fill(Math.fround(0.7)));
    const published = createLayer(result, 'published');
    const next = {...runInput(device, published, {}, [catchment]), rows: [0, 2]};
    const cpuTool = processingTools.find(tool => tool.id === 'raster-zones')!;
    const values = getToolDefaults(cpuTool, next, {field, threshold: 0.7, zones: catchment.id});
    const projected = projectWorkerInput(cpuTool, {...next, values});
    expect(projected.projected).toBe(true);
    const exposure = await runTool(cpuTool, {...next, values, engine: 'CPU'});
    expect(column(exposure, 'Above threshold')).toEqual([2]);
  }
}, 60000);
