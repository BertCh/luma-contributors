// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {beforeAll, expect, test} from 'vitest';
import type {MapFeature} from '../src/map/features';
import {processingTools, runTool} from '../src/workspace/processing/registry';
import type {ToolRun} from '../src/workspace/processing/types';
import {createLayer, type MapDataset} from '../src/workspace/session';

const TIMEOUT_MILLISECONDS = 60_000;
let device: Device;

beforeAll(async () => {
  const borrowed = await getWebGPUTestDevice();
  if (!borrowed) throw new Error('Interpolation and raster engine parity requires WebGPU.');
  device = borrowed;
}, TIMEOUT_MILLISECONDS);

function point(
  longitude: number,
  latitude: number,
  properties: MapFeature['properties']
): MapFeature {
  return {
    type: 'Feature',
    geometry: {type: 'Point', coordinates: [longitude, latitude]},
    properties
  };
}

async function compareEngines(id: string, features: MapFeature[], values: ToolRun['values']) {
  const tool = processingTools.find(item => item.id === id);
  if (!tool) throw new Error('Unknown tool ' + id);
  const layer = createLayer({name: 'Geographic fixture', features}, 'fixture');
  const run = {
    layer,
    layers: [layer],
    rows: features.map((_, index) => index),
    kind: layer.kind,
    values,
    signal: new AbortController().signal
  };
  const cpu = await runTool(tool, {...run, engine: 'CPU'});
  const gpu = await runTool(tool, {...run, engine: 'WebGPU', device});
  expect(cpu.summary?.[0]).toEqual({label: 'Engine', value: 'CPU'});
  expect(gpu.summary?.[0]).toEqual({label: 'Engine', value: 'WebGPU'});
  expect(cpu.name).toBe(gpu.name);
  expect(cpu.style).toEqual(gpu.style);
  expect(cpu.features.map(feature => feature.geometry)).toEqual(
    gpu.features.map(feature => feature.geometry)
  );
  expect(cpu.summary?.map(({label}) => label)).toEqual(gpu.summary?.map(({label}) => label));
  expect(device.isLost).toBe(false);
  return {cpu, gpu};
}

function compareNumbers(actual: unknown, expected: unknown, tolerance: number) {
  if (typeof actual === 'number' && typeof expected === 'number')
    expect(Math.abs(actual - expected)).toBeLessThanOrEqual(tolerance);
  else expect(actual).toEqual(expected);
}

function compareBand(cpu: MapDataset, gpu: MapDataset, band: string, tolerance: number) {
  expect(cpu.features.some(feature => typeof feature.properties[band] === 'number')).toBe(true);
  cpu.features.forEach(({properties}, index) =>
    compareNumbers(properties[band], gpu.features[index].properties[band], tolerance)
  );
}

const OBSERVATIONS = [
  point(0, 0, {value: 4}),
  point(0.03125, 0.03125, {value: 10}),
  point(0.00390625, 0.02734375, {value: 8}),
  point(0.03125, 0, {value: 15}),
  point(0.02, 0.012, {value: null})
];

test(
  'IDW worker matches WebGPU estimates and counts with a geographic taper',
  async () => {
    const {cpu, gpu} = await compareEngines('idw-surface', OBSERVATIONS, {
      field: 'value',
      resolution: 4,
      radius: 4,
      minimum: 2,
      power: 2.5,
      fade: true
    });
    compareBand(cpu, gpu, 'Estimate', 3e-5);
    compareBand(cpu, gpu, 'Sample count', 0);
    expect(cpu.summary?.find(({label}) => label === 'grid')?.value).toContain(
      '"float32Bands":["Estimate"]'
    );
    expect(cpu.summary?.slice(1)).toEqual(gpu.summary?.slice(1));
  },
  TIMEOUT_MILLISECONDS
);

test(
  'kriging worker matches WebGPU predictions, variances and held-out diagnostics',
  async () => {
    const {cpu, gpu} = await compareEngines('kriging-with-diagnostics', OBSERVATIONS, {
      field: 'value',
      resolution: 4,
      radius: 10,
      minimum: 2,
      neighbors: 4,
      manual: true,
      model: 'spherical',
      range: 4,
      sill: 2,
      nugget: 0.1
    });
    expect(cpu.summary?.find(({label}) => label === 'grid')?.value).toContain(
      '"float32Bands":["Estimate","Variance"]'
    );
    for (const band of ['Estimate', 'Variance', 'Standard error'])
      compareBand(cpu, gpu, band, 5e-5);
    expect(cpu.table).toHaveLength(4);
    expect(gpu.table).toHaveLength(cpu.table!.length);
    cpu.table!.forEach((row, index) => {
      expect(Object.keys(row)).toEqual(Object.keys(gpu.table![index]));
      for (const [key, value] of Object.entries(row))
        compareNumbers(value, gpu.table![index][key], 5e-5);
    });
    cpu.summary
      ?.slice(1)
      .forEach(({value}, index) => compareNumbers(value, gpu.summary![index + 1].value, 2e-4));
  },
  TIMEOUT_MILLISECONDS
);

const NO_DATA = -9999.9;

test(
  'terrain worker matches WebGPU at geographic edges around a missing elevation',
  async () => {
    const features = Array.from({length: 25}, (_, index) => {
      const longitude = index % 5;
      const row = Math.floor(index / 5);
      const height = index === 2 ? Math.fround(NO_DATA) : 500 + 25 * longitude ** 2 + 18 * row;
      return point(longitude / 100, 60 - row / 100, {height});
    });
    const {cpu, gpu} = await compareEngines('terrain-derivatives', features, {
      field: 'height',
      noDataValue: NO_DATA,
      display: 'Hillshade',
      zFactor: 1,
      azimuth: 315,
      altitude: 45
    });
    compareBand(cpu, gpu, 'Slope', 6e-4);
    compareBand(cpu, gpu, 'Aspect', 1e-3);
    compareBand(cpu, gpu, 'Hillshade', 2e-5);
    expect(cpu.features[7].properties['Slope']).toBeNull();
    expect(cpu.summary?.slice(1)).toEqual(gpu.summary?.slice(1));
  },
  TIMEOUT_MILLISECONDS
);

test(
  'band-math worker matches WebGPU median borders, nulls, and float32 threshold equality',
  async () => {
    const samples = [0.3, 0.8, Math.fround(NO_DATA), 0.1, 0.2, 0.7, 0.4, 0.6, 0.5];
    const features = samples.map((first, index) =>
      point(index % 3, -Math.floor(index / 3), {first, second: 0})
    );
    const {cpu, gpu} = await compareEngines('band-math', features, {
      field: 'first',
      second: 'second',
      operation: 'subtract',
      noDataValue: NO_DATA,
      median: true,
      classify: true,
      threshold: 0.3
    });
    compareBand(cpu, gpu, 'Mask', 0);
    expect(cpu.features.map(({properties}) => properties['Mask']).slice(0, 5)).toEqual([
      0,
      0,
      null,
      0,
      1
    ]);
    expect(cpu.summary?.slice(1)).toEqual(gpu.summary?.slice(1));
  },
  TIMEOUT_MILLISECONDS
);
