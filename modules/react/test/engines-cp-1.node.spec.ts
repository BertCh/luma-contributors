// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {NullDevice} from '@luma.gl/core/test-utils';
import {expect, test} from 'vitest';
import type {MapFeature} from '../src/map/features';
import {projectWorkerInput, restoreWorkerInput} from '../src/workspace/processing/cpu/worker-input';
import {getGrid, getRasterBandPrecision} from '../src/workspace/processing/raster-grid';
import {processingTools} from '../src/workspace/processing/tools';
import type {ToolRun} from '../src/workspace/processing/types';
import {createLayer} from '../src/workspace/session';

function createRun(features: MapFeature[], values: ToolRun['values']): ToolRun {
  const layer = createLayer({name: 'Known answers', features}, 'known-answers');
  return {
    layer,
    layers: [layer],
    rows: features.map((_, index) => index),
    kind: 'point',
    values,
    signal: new AbortController().signal
  };
}

function point(longitude: number, latitude: number, value: number | null): MapFeature {
  return {
    type: 'Feature',
    geometry: {type: 'Point', coordinates: [longitude, latitude]},
    properties: {value}
  };
}

function raster(
  width: number,
  height: number,
  properties: (column: number, row: number) => MapFeature['properties']
) {
  return Array.from({length: width * height}, (_, index): MapFeature => {
    const column = index % width;
    const row = Math.floor(index / width);
    return {
      type: 'Feature',
      geometry: {type: 'Point', coordinates: [column / 100, -row / 100]},
      properties: properties(column, row)
    };
  });
}

function getTool(id: string) {
  const tool = processingTools.find(item => item.id === id);
  if (!tool?.engines?.CPU || !tool.engines.WebGPU) throw new Error(id + ' must offer both engines');
  return {...tool, cpu: tool.engines.CPU};
}

const INTERPOLATION_SETTINGS = {field: 'value', resolution: 2, radius: 10, minimum: 1};
const LIGHTING = {field: 'value', display: 'Hillshade', zFactor: 1, azimuth: 270, altitude: 0};
const BAND_SETTINGS = {field: 'first', second: 'second'};
const SENTINEL = -9999.9;
const MANUAL_SPHERICAL = {
  neighbors: 2,
  manual: true,
  model: 'spherical',
  range: 10,
  sill: 0,
  nugget: 1
};

test.each([
  ['idw-surface', false],
  ['kriging-with-diagnostics', true]
] as const)('%s publishes a lattice whose float32 estimates survive a decimal Filter', async (id, kriging) => {
  const settings: ToolRun['values'] = {
    ...INTERPOLATION_SETTINGS,
    resolution: 4,
    ...(kriging ? MANUAL_SPHERICAL : {power: 2, fade: false})
  };
  const run = createRun([point(0, 0, 0.7), point(0.03125, 0.03125, 0.7)], settings);
  const interpolation = await getTool(id).run({...run, engine: 'CPU'});
  expect(interpolation.features).toHaveLength(16);
  expect(interpolation.features.map(feature => feature.properties['Estimate'])).toEqual(
    Array(16).fill(Math.fround(0.7))
  );
  const layer = createLayer(interpolation, 'prediction');
  const rasterInput = {
    layer,
    layers: [layer],
    kind: layer.kind,
    rows: interpolation.features.map((_, index) => index)
  };
  const grid = getGrid(rasterInput);
  expect(grid.firstCenter).toEqual([0.00390625, 0.02734375]);
  expect(grid.float32Bands).toEqual(kriging ? ['Estimate', 'Variance'] : ['Estimate']);
  expect(getRasterBandPrecision(grid, 'Estimate')).toBe(true);
  expect(getRasterBandPrecision(grid, 'Standard error')).toBeUndefined();
  expect(getRasterBandPrecision(grid, 'Sample count')).toBeUndefined();

  const filter = processingTools.find(tool => tool.id === 'filter')!;
  const filtered = await filter.run({
    ...rasterInput,
    engine: 'CPU',
    signal: run.signal,
    values: {field: 'Estimate', operator: 'atLeast', value: '0.7'}
  });
  expect(filtered.features).toEqual(interpolation.features);
});

test.each([
  ['idw-surface', {power: 2}],
  ['kriging-with-diagnostics', MANUAL_SPHERICAL]
] as const)('%s rejects coincident packed cell centers', async (id, values) => {
  const run = createRun([point(100, 32, 10), point(100 + 2 ** -17, 32 + 2 ** -18, 20)], {
    ...INTERPOLATION_SETTINGS,
    ...values,
    resolution: 48
  });
  await expect(getTool(id).cpu.run(run)).rejects.toThrow(
    /share a center at float32 precision.*coarser resolution/
  );
});

test('IDW uses geographic distances, power, and the optional modified Shepard taper', async () => {
  const {cpu} = getTool('idw-surface');
  const run = createRun([point(0, 0, 10), point(0.03125, 0.03125, 30)], {
    ...INTERPOLATION_SETTINGS,
    power: 2
  });
  const surface = await cpu.run(run);
  expect(surface.features[1].properties['Estimate']).toBeCloseTo(28, 4);
  expect(surface.features[1].properties['Sample count']).toBe(2);
  const tapered = await cpu.run({...run, values: {...run.values, radius: 4, fade: true}});
  expect(tapered.features[1].properties['Estimate']).toBeCloseTo(29.9715, 2);
  expect(tapered.features[1].properties['Sample count']).toBe(2);
  const limited = await cpu.run({...run, values: {...run.values, radius: 2}});
  expect(limited.features.map(({properties}) => properties['Estimate'])).toEqual([
    null,
    30,
    10,
    null
  ]);
  expect(limited.features.map(({properties}) => properties['Sample count'])).toEqual([0, 1, 1, 0]);
  expect(limited.summary?.[0]).toEqual({label: 'Supported cells', value: '2 / 4'});
});

test('IDW uses the first exact coincident sample, bypassing minimum support', async () => {
  const {cpu} = getTool('idw-surface');
  const result = await cpu.run(
    createRun(
      [
        point(0, 0, 10),
        point(0.0078125, 0.0234375, 40),
        point(0.0078125, 0.0234375, 60),
        point(0.03125, 0.03125, 30)
      ],
      {...INTERPOLATION_SETTINGS, radius: 0, minimum: 3, power: 2, fade: true}
    )
  );
  expect(result.features[0].properties).toMatchObject({Estimate: 40, 'Sample count': 2});
  expect(result.features[1].properties).toMatchObject({Estimate: null, 'Sample count': 0});
});

test('ordinary kriging coalesces coincident samples and computes leave-one-out variance', async () => {
  const {cpu} = getTool('kriging-with-diagnostics');
  const result = await cpu.run(
    createRun(
      [
        point(0, 0, 10),
        point(0.0078125, 0.0234375, 40),
        point(0.0078125, 0.0234375, 60),
        point(0.03125, 0.03125, 30),
        point(1, 1, null)
      ],
      {
        ...INTERPOLATION_SETTINGS,
        minimum: 2,
        neighbors: 4,
        manual: true,
        model: 'spherical',
        range: 10,
        sill: 0,
        nugget: 1
      }
    )
  );
  expect(result.features[0].properties).toMatchObject({
    Estimate: 50,
    Variance: 0,
    'Standard error': 0
  });
  expect(result.features[1].properties).toMatchObject({
    Estimate: 30,
    Variance: Math.fround(4 / 3)
  });
  expect(result.features[1].properties['Standard error']).toBeCloseTo(Math.sqrt(4 / 3), 6);
  expect(result.table?.map(row => row['Held-out estimate'])).toEqual([40, 60, 40, 30]);
  expect(result.table?.map(row => row['Variance'])).toEqual([1.5, 0, 0, 1.5]);
  expect(result.summary).toContainEqual({label: 'Held-out predictions', value: '4 / 4'});
  expect(result.summary).toContainEqual({label: 'Standardized errors', value: 2});
  expect(result.summary).toContainEqual({label: 'Candidate-visit upper bound', value: 32});
  expect(result.source).toContain('1 skipped');
});

test('kriging reports unresolved raster cells separately from unsupported held-out predictions', async () => {
  const {cpu} = getTool('kriging-with-diagnostics');
  const run = createRun([point(0, 0, 10), point(0.00006364, 0.00006364, 20)], {
    ...INTERPOLATION_SETTINGS,
    minimum: 2,
    neighbors: 2,
    manual: true,
    model: 'gaussian',
    range: 50,
    sill: 1,
    nugget: 0
  });
  await expect(cpu.run(run)).rejects.toThrow(/4 cells had numerically unresolved kriging systems/);
  const result = await cpu.run({...run, values: {...run.values, nugget: 0.1}});
  expect(result.summary).toContainEqual({label: 'Numerically unresolved raster cells', value: 0});
  expect(result.summary).toContainEqual({
    label: 'Raster cells lacking support or valid settings',
    value: 0
  });
  expect(result.table?.map(row => row['Held-out estimate'])).toEqual([null, null]);
});

test('terrain measures a west-facing ramp up to the one-sided border and marks missing neighbors', async () => {
  const {cpu} = getTool('terrain-derivatives');
  const samples = raster(5, 5, (column, row) => ({
    value: column === 2 && row === 0 ? Math.fround(SENTINEL) : column * 1113.194908
  }));
  const run = createRun(samples, {...LIGHTING, noDataValue: SENTINEL});
  const result = await cpu.run(run);
  const cellValues = result.features.map(({properties}) => properties);
  for (const index of [0, 4, 12, 20, 24]) {
    expect(cellValues[index]['Slope']).toBeCloseTo(45, 3);
    expect(cellValues[index]['Aspect']).toBe(270);
    expect(cellValues[index]['Hillshade']).toBeCloseTo(Math.SQRT1_2, 5);
  }
  expect(cellValues[7]).toMatchObject({Slope: null, Aspect: null, Hillshade: null});
  expect(result.summary?.[0].value).toContain('"float32Bands":["Aspect","Hillshade","Slope"]');

  const flat = await cpu.run(
    createRun(
      raster(3, 3, () => ({value: 10})),
      {...LIGHTING, altitude: 30}
    )
  );
  expect(flat.features[0].properties).toMatchObject({Slope: 0, Aspect: -1, Hillshade: 0.5});
});

test.each([
  ['normalizedDifference', -0.5],
  ['subtract', -4],
  ['divide', 1 / 3],
  ['multiply', 12],
  ['add', 8],
  ['absoluteDifference', 4],
  ['minimum', 2],
  ['maximum', 6]
])('band math computes %s cell by cell', async (operation, answer) => {
  const {cpu} = getTool('band-math');
  const field = operation === 'normalizedDifference' ? 'Normalized difference' : 'Band result';
  const result = await cpu.run(
    createRun(
      raster(2, 2, () => ({first: 2, second: 6})),
      {
        ...BAND_SETTINGS,
        operation
      }
    )
  );
  expect(result.features.map(({properties}) => properties[field])).toEqual(
    Array(4).fill(Math.fround(answer))
  );
});

test('band math keeps zero denominators missing before classification', async () => {
  const {cpu} = getTool('band-math');
  const pixels = raster(2, 2, column => ({first: 2, second: column ? 2 : -2}));
  const result = await cpu.run(
    createRun(pixels, {
      ...BAND_SETTINGS,
      operation: 'normalizedDifference',
      classify: true,
      threshold: -1
    })
  );
  expect(result.features.map(({properties}) => properties['Mask'])).toEqual([null, 1, null, 1]);
});

test('band math clamps median borders, selects the upper rank, and keeps the missing center', async () => {
  const {cpu} = getTool('band-math');
  const values = [1, 9, Math.fround(SENTINEL), 2, 3, 8, 4, 7, 6];
  const result = await cpu.run(
    createRun(
      raster(3, 3, (column, row) => ({
        first: values[row * 3 + column],
        second: 0
      })),
      {...BAND_SETTINGS, operation: 'subtract', median: true, noDataValue: SENTINEL}
    )
  );
  const band = result.features.map(({properties}) => properties['Band result']);
  expect(band[0]).toBe(2);
  expect(band[4]).toBe(6);
  expect(band[2]).toBeNull();
});

test('band math preserves float32 threshold equality and missing gaps across worker input', async () => {
  const tool = getTool('band-math');
  const threshold = 0.3;
  const samples = [threshold, 0.5, Math.fround(SENTINEL), 0.31, 0.29, 0.5, 0.31, 0.1, 0.3];
  const run = createRun(
    raster(3, 3, (column, row) => ({
      first: samples[row * 3 + column],
      second: 0
    })),
    {
      ...BAND_SETTINGS,
      operation: 'subtract',
      median: false,
      classify: true,
      threshold,
      noDataValue: SENTINEL
    }
  );
  run.rows = [0, 2, 3, 4, 8];
  const restored = restoreWorkerInput(structuredClone(projectWorkerInput(tool, run)));
  const result = await tool.cpu.run({...restored, signal: run.signal});
  expect(result.features.map(({properties}) => properties['Mask'])).toEqual([0, null, 1, 0, 0]);
  expect(result.summary?.[0].value).toContain('"float32Bands":["Mask"]');
  const registryResult = await tool.run({...run, engine: 'CPU'});
  expect(registryResult.features).toEqual(result.features);
  expect(registryResult.summary?.[0]).toEqual({label: 'Engine', value: 'CPU'});
});

test('automatic band math falls back to CPU and names the engine that ran', async () => {
  const tool = getTool('band-math');
  const run = createRun(
    raster(2, 2, () => ({first: 2, second: 6})),
    {...BAND_SETTINGS, operation: 'add', median: false, classify: false}
  );
  expect(tool.engine).toBe('WebGPU');
  const device = new NullDevice({});
  try {
    const result = await tool.run({...run, device});
    expect(result.features.map(({properties}) => properties['Band result'])).toEqual([8, 8, 8, 8]);
    expect(result.summary?.slice(0, 2)).toEqual([
      {label: 'Engine', value: 'CPU'},
      {label: 'Engine selection', value: 'WebGPU unavailable. Ran on CPU.'}
    ]);
    await expect(tool.run({...run, device, engine: 'WebGPU'})).rejects.toThrow(
      'WebGPU is unavailable.'
    );
  } finally {
    device.destroy();
  }
});

test('CPU engines report progress and honor cancellation during computation', async () => {
  const {cpu} = getTool('idw-surface');
  const run = createRun([point(0, 0, 10), point(0.03125, 0.03125, 30)], {
    ...INTERPOLATION_SETTINGS,
    power: 2
  });
  const progress: number[] = [];
  await cpu.run({...run, progress: fraction => progress.push(fraction)});
  expect(progress).toEqual([0, 1]);

  const controller = new AbortController();
  const reason = new Error('Cancel raster processing');
  await expect(
    getTool('terrain-derivatives').cpu.run({
      ...createRun(
        raster(3, 3, column => ({value: column})),
        LIGHTING
      ),
      signal: controller.signal,
      progress: () => controller.abort(reason)
    })
  ).rejects.toBe(reason);
});
