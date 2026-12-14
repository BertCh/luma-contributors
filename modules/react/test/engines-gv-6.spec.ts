// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it, vi} from 'vitest';
import {getFeatureBounds, joinPointCounts} from '../src/map/features';
import {EARTH_CIRCUMFERENCE_METERS} from '../src/map/projection';
import {columnLink, type ColumnLink} from '../src/workspace/processing/gpu/column-link';
import grid from '../src/workspace/processing/gpu/grid';
import lag from '../src/workspace/processing/gpu/lag';
import rank from '../src/workspace/processing/gpu/rank';
import standardize from '../src/workspace/processing/gpu/standardize';
import suitability from '../src/workspace/processing/gpu/suitability';
import {gridPolygon} from '../src/workspace/processing/raster-grid';
import {getResultEngine, processingTools, runTool} from '../src/workspace/processing/registry';
import type {ToolImplementation, ToolRun, ToolValues} from '../src/workspace/processing/types';
import {vectorTools} from '../src/workspace/processing/vector';
import {runResidentTool} from '../src/workspace/resident-result';
import {createLayer, type MapDataset, type MapLayer} from '../src/workspace/session';

function points(records: readonly (readonly [number, number, number | null, (number | null)?])[]) {
  return createLayer(
    {
      name: 'Observations',
      features: records.map(([longitude, latitude, reading, comparison]) => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [longitude, latitude]},
        properties: {reading, comparison: comparison ?? null}
      }))
    },
    'observations'
  );
}

function toolInput(
  layer: MapLayer,
  values: ToolValues,
  device: Device,
  rows = layer.features.map((_, index) => index)
): ToolRun {
  return {
    layer,
    rows,
    kind: layer.kind,
    layers: [layer],
    values,
    device,
    signal: new AbortController().signal
  };
}

async function sharedDevice() {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('GV-6 engine comparisons require a WebGPU device.');
  return device;
}

async function compare(id: string, engine: ToolImplementation, input: ToolRun) {
  const cpu = vectorTools.find(tool => tool.id === id);
  if (!cpu) throw new Error('Missing CPU tool ' + id);
  const expected = await cpu.run({...input, engine: 'CPU', device: undefined});
  const actual = await engine.run({...input, engine: 'WebGPU'});
  expect(actual.name).toBe(expected.name);
  expect(actual.style).toEqual(expected.style);
  expect(actual.summary?.filter(item => item.label !== 'float32Fields') ?? []).toEqual(
    expected.summary ?? []
  );
  const roundedField = ['rank', 'standardize', 'lag', 'suitability'].includes(id)
    ? actual.style?.field
    : undefined;
  expect(actual.summary?.filter(item => item.label === 'float32Fields') ?? []).toEqual(
    roundedField ? [{label: 'float32Fields', value: JSON.stringify([roundedField])}] : []
  );
  expect(actual.source).toContain('WebGPU');
  for (const contributor of engine.contributors ?? []) expect(actual.source).toContain(contributor);
  return {expected, actual};
}

function column(dataset: MapDataset, field = dataset.style?.field ?? '') {
  return dataset.features.map(feature => feature.properties[field]);
}

function gridCells(dataset: MapDataset) {
  return dataset.features.map(feature => ({
    bounds: getFeatureBounds([feature]),
    count: feature.properties['count']
  }));
}

it('retains mixed fill precision through Toolbox, linked and resident publication and reopening', async () => {
  const device = await sharedDevice();
  const tool = (id: string) => {
    const selected = processingTools.find(item => item.id === id);
    if (!selected) throw new Error('Missing registered tool ' + id);
    return selected;
  };
  const source = createLayer(
    {
      name: 'Surface with gaps',
      features: [0.7, null, Math.fround(0.7), null].map((value, index) => ({
        type: 'Feature',
        geometry: gridPolygon([0, 0, 2, 2], 2, 2, index),
        properties: {value, reading: index + 1, comparison: 4 - index, cell: index}
      }))
    },
    'surface'
  );
  const fill = await runTool(tool('raster-fill'), {
    ...toolInput(source, {field: 'value', minimum: 1, passes: 2}, device),
    engine: 'WebGPU'
  });
  expect(column(fill, 'Filled')).toEqual([
    0.7,
    Math.fround(0.7),
    Math.fround(0.7),
    Math.fround(0.7)
  ]);
  const grid = fill.summary?.find(item => item.label === 'grid');
  expect(JSON.parse(String(grid?.value)).float32Cells.Filled).toEqual([1, 3]);
  const layer = createLayer(fill, 'filled');
  const run = {...toolInput(layer, {field: 'reading'}, device), engine: 'WebGPU' as const};
  const published: MapDataset[] = [
    await runTool(tool('rank'), run),
    await runTool(tool('standardize'), run),
    await runTool(tool('lag'), {...run, values: {...run.values, meters: 230_000}}),
    await runTool(tool('suitability'), {
      ...run,
      values: {
        first: 'reading',
        second: 'comparison',
        firstWeight: 50,
        invertFirst: false,
        invertSecond: false
      }
    })
  ];

  const link: ColumnLink = {field: 'Rank · reading'};
  const linkedRank = await runTool(tool('rank'), {...run, [columnLink]: link});
  const rankedLayer = createLayer(linkedRank, 'ranked-link');
  const linked = await runTool(tool('standardize'), {
    ...toolInput(rankedLayer, {field: link.field}, device),
    engine: 'WebGPU',
    [columnLink]: link
  });
  expect(linked.summary).toContainEqual({label: 'Input', value: 'GPU rank buffer'});
  published.push(linkedRank, linked);

  for (const id of ['rank', 'standardize']) {
    const resident = await runResidentTool(tool(id), run);
    try {
      published.push(await resident.materialize());
    } finally {
      resident.destroy();
    }
  }
  for (const [index, result] of published.entries()) {
    expect(result.summary).toContainEqual(grid);
    const reopened = createLayer(JSON.parse(JSON.stringify(result)), 'reopened-' + index);
    for (const engine of ['CPU', 'WebGPU'] as const) {
      const filtered = await runTool(tool('filter'), {
        ...toolInput(reopened, {field: 'Filled', operator: 'atLeast', value: '0.7'}, device),
        engine
      });
      expect(getResultEngine(filtered)).toBe(engine);
      expect(column(filtered, 'cell')).toEqual([0, 1, 2, 3]);
    }
  }
}, 120000);

it('counts every point in the CPU latitude bands and publishes in geographic order', async () => {
  const layer = createLayer(
    {
      name: 'Bands',
      features: [
        {type: 'Feature', geometry: {type: 'Point', coordinates: [-1, 0]}, properties: {}},
        {
          type: 'Feature',
          geometry: {
            type: 'MultiPoint',
            coordinates: [
              [0, -1],
              [1, -2]
            ]
          },
          properties: {}
        },
        {type: 'Feature', geometry: {type: 'Point', coordinates: [1, 1]}, properties: {}}
      ]
    },
    'bands'
  );
  const meters = EARTH_CIRCUMFERENCE_METERS / 8;
  const input = toolInput(layer, {meters}, await sharedDevice());
  const {expected, actual} = await compare('grid', grid, {
    ...input,
    outputLimits: {rows: 2, cells: 6, estimatedBytes: 224}
  });
  const cpuCells = gridCells(expected);
  const gpuCells = gridCells(actual);
  expect(gpuCells).toEqual([cpuCells[1], cpuCells[0]]);
  expect(column(actual, 'count')).toEqual([2, 2]);
  expect(gpuCells[1].bounds?.[1]).toBe(0);
}, 120000);

it('counts a point on the rounded side of an otherwise exact CPU grid edge', async () => {
  const layer = points([[0, -0.0000001, null]]);
  const meters = EARTH_CIRCUMFERENCE_METERS / 8;
  const {expected, actual} = await compare(
    'grid',
    grid,
    toolInput(layer, {meters}, await sharedDevice())
  );
  expect(gridCells(expected)[0].bounds?.[3]).toBe(0);
  expect(gridCells(actual)[0].bounds?.[1]).toBe(0);
  expect(column(actual, 'count')).toEqual([1]);
}, 120000);

it('shows that longitude rounding can change an originating point’s spatial join', async () => {
  const layer = points([[18, 49, null]]);
  const {expected, actual} = await compare(
    'grid',
    grid,
    toolInput(layer, {meters: 1000}, await sharedDevice())
  );
  expect(column(actual, 'count')).toEqual([1]);
  expect(joinPointCounts(expected.features, layer.features)[0].properties['count']).toBe(1);
  expect(joinPointCounts(actual.features, layer.features)[0].properties['count']).toBe(0);
}, 120000);

it('publishes one-based midranks with nulls and distinct binary64 keys', async () => {
  const device = await sharedDevice();
  const basic = points([
    [0, 0, 10],
    [1, 0, 3],
    [2, 0, 3],
    [3, 0, null],
    [4, 0, -1]
  ]);
  const {expected, actual} = await compare(
    'rank',
    rank,
    toolInput(basic, {field: 'reading'}, device, [3, 0, 2, 4, 1])
  );
  expect(column(actual)).toEqual([null, 4, 2.5, 1, 2.5]);
  expect(actual.features).toEqual(expected.features);

  const close = points([
    [0, 0, 0],
    [1, 0, 1],
    [2, 0, 1 + 2 ** -40],
    [3, 0, 2]
  ]);
  const distinct = await compare('rank', rank, toolInput(close, {field: 'reading'}, device));
  expect(column(distinct.expected)).toEqual([1, 2, 3, 4]);
  expect(column(distinct.actual)).toEqual(column(distinct.expected));

  const run = toolInput(close, {field: 'reading'}, device);
  const rankTool = processingTools.find(tool => tool.id === 'rank');
  const filterTool = processingTools.find(tool => tool.id === 'filter');
  if (!rankTool || !filterTool) throw new Error('Missing registered Rank or Filter tool.');
  const resident = await runResidentTool(rankTool, {...run, engine: 'WebGPU'});
  let materialized: MapDataset;
  try {
    materialized = await resident.materialize();
  } finally {
    resident.destroy();
  }
  expect(column(materialized)).toEqual(column(distinct.actual));
  const link: ColumnLink = {field: distinct.actual.name};
  const linked = await rank.run({...run, [columnLink]: link});
  expect(column(linked)).toEqual(column(distinct.actual));
  expect(link.standardized).toHaveLength(4);
  expect(link.standardized?.[0]).toBeCloseTo(-3 / Math.sqrt(5), 6);
  expect(link.standardized?.[3]).toBeCloseTo(3 / Math.sqrt(5), 6);

  const values = {field: link.field, operator: 'atLeast', value: '1.00000001'};
  for (const [dataset, expected] of [
    [distinct.expected, [1, 2, 3, 4]],
    [distinct.actual, [1, 2, 3, 4]],
    [linked, [1, 2, 3, 4]],
    [materialized, [1, 2, 3, 4]]
  ] as const) {
    const layer = createLayer(dataset, 'rank-threshold');
    for (const engine of ['CPU', 'WebGPU'] as const) {
      const filtered = await runTool(filterTool, {...toolInput(layer, values, device), engine});
      expect(column(filtered, link.field)).toEqual(expected);
    }
  }
}, 120000);

it('uses population standard deviation and keeps missing observations blank', async () => {
  const layer = points([
    [0, 0, 1],
    [1, 0, 2],
    [2, 0, 5],
    [3, 0, null]
  ]);
  const {expected, actual} = await compare(
    'standardize',
    standardize,
    toolInput(layer, {field: 'reading'}, await sharedDevice())
  );
  const cpu = column(expected);
  const gpu = column(actual);
  expect(gpu[3]).toBeNull();
  expect(gpu.slice(0, 3).some((value, index) => value !== cpu[index])).toBe(true);
  for (let index = 0; index < 3; index++) {
    const known = ([1, 2, 5][index] - 8 / 3) / (Math.sqrt(26) / 3);
    expect(Number(cpu[index])).toBeCloseTo(known, 12);
    // Population reductions and the packed observations use float32.
    expect(Math.abs(Number(gpu[index]) - known)).toBeLessThan(1e-6);
  }
}, 120000);

it('uses spherical radius weights, keeps isolates blank and preserves a zero observation', async () => {
  const device = await sharedDevice();
  const layer = points([
    [0, 0, 0],
    [0.001, 0, 8],
    [0.002, 0, null],
    [0.003, 0, 4],
    [0.1, 0, 1]
  ]);
  const {expected, actual} = await compare(
    'lag',
    lag,
    toolInput(layer, {field: 'reading', meters: 230}, device)
  );
  expect(column(actual)).toEqual([8, 2, null, 8, null]);
  expect(actual.features).toEqual(expected.features);
  expect(actual.spatialWeights?.offsets).toEqual(expected.spatialWeights?.offsets);

  const pair = points([
    [0, 0, 0.1],
    [0.001, 0, 0]
  ]);
  const rounded = await compare(
    'lag',
    lag,
    toolInput(pair, {field: 'reading', meters: 230}, device)
  );
  expect(column(rounded.expected)).toEqual([0, 0.1]);
  expect(column(rounded.actual)).toEqual([0, Math.fround(0.1)]);
}, 120000);

it('shows the float32 spherical radius boundary and refuses truncated CSR results', async () => {
  const device = await sharedDevice();
  const layer = points([
    [0, 0, 1],
    [0.0001, 0, 2],
    [179, 0, 3],
    [179.00016, 0, 4]
  ]);
  const {expected, actual} = await compare(
    'lag',
    lag,
    toolInput(layer, {field: 'reading', meters: 17.4}, device)
  );
  expect(column(expected)).toEqual([2, 1, null, null]);
  expect(column(actual)).toEqual([2, 1, 4, 3]);

  const dense = points(Array.from({length: 1002}, () => [0, 0, 1]));
  await expect(lag.run(toolInput(dense, {field: 'reading', meters: 20}, device))).rejects.toThrow(
    /capacity/i
  );
}, 120000);

it('overlays complete pairs with inversion and preserves missing values at zero weight', async () => {
  const device = await sharedDevice();
  const layer = points([
    [0, 0, 10, 200],
    [1, 0, 20, 150],
    [2, 0, 30, 100],
    [3, 0, 40, null]
  ]);
  const settings = {first: 'reading', second: 'comparison', invertFirst: true, firstWeight: 25};
  const {expected, actual} = await compare(
    'suitability',
    suitability,
    toolInput(layer, settings, device)
  );
  expect(column(actual)).toEqual([100, 50, 0, null]);
  expect(actual.features).toEqual(expected.features);
  expect(actual.source).toContain('3 complete pairs');

  const conflicting = points([
    [0, 0, 0, 0],
    [1, 0, 1, 2],
    [2, 0, 2, 1],
    [3, 0, null, 3]
  ]);
  const secondInverted = {...settings, invertFirst: false, invertSecond: true};
  const both = await compare(
    'suitability',
    suitability,
    toolInput(conflicting, secondInverted, device)
  );
  expect(column(both.expected)).toEqual([75, 12.5, 62.5, null]);
  expect(column(both.actual)).toEqual(column(both.expected));

  const secondOnly = await compare(
    'suitability',
    suitability,
    toolInput(conflicting, {...secondInverted, firstWeight: 0}, device)
  );
  expect(column(secondOnly.expected)).toEqual([100, 0, 50, null]);
  expect(column(secondOnly.actual)).toEqual(column(secondOnly.expected));

  const constant = points([
    [0, 0, 0, 4],
    [1, 0, 1, 4],
    [2, 0, 3, 4],
    [3, 0, 10, null]
  ]);
  const rounded = await compare(
    'suitability',
    suitability,
    toolInput(constant, {...settings, firstWeight: 100, invertFirst: false}, device)
  );
  const cpu = column(rounded.expected);
  const gpu = column(rounded.actual);
  expect(gpu).toEqual([0, expect.any(Number), 100, null]);
  expect(gpu[1]).not.toBe(cpu[1]);
  expect(Math.abs(Number(gpu[1]) - Number(cpu[1]))).toBeLessThan(1e-5);
}, 120000);

it('rejects empty selections and honors cancellation without destroying the borrowed device', async () => {
  const device = await sharedDevice();
  const destroy = vi.spyOn(device, 'destroy');
  try {
    const layer = points([
      [0, 0, 0, 1],
      [1, 0, 1, 0]
    ]);
    const values = {
      field: 'reading',
      meters: 20,
      first: 'reading',
      second: 'comparison',
      firstWeight: 50
    };
    for (const [id, engine] of Object.entries({grid, rank, standardize, lag, suitability})) {
      const cpu = vectorTools.find(tool => tool.id === id)!;
      const input = toolInput(layer, values, device, []);
      await expect(cpu.run(input)).rejects.toThrow('Select at least one feature.');
      await expect(engine.run(input)).rejects.toThrow('Select at least one feature.');
    }
    const controller = new AbortController();
    const progress = vi.fn(() => controller.abort());
    await expect(
      rank.run({...toolInput(layer, values, device), signal: controller.signal, progress})
    ).rejects.toMatchObject({name: 'AbortError'});
    expect(progress).toHaveBeenCalled();
    expect(destroy).not.toHaveBeenCalled();
    expect(device.isLost).toBe(false);
  } finally {
    destroy.mockRestore();
  }
}, 120000);
