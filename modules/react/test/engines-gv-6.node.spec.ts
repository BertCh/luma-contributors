// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core/api';
import {NullDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/api';
import {GPUGather} from '@luma.gl/graph/gpu-primitives';
import {GPUPartitionWindows} from '@luma-contributors/analysis/dataframe-analysis';
import {GPURasterArithmetic} from '@luma-contributors/analysis/raster-analysis';
import {expect, it, vi} from 'vitest';
import earthquakes from '../../../website/src/gpu/data/japan-earthquakes.json';
import {getFeatureBounds} from '../src/map/features';
import {EARTH_CIRCUMFERENCE_METERS} from '../src/map/projection';
import {checkColumnCapacity, publishColumn} from '../src/workspace/processing/gpu/column-graph';
import {packLagObservations} from '../src/workspace/processing/gpu/column-lag';
import {columnLink} from '../src/workspace/processing/gpu/column-link';
import {packRankInput} from '../src/workspace/processing/gpu/column-rank';
import {packStandardizationInput} from '../src/workspace/processing/gpu/column-standardize';
import grid, {assembleGridBand, planGridBands} from '../src/workspace/processing/gpu/grid';
import lag from '../src/workspace/processing/gpu/lag';
import * as positionPacking from '../src/workspace/processing/gpu/pack';
import rank from '../src/workspace/processing/gpu/rank';
import standardize from '../src/workspace/processing/gpu/standardize';
import suitability, {
  packSuitability,
  publishSuitability
} from '../src/workspace/processing/gpu/suitability';
import {gridPolygon} from '../src/workspace/processing/raster-grid';
import {getResultEngine, processingTools, runTool} from '../src/workspace/processing/registry';
import type {ToolRun} from '../src/workspace/processing/types';
import {runResidentTool} from '../src/workspace/resident-result';
import {createLayer} from '../src/workspace/session';

const layer = createLayer(
  {
    name: 'Observations',
    features: [-2, 0, 6, 9].map((reading, index) => ({
      type: 'Feature',
      geometry: {type: 'Point', coordinates: [0, index - 2]},
      properties: {reading: index === 3 ? null : reading, comparison: index * 10}
    }))
  },
  'observations'
);

function input(rows: number[] = [2, 3, 1, 0]): ToolRun {
  return {
    layer,
    layers: [layer],
    rows,
    kind: layer.kind,
    values: {field: 'reading', meters: 20, first: 'reading', second: 'comparison', firstWeight: 60},
    signal: new AbortController().signal
  };
}

function mockDevice(bindingLimit = 128 * 1024 * 1024) {
  return {
    type: 'webgpu',
    isLost: false,
    limits: {maxStorageBufferBindingSize: bindingLimit, maxBufferSize: bindingLimit},
    createBuffer: vi.fn(),
    destroy: vi.fn()
  } as unknown as Device;
}

it('packs selected row order and distinguishes valid zeros from null rows', () => {
  const run = input();
  const {upper, lower} = packRankInput(run);
  // 6, missing, 0, -2 in order-preserving binary64 keys.
  expect([...upper]).toEqual([0xc0180000, 0xffffffff, 0x80000000, 0x3fffffff]);
  expect([...lower]).toEqual([0, 0, 0, 0xffffffff]);
  expect([...packStandardizationInput(run)]).toEqual([1, NaN, 0.25, 0]);
  expect(packLagObservations(run)).toEqual({
    values: Float32Array.of(6, 1, 0, 0, 0, 1, -2, 1),
    mask: Uint32Array.of(1, 0, 1, 1)
  });
});

it('packs only complete pairs and publishes scores on the original features', () => {
  const run = input();
  const packed = packSuitability(run);
  expect([...packed.stack]).toEqual([2, NaN, 0.5, 0, 1.25, NaN, 0.625, 0]);
  expect(packed.completeCount).toBe(3);
  const dataset = publishSuitability(run, packed, [100, NaN, 35, 0]);
  expect(dataset.features.map(feature => feature.properties['suitabilityScore'])).toEqual([
    100,
    null,
    35,
    0
  ]);
  expect(dataset.features.map(feature => feature.geometry)).toEqual(
    run.rows.map(row => layer.features[row].geometry)
  );
  expect(dataset.source).toContain('3 complete pairs');
  expect(dataset.source).toContain('WebGPU (GPUWeightedOverlay)');
});

it('plans disjoint encoded latitude bands and assembles only occupied cells', () => {
  const {positions} = positionPacking.packPointPositions(input(), [0, -90]);
  const {bands, height} = planGridBands(positions, EARTH_CIRCUMFERENCE_METERS / 8);
  expect(height).toBe(4);
  expect(bands.map(band => band.row)).toEqual([1, 2]);
  expect(bands[0].bounds[3]).toBeLessThan(90);
  expect(bands[1].bounds[1]).toBe(90);
  const features = assembleGridBand(bands[1], height, Uint32Array.of(0, 3, 0));
  expect(features).toHaveLength(1);
  expect(features[0].properties).toEqual({count: 3});
  expect(getFeatureBounds(features)[1]).toBe(0);
});

function pointInput(positions: number[][], meters: number): ToolRun {
  const points = createLayer(
    {
      name: 'Grid input',
      features: positions.map(coordinates => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates},
        properties: {}
      }))
    },
    'grid-input'
  );
  return {
    ...input(positions.map((_, index) => index)),
    layer: points,
    layers: [points],
    kind: points.kind,
    values: {meters}
  };
}

function earthquakeInput() {
  const {
    bounds: [west, south, east, north],
    data
  } = earthquakes;
  const bytes = Uint8Array.from(atob(data), byte => byte.charCodeAt(0));
  const values = new DataView(bytes.buffer);
  const points = Array.from({length: bytes.length / 8}, (_, index) => [
    west + ((east - west) * values.getUint16(index * 8, true)) / 10000,
    south + ((north - south) * values.getUint16(index * 8 + 2, true)) / 10000
  ]);
  return pointInput(points, 1000);
}

it.each([
  {
    name: 'two points thirty degrees apart',
    getRun: () =>
      pointInput(
        [
          [0, 0],
          [0, 30]
        ],
        10000
      )
  },
  {name: 'the Japanese earthquake sample', getRun: earthquakeInput}
])('falls back to CPU for $name and explains an explicit WebGPU refusal', async ({getRun}) => {
  const tool = processingTools.find(item => item.id === 'grid');
  if (!tool) throw new Error('Missing registered grid tool.');
  const run = getRun();
  const device = mockDevice();
  await expect(runTool(tool, {...run, device, engine: 'WebGPU'})).rejects.toThrow(
    /256 latitude band.*choose the CPU engine/i
  );
  const automatic = await runTool(tool, {...run, device});
  expect(getResultEngine(automatic)).toBe('CPU');
  expect(
    automatic.features.reduce((total, feature) => total + Number(feature.properties['count']), 0)
  ).toBe(run.rows.length);
  expect(automatic.summary).toContainEqual({
    label: 'Engine selection',
    value: 'WebGPU does not support these inputs. Ran on CPU.'
  });
  expect(device.createBuffer).not.toHaveBeenCalled();
});

it('preflights point location, point-band work, and dense cell limits', () => {
  const positions = createLayer(
    {
      name: 'Multipart',
      features: [
        {
          type: 'Feature',
          geometry: {type: 'MultiPoint', coordinates: Array.from({length: 100_001}, () => [0, 0])},
          properties: {}
        }
      ]
    },
    'multipart'
  );
  const multipart = {...input([0]), layer: positions, layers: [positions], values: {meters: 1000}};
  const work = pointInput([...Array.from({length: 40_000}, () => [0, 0]), [0, 2]], 1000);
  const denseCells = pointInput(
    [
      [-170, 0],
      [170, 1]
    ],
    1000
  );
  for (const {run, issue} of [
    {run: multipart, issue: /100,000 point location/},
    {run: work, issue: /8,000,000 point-band/},
    {run: denseCells, issue: /1,000,000 grid cell/}
  ]) {
    expect(grid.supports(run)).toBe(false);
    expect(() => grid.supports({...run, engine: 'WebGPU'})).toThrow(issue);
  }
});

it('publishes row-aligned column results without changing the input fields', () => {
  const weights = {offsets: Uint32Array.of(0, 1, 1, 2, 2), neighbors: Uint32Array.of(2, 0)};
  const dataset = publishColumn(input(), 'lag', [0, NaN, 6, NaN], weights);
  const field = 'Neighbor mean (20 m) · reading';
  expect(dataset.name).toBe(field);
  expect(dataset.spatialWeights).toBe(weights);
  expect(dataset.features.map(feature => feature.properties[field])).toEqual([0, null, 6, null]);
  expect(layer.features.every(feature => !(field in feature.properties))).toBe(true);
  expect(dataset.source).toContain('WebGPU (GPUNeighborSearch + GPUSpatialLag)');
});

it('rejects unsupported input and capacity before allocating WebGPU storage', async () => {
  const device = mockDevice(16);
  await expect(rank.run({...input(), device})).rejects.toThrow(/16-byte WebGPU storage binding/);
  await expect(standardize.run({...input(), device})).rejects.toThrow(
    /16-byte WebGPU storage binding/
  );
  await expect(suitability.run({...input(), device})).rejects.toThrow(
    /16-byte WebGPU storage binding/
  );
  await expect(
    grid.run({...input(), values: {meters: EARTH_CIRCUMFERENCE_METERS / 8}, device})
  ).rejects.toThrow(/16-byte WebGPU storage binding/);
  await expect(lag.run({...input(), device})).rejects.toThrow(/16-byte WebGPU storage binding/);
  await expect(
    lag.run({...input(), values: {field: 'reading', meters: 16}, device})
  ).rejects.toThrow(/choose the CPU engine/i);
  expect(lag.supports({...input(), values: {meters: 17 - 0.00000001}})).toBe(true);
  expect(lag.supports({...input(), values: {meters: 16}})).toBe(false);
  expect(device.createBuffer).not.toHaveBeenCalled();
  expect(() => checkColumnCapacity(device, 'Test', 11, 10, 4, 8)).toThrow(/10 rows limit/);
  expect(() => checkColumnCapacity(device, 'Test', 1, 10, 4, 129 * 1024 * 1024)).toThrow(/128 MiB/);
  expect(() => planGridBands(Float32Array.of(0, 89, 0, 92), 100)).toThrow(/256 latitude band/);
});

it('requires a borrowed device and preserves CPU-style validation for missing observations', async () => {
  for (const engine of [grid, lag, rank, standardize, suitability]) {
    await expect(engine.run(input())).rejects.toThrow(/shared WebGPU device/);
  }
  expect(() => packRankInput(input([3]))).toThrow(/No defined results/);
  expect(() => packStandardizationInput(input([3, 1]))).toThrow(/different values/);
  expect(() => packSuitability(input([3]))).toThrow(/No rows have values for both criteria/);
});

function createDeclarationDevice() {
  const device = new NullDevice({});
  Object.defineProperty(device, 'type', {value: 'webgpu'});
  Object.assign(device.limits, {
    maxBufferSize: 128 * 1024 * 1024,
    maxStorageBufferBindingSize: 128 * 1024 * 1024,
    maxComputeWorkgroupsPerDimension: 65_535,
    maxComputeInvocationsPerWorkgroup: 256,
    maxComputeWorkgroupSizeX: 256,
    maxComputeWorkgroupStorageSize: 16_384,
    maxStorageBuffersPerShaderStage: 8,
    minStorageBufferOffsetAlignment: 256
  });
  return device;
}

function writeRankCounts(buffer: Buffer, counts: number[]) {
  if (buffer.id === 'moran-ascending-count') buffer.write(Uint32Array.of(counts[0]));
  if (buffer.id === 'moran-descending-count') buffer.write(Uint32Array.of(counts[1]));
}

function mockGraphCompilation(device?: NullDevice, counts = [4, 4]) {
  if (device) {
    const createBuffer = device.createBuffer.bind(device);
    vi.spyOn(device, 'createBuffer').mockImplementation(properties => {
      const buffer = createBuffer(properties);
      writeRankCounts(buffer, counts);
      return buffer;
    });
  }
  return vi.spyOn(GPUCommandGraph.prototype, 'compileAsync').mockResolvedValue({
    encode() {},
    destroy() {}
  } as unknown as CompiledGPUCommandGraph);
}

it('charges only occupied grid cells against cumulative workflow limits across bands', async () => {
  const device = createDeclarationDevice();
  mockGraphCompilation();
  const createBuffer = device.createBuffer.bind(device);
  vi.spyOn(device, 'createBuffer').mockImplementation(properties => {
    const buffer = createBuffer(properties);
    if (/moran-latitude-band-\d+-counts/.test(buffer.id)) buffer.write(Uint32Array.of(0, 1, 0));
    return buffer;
  });
  const run = {
    ...pointInput(
      [
        [0, -1],
        [0, 1]
      ],
      EARTH_CIRCUMFERENCE_METERS / 8
    ),
    device
  };
  try {
    await expect(grid.run({...run, outputLimits: {rows: 1}})).rejects.toThrow(
      /1-row output budget/
    );
    await expect(grid.run({...run, outputLimits: {cells: 5}})).rejects.toThrow(
      /5-cell output budget/
    );
    await expect(grid.run({...run, outputLimits: {estimatedBytes: 223}})).rejects.toThrow(
      /output memory budget/
    );
    const tool = processingTools.find(tool => tool.id === 'grid');
    if (!tool) throw new Error('Missing registered grid tool.');
    const pack = vi.spyOn(positionPacking, 'packPointPositions');
    const result = await runTool(tool, {
      ...run,
      outputLimits: {rows: 2, cells: 6, estimatedBytes: 224}
    });
    expect(getResultEngine(result)).toBe('WebGPU');
    expect(pack).toHaveBeenCalledTimes(1);
    expect(result.features.map(feature => feature.properties['count'])).toEqual([1, 1]);
  } finally {
    vi.restoreAllMocks();
    device.destroy();
  }
});

it('builds every registered rank route from the public contributor stage', async () => {
  const device = createDeclarationDevice();
  const compile = mockGraphCompilation(device);
  const add = vi.spyOn(GPUCommandGraph.prototype, 'add');
  const windows = vi.spyOn(GPUPartitionWindows.prototype, 'getCommandNodes');
  const gather = vi.spyOn(GPUGather.prototype, 'getCommandNodes');
  const arithmetic = vi.spyOn(GPURasterArithmetic.prototype, 'getCommandNodes');
  const run = {...input(), device};
  try {
    const tool = processingTools.find(item => item.id === 'rank');
    if (!tool) throw new Error('Missing registered rank tool.');
    const routes = [
      async () => {
        const result = await runTool(tool, run);
        expect(getResultEngine(result)).toBe('WebGPU');
      },
      () => rank.run({...run, [columnLink]: {field: 'Rank · reading'}}),
      async () => {
        const result = await rank.resident(run);
        result.destroy();
      }
    ];
    for (const route of routes) {
      add.mockClear();
      windows.mockClear();
      gather.mockClear();
      arithmetic.mockClear();
      await route();
      expect(windows).toHaveBeenCalledTimes(2);
      expect(gather).toHaveBeenCalledTimes(2);
      expect(arithmetic).toHaveBeenCalledTimes(1);
      expect(add.mock.calls).not.toContainEqual([expect.objectContaining({id: 'midranks'})]);
    }
    expect(compile).toHaveBeenCalledTimes(3);
  } finally {
    vi.restoreAllMocks();
    device.destroy();
  }
});

it('filters Toolbox, linked and materialized WebGPU ranks at the same decimal threshold', async () => {
  const device = createDeclarationDevice();
  mockGraphCompilation();
  const createBuffer = device.createBuffer.bind(device);
  vi.spyOn(device, 'createBuffer').mockImplementation(properties => {
    const buffer = createBuffer(properties);
    writeRankCounts(buffer, [3, 3]);
    if (buffer.id === 'moran-column-0') buffer.write(Float32Array.of(1, 2, 3));
    return buffer;
  });
  try {
    const rankTool = processingTools.find(tool => tool.id === 'rank');
    const filterTool = processingTools.find(tool => tool.id === 'filter');
    if (!rankTool || !filterTool) throw new Error('Missing registered Rank or Filter tool.');
    const run = {...input([0, 1, 2]), device};
    const field = 'Rank · reading';
    const cpu = await runTool(rankTool, {...run, engine: 'CPU'});
    const ordinary = await runTool(rankTool, {...run, engine: 'WebGPU'});
    const linked = await runTool(rankTool, {
      ...run,
      engine: 'WebGPU',
      [columnLink]: {field}
    });
    const preview = await runResidentTool(rankTool, {...run, engine: 'WebGPU'});
    try {
      const materialized = await preview.materialize();
      expect(cpu.summary?.some(entry => entry.label === 'float32Fields')).toBe(false);
      for (const dataset of [ordinary, linked, materialized]) {
        expect(dataset.summary).toContainEqual({
          label: 'float32Fields',
          value: JSON.stringify([field])
        });
      }
      for (const [dataset, expected] of [
        [cpu, [1, 2, 3]],
        [ordinary, [1, 2, 3]],
        [linked, [1, 2, 3]],
        [materialized, [1, 2, 3]]
      ] as const) {
        const layer = createLayer(dataset, 'rank-threshold');
        const filtered = await runTool(filterTool, {
          ...run,
          layer,
          layers: [layer],
          engine: 'CPU',
          values: {field, operator: 'atLeast', value: '1.00000001'}
        });
        expect(filtered.features.map(feature => feature.properties[field])).toEqual(expected);
      }
    } finally {
      preview.destroy();
    }
  } finally {
    vi.restoreAllMocks();
    device.destroy();
  }
});

it('reports completion only after a column result is available', async () => {
  const device = createDeclarationDevice();
  mockGraphCompilation();
  const createBuffer = device.createBuffer.bind(device);
  const allocate = vi.spyOn(device, 'createBuffer').mockImplementation(properties => {
    const buffer = createBuffer(properties);
    writeRankCounts(buffer, [4, 4]);
    if (buffer.id === 'moran-column-0')
      vi.spyOn(buffer, 'readAsync').mockRejectedValue(new Error('readback failed'));
    return buffer;
  });
  try {
    for (const engine of [rank, standardize]) {
      const progress = vi.fn();
      await expect(engine.run({...input(), device, progress})).rejects.toThrow('readback failed');
      expect(progress).toHaveBeenLastCalledWith(0.8, 'Reading WebGPU columns');
      expect(allocate.mock.results.every(call => call.value.destroyed)).toBe(true);
    }
  } finally {
    vi.restoreAllMocks();
    device.destroy();
  }
});

it.each([
  {pass: 'ascending', counts: [3, 4]},
  {pass: 'descending', counts: [4, 3]}
])('refuses an incomplete $pass rank from standalone and linked publication', async ({
  pass,
  counts
}) => {
  const device = createDeclarationDevice();
  mockGraphCompilation(device, counts);
  const run = {...input(), device};
  const link = {field: 'Rank · reading'};
  try {
    await expect(rank.run(run)).rejects.toThrow(`${pass} rank wrote 3 of 4 rows`);
    await expect(rank.run({...run, [columnLink]: link})).rejects.toThrow(
      `${pass} rank wrote 3 of 4 rows`
    );
    expect(link).not.toHaveProperty('standardized');
  } finally {
    vi.restoreAllMocks();
    device.destroy();
  }
});

it('passes a WebGPU field precision marker to a registered CPU filter', async () => {
  const run = input();
  const derived = createLayer(
    publishColumn(run, 'lag', Float32Array.of(0.1, NaN, 0.2, 0.05)),
    'lagged'
  );
  const tool = processingTools.find(item => item.id === 'filter');
  if (!tool) throw new Error('Missing registered attribute filter.');
  const field = 'Neighbor mean (20 m) · reading';
  const filtered = await runTool(tool, {
    ...run,
    layer: derived,
    layers: [derived],
    rows: [0, 1, 2, 3],
    values: {field, operator: 'above', value: '0.1'},
    engine: 'CPU'
  });
  expect(getResultEngine(filtered)).toBe('CPU');
  expect(filtered.features.map(feature => feature.properties[field])).toEqual([Math.fround(0.2)]);
  expect(filtered.summary).toContainEqual({label: 'float32Fields', value: JSON.stringify([field])});
});

it('validates row indices during rank and standardization packing', async () => {
  const device = createDeclarationDevice();
  const compile = vi.spyOn(GPUCommandGraph.prototype, 'compileAsync');
  try {
    for (const row of [-1, 1.5, layer.count]) {
      const run = {...input([0, row]), device};
      await expect(rank.run(run)).rejects.toThrow(/valid feature indices/);
      await expect(rank.resident(run)).rejects.toThrow(/valid feature indices/);
      await expect(standardize.run(run)).rejects.toThrow(/valid feature indices/);
    }
    expect(compile).not.toHaveBeenCalled();
  } finally {
    compile.mockRestore();
    device.destroy();
  }
});

it('does not submit a lag readback after cancellation at the analysis submission', async () => {
  const device = createDeclarationDevice();
  const areas = createLayer(
    {
      name: 'Areas',
      features: [0, 1].map(west => ({
        type: 'Feature',
        geometry: {
          type: 'Polygon',
          coordinates: [
            [
              [west, 0],
              [west + 1, 0],
              [west + 1, 1],
              [west, 1],
              [west, 0]
            ]
          ]
        },
        properties: {reading: west + 1}
      }))
    },
    'areas'
  );
  const runs = [
    {id: 'lag', run: input()},
    {
      id: 'contiguity-lag',
      run: {
        ...input([0, 1]),
        layer: areas,
        layers: [areas],
        kind: areas.kind,
        values: {field: 'reading', criterion: 'rook', order: 1}
      }
    }
  ];
  mockGraphCompilation();
  const submit = vi.spyOn(device, 'submit');
  try {
    for (const {id, run} of runs) {
      const tool = processingTools.find(tool => tool.id === id);
      if (!tool) throw new Error('Missing registered tool ' + id);
      submit.mockClear();
      const controller = new AbortController();
      submit.mockImplementationOnce(() => controller.abort());
      await expect(
        runTool(tool, {...run, device, signal: controller.signal, engine: 'WebGPU'})
      ).rejects.toMatchObject({
        name: 'AbortError'
      });
      expect(submit).toHaveBeenCalledTimes(1);
    }
  } finally {
    vi.restoreAllMocks();
    device.destroy();
  }
});

it('explains explicit WebGPU lag rejection and falls back automatically through the registry', async () => {
  const sites = createLayer(
    {
      name: 'Sites',
      features: [0, 0.0001].map((longitude, index) => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [longitude, 0]},
        properties: {reading: index + 1}
      }))
    },
    'sites'
  );
  const tool = processingTools.find(item => item.id === 'lag');
  if (!tool) throw new Error('Missing registered spatial lag tool.');
  const run = {
    ...input([0, 1]),
    layer: sites,
    layers: [sites],
    kind: sites.kind,
    values: {field: 'reading', meters: 16}
  };
  await expect(runTool(tool, {...run, engine: 'WebGPU'})).rejects.toThrow(
    /at least 17 m.*Choose the CPU engine/
  );
  const automatic = await runTool(tool, run);
  expect(getResultEngine(automatic)).toBe('CPU');
  expect(
    automatic.features.map(feature => feature.properties['Neighbor mean (16 m) · reading'])
  ).toEqual([2, 1]);
});

it.each([
  new TypeError('packing bug'),
  new Error('unexpected packing error')
])('surfaces unexpected grid admission exceptions (%s)', error => {
  const pack = vi.spyOn(positionPacking, 'packPointPositions').mockImplementation(() => {
    throw error;
  });
  try {
    expect(() => grid.supports(pointInput([[0, 0]], 1000))).toThrow(error);
  } finally {
    pack.mockRestore();
  }
});

it('keeps raster mixed-cell markers and declares only computed float32 fields', async () => {
  const dataset = {
    name: 'Mixed fill',
    summary: [
      {
        label: 'grid',
        value: JSON.stringify({
          width: 2,
          height: 2,
          firstCenter: [0.5, 1.5],
          spacing: [1, 1],
          float32Cells: {Filled: [1, 3]}
        })
      }
    ],
    features: [0.7, Math.fround(0.7), Math.fround(0.7), Math.fround(0.7)].map((value, index) => ({
      type: 'Feature' as const,
      geometry: gridPolygon([0, 0, 2, 2], 2, 2, index),
      properties: {Filled: value, reading: index, comparison: index + 1, cell: index}
    }))
  };
  const layer = createLayer(dataset, 'mixed-fill');
  const run = {...input([0, 1, 2, 3]), layer, layers: [layer], kind: layer.kind};
  const rankResult = publishColumn(run, 'rank', [1, 2, 3, 4]);
  const lagResult = publishColumn(run, 'lag', [1, 2, 3, 4]);
  const zScores = await standardize.run({
    ...run,
    [columnLink]: {field: 'reading', standardized: Float32Array.of(-1, 0, 1, 2)}
  });
  const score = publishSuitability(run, packSuitability(run), [0, 25, 50, 100]);
  for (const result of [rankResult, lagResult, zScores, score]) {
    expect(result.summary).toContainEqual(dataset.summary[0]);
    expect(result.summary).toContainEqual({
      label: 'float32Fields',
      value: JSON.stringify([result.style?.field])
    });
  }
  const filter = processingTools.find(tool => tool.id === 'filter');
  if (!filter) throw new Error('Missing registered filter tool.');
  for (const result of [rankResult, lagResult, zScores, score]) {
    const reopened = createLayer(JSON.parse(JSON.stringify(result)), 'reopened');
    const filtered = await runTool(filter, {
      ...run,
      layer: reopened,
      layers: [reopened],
      engine: 'CPU',
      values: {field: 'Filled', operator: 'atLeast', value: '0.7'}
    });
    expect(filtered.features.map(feature => feature.properties['cell'])).toEqual([0, 1, 2, 3]);
  }
});

it('falls back for an oversized sparse lag selection and explains the WebGPU row limit', async () => {
  const size = 256;
  const sites = createLayer(
    {
      name: 'Large lattice',
      features: Array.from({length: size * size}, (_, index) => ({
        type: 'Feature' as const,
        geometry: {
          type: 'Point' as const,
          coordinates: [(index % size) * 0.08, 35 + Math.floor(index / size) * 0.08]
        },
        properties: {reading: index}
      }))
    },
    'lag-lattice'
  );
  const tool = processingTools.find(tool => tool.id === 'lag');
  if (!tool) throw new Error('Missing registered spatial lag tool.');
  const device = mockDevice();
  const run = {
    ...input(sites.features.map((_, index) => index)),
    layer: sites,
    layers: [sites],
    kind: sites.kind,
    values: {field: 'reading', meters: 10000},
    device
  };
  expect(lag.supports({...run, rows: run.rows.slice(0, 50_000)})).toBe(true);
  expect(lag.supports({...run, rows: run.rows.slice(0, 50_001)})).toBe(false);
  await expect(runTool(tool, {...run, engine: 'WebGPU'})).rejects.toThrow(
    /50,000 rows limit.*choose the CPU engine/i
  );
  const automatic = await runTool(tool, run);
  expect(getResultEngine(automatic)).toBe('CPU');
  expect(automatic.features).toHaveLength(size * size);
  expect(automatic.features[0].properties['Neighbor mean (10000 m) · reading']).toBe(128.5);
  expect(device.createBuffer).not.toHaveBeenCalled();
});
