// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {expect, it, onTestFinished, vi} from 'vitest';
import {executeTool} from '../src/workspace/processing/execution';
import emergingHotSpots, {
  createTimeBoundaries
} from '../src/workspace/processing/gpu/emerging-hot-spots';
import {
  getEmergingPattern,
  packPeriodKeys,
  prepareEmergingHotSpots
} from '../src/workspace/processing/gpu/gp-2-emerging-hot-spots';
import {
  checkPointGridCapacity,
  checkPointRowLimit,
  packCellKeys,
  packGridWeights,
  packPointValues
} from '../src/workspace/processing/gpu/gp-2-grid';
import {getHotSpotProperties} from '../src/workspace/processing/gpu/gp-2-hot-spot-map';
import {
  getPeriodProperties,
  preparePeriodComparison
} from '../src/workspace/processing/gpu/gp-2-period-comparison';
import hotSpotMap from '../src/workspace/processing/gpu/hot-spot-map';
import periodComparison from '../src/workspace/processing/gpu/period-comparison';
import {pointTools} from '../src/workspace/processing/points';
import {
  collectObservations,
  findTimePeriod,
  type Observation,
  type PointGrid
} from '../src/workspace/processing/points-grid';
import {createLayer, type MapLayer} from '../src/workspace/session';

const grid: PointGrid = {bounds: [0, 0, 4, 4], width: 4, height: 4, size: 16};
const observations: Observation[] = [
  {row: 0, point: [0, 4], time: 0, value: 16777217},
  {row: 1, point: [1, 3], time: 1, value: 2},
  {row: 2, point: [4, 0], time: 8, value: 3}
];

it('packs exact north-up cell edges, incoming periods and the final endpoint', () => {
  const cells = packCellKeys(grid, observations);
  const boundaries = createTimeBoundaries(0, 8, 8, false);
  expect([...cells]).toEqual([0, 5, 15]);
  expect([...packPeriodKeys(observations, cells, boundaries)]).toEqual([0, 41, 127]);
  const longBoundaries = createTimeBoundaries(1700000000000, 1700000022000, 22, true);
  const boundaryPoint = [{...observations[0], time: 1700000015000}];
  expect([...packPeriodKeys(boundaryPoint, new Uint32Array([0]), longBoundaries)]).toEqual([15]);
  expect(createTimeBoundaries(1_704_067_200_000, 1_704_067_200_003, 2, true)).toEqual([
    1_704_067_200_000, 1_704_067_200_002, 1_704_067_200_003
  ]);
  expect([...packPointValues(observations)]).toEqual([16777216, 2, 3]);
  expect(() => packPointValues([{...observations[0], value: 1e50}])).toThrow('CPU engine');
});

it('packs the shared partition at negative cutoffs and across the full Date range', () => {
  const firstDate = -8_640_000_000_000_000;
  const lastDate = 8_640_000_000_000_000;
  const negativeCutoff = -7_069_090_909_090_909;
  const positiveCutoff = 2_356_363_636_363_637;
  const timestamps = [
    firstDate,
    negativeCutoff - 1,
    negativeCutoff,
    positiveCutoff - 1,
    positiveCutoff,
    positiveCutoff + 1,
    lastDate
  ];
  const layer = createLayer(
    {
      name: 'Date range',
      features: timestamps.map((time, row) => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [row, row]},
        properties: {time: new Date(time).toISOString()}
      }))
    },
    'date-range'
  );
  const prepared = prepareEmergingHotSpots({
    layer,
    layers: [layer],
    kind: layer.kind,
    rows: [0, 1, 2, 3, 4, 5, 6],
    values: {time: 'time', periods: 11, resolution: 4},
    signal: new AbortController().signal
  });
  const {boundaries, observations} = prepared;
  expect(boundaries[1]).toBe(negativeCutoff);
  // A float64 multiply rounds this cutoff one millisecond earlier.
  expect(boundaries[7]).toBe(positiveCutoff);
  const expected = [0, 0, 1, 6, 7, 7, 10];
  expect(timestamps.map(time => findTimePeriod(time, boundaries))).toEqual(expected);
  expect([...packPeriodKeys(observations, new Uint32Array(timestamps.length), boundaries)]).toEqual(
    expected
  );
});

it('prepares filtered numeric and ISO selections, and rejects a selected mixture', () => {
  const layer = createLayer(
    {
      name: 'Mixed timestamp schema',
      features: ['2024-01-01', 1709168400, 1709168460, '2024-01-02'].map((time, row) => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [row, row]},
        properties: {time}
      }))
    },
    'mixed-times'
  );
  const input = {
    layer,
    layers: [layer],
    kind: layer.kind,
    rows: [1, 2],
    values: {source: 'time', time: 'time', statistic: 'count', periods: 8, resolution: 4},
    signal: new AbortController().signal
  };
  const {first, second, description} = preparePeriodComparison(input);
  expect(first.map(item => item.time)).toEqual([1709168400]);
  expect(second.map(item => item.time)).toEqual([1709168460]);
  expect(description).toContain('split at 1709168430');
  const numeric = prepareEmergingHotSpots(input);
  expect(numeric.isDate).toBe(false);
  expect(numeric.observations.map(item => item.row)).toEqual([1, 2]);
  expect(numeric.boundaries[1]).toBe(1709168407.5);
  const dates = {...input, rows: [0, 3]};
  expect(preparePeriodComparison(dates).description).toContain('2024-01-01T12:00:00.000Z');
  expect(prepareEmergingHotSpots(dates).isDate).toBe(true);
  const mixed = {...input, rows: [0, 1, 2, 3]};
  for (const prepare of [prepareEmergingHotSpots, preparePeriodComparison])
    expect(() => prepare(mixed)).toThrow('mixes dates (2 rows) and numeric times (2 rows)');
});

it.each([
  [Date.UTC(2024, 0, 1), 43_200_000],
  [2 ** 52 + 1, 1]
])('labels the first millisecond of the later half for an odd date span from %d', (start, offset) => {
  const layer = createLayer(
    {
      name: 'ISO times',
      features: [start, start + offset, start + offset * 2 + 1].map((value, row) => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [row, row]},
        properties: {time: new Date(value).toISOString()}
      }))
    },
    'odd-iso-span'
  );
  const result = preparePeriodComparison({
    layer,
    layers: [layer],
    kind: layer.kind,
    rows: [0, 1, 2],
    values: {source: 'time', time: 'time', statistic: 'count', resolution: 4},
    signal: new AbortController().signal
  });
  expect(result.first.map(item => item.row)).toEqual([0, 1]);
  expect(result.second.map(item => item.row)).toEqual([2]);
  expect(result.description).toContain('split at ' + new Date(start + offset + 1).toISOString());
});

it('allows two layers with a combined row count above the per-layer limit', () => {
  const sample = createLayer(
    {
      name: 'Locations',
      features: [
        [0, 0],
        [4, 4]
      ].map(coordinates => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates},
        properties: {}
      }))
    },
    'locations'
  );
  const earlier = {
    ...sample,
    id: 'earlier',
    count: 50_001,
    features: Array.from({length: 50_001}, (_, index) => sample.features[index % 2])
  };
  const later = {
    ...sample,
    id: 'later',
    count: 50_000,
    features: Array.from({length: 50_000}, (_, index) => sample.features[index % 2])
  };
  const input = {
    layer: earlier,
    layers: [earlier, later],
    kind: earlier.kind,
    rows: earlier.features.map((_, row) => row),
    values: {source: 'layers', target: 'later', statistic: 'count', resolution: 4},
    signal: new AbortController().signal
  };
  const {first, second, grid} = preparePeriodComparison(input);
  expect(first).toHaveLength(50_001);
  expect(second).toHaveLength(50_000);
  expect(grid.size).toBe(16);
  const oversized = {...later, features: new Array<MapLayer['features'][number]>(100_001)};
  expect(() => preparePeriodComparison({...input, layers: [earlier, oversized]})).toThrow(
    'selected-row limit'
  );
});

it('packs symmetric binary CSR without self links for rook and queen', () => {
  const queen = packGridWeights(grid, true);
  const rook = packGridWeights(grid, false);
  expect([...queen.neighbors.slice(0, queen.offsets[1])]).toEqual([1, 4, 5]);
  expect([...rook.neighbors.slice(0, rook.offsets[1])]).toEqual([1, 4]);
  expect(queen.offsets[16]).toBe(84);
  expect(rook.offsets[16]).toBe(48);
  expect([...queen.weights]).toEqual(Array(84).fill(1));
  for (let row = 0; row < grid.size; row++) {
    const neighbors = [...queen.neighbors.slice(queen.offsets[row], queen.offsets[row + 1])];
    expect(neighbors).not.toContain(row);
    for (const neighbor of neighbors) {
      expect([
        ...queen.neighbors.slice(queen.offsets[neighbor], queen.offsets[neighbor + 1])
      ]).toContain(row);
    }
  }
});

it('checks row, vertex, cell, pair, binding and working limits before storage allocation', () => {
  const createBuffer = vi.fn();
  const device = {
    createBuffer,
    limits: {maxBufferSize: 128 * 1024 ** 2, maxStorageBufferBindingSize: 128 * 1024 ** 2}
  } as unknown as Device;
  const small = {
    createBuffer,
    limits: {maxBufferSize: 256, maxStorageBufferBindingSize: 512}
  } as unknown as Device;
  const multi = {
    dates: [],
    columns: [{key: 'time', values: [0]}],
    features: [{geometry: {type: 'MultiPoint', coordinates: {length: 100001}}}]
  } as unknown as MapLayer;
  expect(() => checkPointRowLimit(100001)).toThrow('selected-row limit');
  expect(() => collectObservations(multi, [0], {time: 'time'})).toThrow('100,000 usable locations');
  expect(() => checkPointGridCapacity(device, 'Test', {...grid, size: 9217}, 1, 8)).toThrow(
    'grid cells limit'
  );
  expect(() => checkPointGridCapacity(device, 'Test', grid, 1, 16, 73729)).toThrow(
    'directed neighbor pairs limit'
  );
  expect(() => checkPointGridCapacity(small, 'Test', grid, 1, 40)).toThrow('dense groups limit');
  expect(() => checkPointGridCapacity(small, 'Test', grid, 33, 16)).toThrow(
    'storage binding limit'
  );
  expect(() => checkPointGridCapacity(device, 'Test', grid, 100000, 500000)).toThrow(
    'working budget'
  );
  expect(createBuffer).not.toHaveBeenCalled();
});

it('assembles float32 confidence boundaries, unavailable trends and cell coverage', () => {
  for (const [threshold, confidence] of [
    [0.01, 99],
    [0.05, 95],
    [0.1, 90]
  ]) {
    expect(getHotSpotProperties(2, 0.01, Math.fround(threshold), 1, 2, 3)['Confidence (%)']).toBe(
      confidence
    );
  }
  expect(getHotSpotProperties(2, 0.01, Math.fround(0.05), 1, 2, 3)['Pattern (BH 5%)']).toBe(
    'Hot spot'
  );
  expect(
    getHotSpotProperties(2, 0.01, Math.fround(0.05 + 2 ** -28), 1, 2, 3)['Pattern (BH 5%)']
  ).toBe('Not significant');
  expect(getHotSpotProperties(NaN, NaN, NaN, 0, 0, 3)['Gi* z-score']).toBeNull();
  expect(getHotSpotProperties(0, 0.01, 0.01, 1, 2, 3)['Pattern (BH 5%)']).toBe('Not significant');
  expect(getEmergingPattern(0, 0, 0)).toBe('Outside study');
  expect(getEmergingPattern(1, 0, 0)).toBe('Undetermined');
  expect(getEmergingPattern(1, 5, 15)).toBe('Oscillating cold');
  expect(getPeriodProperties(NaN, 4, NaN, NaN, 0, 1, true)).toEqual({
    Difference: null,
    'Change (%)': null,
    Before: null,
    After: 4,
    'Before count': 0,
    'After count': 1,
    Coverage: 'Appeared'
  });
  expect(getPeriodProperties(0, 4, 4, NaN, 1, 1, false)['Change (%)']).toBeNull();
  expect(() => getPeriodProperties(1, Infinity, Infinity, Infinity, 1, 1, false)).toThrow(
    'CPU engine'
  );
});

it('keeps exact midpoints in the later period and requires a borrowed device', async () => {
  const layer = createLayer(
    {
      name: 'Times',
      features: [0, 1, 2].map(time => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [time, time]},
        properties: {time}
      }))
    },
    'times'
  );
  const input = {
    layer,
    layers: [layer],
    kind: layer.kind,
    rows: [0, 1, 2],
    values: {source: 'time', time: 'time', statistic: 'count', resolution: 4},
    signal: new AbortController().signal
  };
  const {first, second} = preparePeriodComparison(input);
  expect(first.map(item => item.row)).toEqual([0]);
  expect(second.map(item => item.row)).toEqual([1, 2]);
  for (const engine of [hotSpotMap, emergingHotSpots, periodComparison]) {
    await expect(engine.run(input)).rejects.toThrow('shared WebGPU device');
  }
});

function createGraphInput() {
  const layer = createLayer(
    {
      name: 'Graph inputs',
      features: [0, 1, 2].map(time => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [time, time]},
        properties: {time, weight: time + 1}
      }))
    },
    'graph-inputs'
  );
  return {
    layer,
    layers: [layer],
    kind: layer.kind,
    rows: [0, 1, 2],
    values: {
      source: 'time',
      time: 'time',
      periods: 8,
      statistic: 'sum',
      field: 'weight',
      weight: 'weight',
      criterion: 'queen',
      resolution: 4
    },
    signal: new AbortController().signal
  };
}

// Each fixture has 16 polygons. Emerging hot spots also returns eight seven-column report rows.
const POINT_OUTPUT_FOOTPRINTS = [
  {engine: hotSpotMap, rows: 16, cells: 304},
  {engine: emergingHotSpots, rows: 24, cells: 400},
  {engine: periodComparison, rows: 16, cells: 272}
] as const;

it('preflights workflow rows, cells and bytes before allocating WebGPU storage', async () => {
  const createBuffer = vi.fn();
  const device = {type: 'webgpu', isLost: false, createBuffer} as unknown as Device;
  const input = {...createGraphInput(), device};
  for (const {engine, rows, cells} of POINT_OUTPUT_FOOTPRINTS) {
    const rowLimited = {...input, outputLimits: {rows: rows - 1}};
    const cellLimited = {...input, outputLimits: {cells: cells - 1}};
    const byteLimited = {...input, outputLimits: {estimatedBytes: rows * 64 + cells * 16 - 1}};
    await expect(engine.run(rowLimited)).rejects.toThrow('row output budget');
    await expect(engine.run(cellLimited)).rejects.toThrow('cell output budget');
    await expect(engine.run(byteLimited)).rejects.toThrow('estimated output memory budget');
  }
  expect(createBuffer).not.toHaveBeenCalled();
});

it('reports the CPU engine when an omitted choice falls back from WebGPU', async () => {
  const pointHotSpots = pointTools.find(tool => tool.id === 'hot-spot-map')!;
  const tool = {
    ...pointHotSpots,
    engine: 'WebGPU' as const,
    engines: {WebGPU: hotSpotMap, CPU: {run: pointHotSpots.run}}
  };
  const input = {...createGraphInput(), device: {type: 'webgl'} as unknown as Device};
  const result = await executeTool(tool, input);
  expect(result.summary).toEqual(
    expect.arrayContaining([
      {label: 'Engine', value: 'CPU'},
      {label: 'Engine selection', value: 'WebGPU unavailable. Ran on CPU.'}
    ])
  );
});

it('constructs all contributor graphs at their output limits and cleans up an aborted run', async () => {
  const input = createGraphInput();
  const destroy = vi.fn();
  const createCommandEncoder = vi.fn();
  const compileAsync = vi.spyOn(GPUCommandGraph.prototype, 'compileAsync');
  onTestFinished(() => compileAsync.mockRestore());
  for (const {engine, rows, cells} of POINT_OUTPUT_FOOTPRINTS) {
    const buffers: {destroy: ReturnType<typeof vi.fn>}[] = [];
    const device = {
      type: 'webgpu',
      isLost: false,
      features: new Set(),
      wgslLanguageFeatures: new Set(),
      limits: {
        maxBufferSize: 256 * 1024 ** 2,
        maxStorageBufferBindingSize: 128 * 1024 ** 2,
        maxUniformBufferBindingSize: 65536,
        maxStorageBuffersPerShaderStage: 12,
        maxUniformBuffersPerShaderStage: 12,
        maxComputeWorkgroupStorageSize: 32768,
        maxComputeInvocationsPerWorkgroup: 256,
        maxComputeWorkgroupSizeX: 256,
        maxComputeWorkgroupsPerDimension: 65535,
        minStorageBufferOffsetAlignment: 256,
        minUniformBufferOffsetAlignment: 256
      },
      createBuffer({
        id,
        usage,
        byteLength,
        data
      }: {
        id: string;
        usage: number;
        byteLength?: number;
        data?: Float32Array | Uint32Array;
      }) {
        const buffer = {
          id,
          usage,
          byteLength: byteLength ?? data!.byteLength,
          device,
          destroy: vi.fn()
        };
        buffers.push(buffer);
        return buffer;
      },
      createCommandEncoder,
      destroy
    };
    const controller = new AbortController();
    const run = {
      ...input,
      outputLimits: {rows, cells, estimatedBytes: rows * 64 + cells * 16},
      signal: controller.signal,
      device: device as unknown as Device,
      progress(fraction: number) {
        if (fraction === 0.35) controller.abort();
      }
    };
    await expect(engine.run(run)).rejects.toThrow('This operation was aborted');
    expect(buffers.length).toBeGreaterThan(0);
    for (const buffer of buffers) expect(buffer.destroy).toHaveBeenCalledTimes(1);
  }
  expect(compileAsync).not.toHaveBeenCalled();
  expect(createCommandEncoder).not.toHaveBeenCalled();
  expect(destroy).not.toHaveBeenCalled();
});
