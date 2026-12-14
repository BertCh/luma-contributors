// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {NullDevice} from '@luma.gl/core/test-utils';
import {type CompiledGPUCommandGraph, GPUCommandGraph} from '@luma.gl/graph/api';
import {joinTimeWords} from '@luma-contributors/analysis/dataframe-analysis';
import {expect, it, vi} from 'vitest';
import {compileAttributeQuery} from '../src/workspace/attributes';
import type {Coordinate} from '../src/map/projection';
import {createLayer} from '../src/workspace/session';
import {executeTool} from '../src/workspace/processing/execution';
import fleetDwell, {assembleDwell} from '../src/workspace/processing/gpu/fleet-dwell';
import {
  detectDwellStops,
  measureDwellCenters,
  summarizeDwellZones
} from '../src/workspace/processing/gpu/gm-2-dwell';
import {
  collectTrackRows,
  packTrajectory,
  splitTrackRows
} from '../src/workspace/processing/gpu/gm-1-tracks';
import {checkMotionCapacity} from '../src/workspace/processing/gpu/gm-2-graph';
import {packMeasurements, packTimedGroups} from '../src/workspace/processing/gpu/gm-2-series';
import rollingWindow, {
  assembleWindows,
  countWindowPairs,
  packWindowIntervals
} from '../src/workspace/processing/gpu/rolling-window';
import seriesTrend, {
  assembleTrends,
  packTrendDesign
} from '../src/workspace/processing/gpu/series-trend';
import {analyzeTracks} from '../src/workspace/processing/motion-tracks';
import {temporalTools} from '../src/workspace/processing/motion-time';
import {withEngineSupportMessage} from '../src/workspace/processing/parameters';
import {getReportSummary} from '../src/workspace/processing/result-data';
import type {ProcessingTool, ToolRun} from '../src/workspace/processing/types';

const layer = createLayer(
  {
    name: 'Observations',
    features: [
      {identifier: '1', time: '2024-01-01', value: 100},
      {identifier: '1', time: 1_704_067_200_000, value: 16_777_217},
      {identifier: '1', time: 1_704_067_320_600, value: null},
      {identifier: '1', time: 1_704_067_320_600, value: 6},
      {identifier: 1, time: 1_704_067_320_600, value: 8}
    ].map(({identifier, time, value}, index) => ({
      type: 'Feature',
      id: index,
      geometry: {type: 'Point', coordinates: [index, 0]},
      properties: {Track: identifier, Time: time, Reading: value}
    }))
  },
  'observations'
);

function createInput(): ToolRun {
  return {
    layer,
    layers: [layer],
    rows: [3, 2, 1, 4],
    kind: layer.kind,
    signal: new AbortController().signal,
    values: {
      time: 'Time',
      unit: 'milliseconds',
      track: 'Track',
      measurement: 'Reading',
      group: 'Track',
      minutes: 2.01
    }
  };
}

function readWords(words: Uint32Array) {
  return Array.from({length: words.length / 2}, (_, index) =>
    joinTimeWords(words[index * 2], words[index * 2 + 1])
  );
}

it('packs selected timestamps exactly, isolates series and marks missing measurements', async () => {
  const input = createInput();
  const series = await packTimedGroups(input, 'Track');
  expect(series.map(group => group.identifier)).toEqual(['1', 1]);
  expect(series[0].rows.map(row => row.index)).toEqual([2, 0, 1]);
  expect(Array.from(packMeasurements(input))).toEqual([6, NaN, 16_777_216, 8]);
  const intervals = packWindowIntervals(series, 4, 120_600);
  expect(readWords(intervals.starts)).toEqual([0n, 0n, 0n, 120_601n]);
  expect(readWords(intervals.times)).toEqual([120_600n, 120_600n, 0n, 120_601n]);
  expect(readWords(intervals.ends)).toEqual([120_601n, 120_601n, 1n, 120_602n]);
  expect(countWindowPairs(series, 120_600)).toBe(8);
  expect(countWindowPairs(series, 120_599)).toBe(6);
  await expect(packTimedGroups({...input, rows: [0, 1]}, 'Track')).rejects.toThrow('mixes dates');
});

it('admits exactly one million tied window pairs and counts missing measurements as observations', () => {
  const observations = createLayer(
    {
      name: 'Tied readings',
      features: Array.from({length: 1001}, (_, index) => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [0, 0]},
        properties: {Track: index ? 'A' : 'B', Time: 1000, Reading: index % 2 ? 6 : null}
      }))
    },
    'tied-readings'
  );
  const rows = observations.features.map((_, row) => row);
  const input = createInput();
  const run = {...input, layer: observations, rows, values: {...input.values, minutes: 60}};
  expect(rollingWindow.supports?.({...run, rows: rows.slice(1)})).toBe(true);
  expect(rollingWindow.supports?.(run)).toBe(false);
  expect(rollingWindow.supports?.({...run, rows: rows.slice(0, -1)})).toBe(true);
});

it('routes 1,500 one-second observations to CPU in Automatic and gives an explicit GPU diagnostic', async () => {
  const observations = createLayer(
    {
      name: 'One-second readings',
      features: Array.from({length: 1500}, (_, index) => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [0, 0]},
        properties: {Track: 'A', Time: 1_704_067_200 + index, Reading: index}
      }))
    },
    'one-second-readings'
  );
  const cpu = temporalTools.find(({id}) => id === 'rolling-window')!;
  const tool: ProcessingTool = {
    ...cpu,
    engine: 'WebGPU',
    engines: {CPU: cpu, WebGPU: rollingWindow}
  };
  const input = createInput();
  const createBuffer = vi.fn();
  const device = {type: 'webgpu', isLost: false, createBuffer} as unknown as Device;
  const run = {
    ...input,
    layer: observations,
    layers: [observations],
    device,
    rows: observations.features.map((_, index) => index),
    values: {...input.values, unit: 'seconds', minutes: 60}
  };
  const result = await executeTool(tool, run);
  expect(result.summary).toContainEqual({label: 'Engine', value: 'CPU'});
  expect(result.features).toHaveLength(1500);
  expect(result.features[1499].properties).toMatchObject({windowCount: 1500, windowMean: 749.5});
  await expect(
    executeTool(withEngineSupportMessage(tool, 'WebGPU'), {...run, engine: 'WebGPU'})
  ).rejects.toThrow(/1000000 window pairs limit.*choose the CPU engine/i);
  expect(createBuffer).not.toHaveBeenCalled();
});

it('preflights connected longitude spans using sorted time, ties and gaps', () => {
  const track = createLayer(
    {
      name: 'Track',
      features: [
        {longitude: 179, milliseconds: 0},
        {longitude: 179, milliseconds: 60_000},
        {longitude: -179, milliseconds: 120_001},
        {longitude: -179, milliseconds: 180_001}
      ].map(({longitude, milliseconds}) => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [longitude, 60]},
        properties: {Track: 'A', Time: milliseconds}
      }))
    },
    'track'
  );
  const input = createInput();
  const run = {...input, layer: track, rows: [2, 1, 3, 0], values: {...input.values, gap: 1}};
  expect(fleetDwell.supports?.(run)).toBe(true);
  expect(fleetDwell.supports?.({...run, values: {...run.values, gap: 1.01}})).toBe(false);
  const tied = createLayer(
    {
      name: track.name,
      features: track.features.map((feature, index) => ({
        ...feature,
        properties: {...feature.properties, Time: [0, 60_000, 60_000, 120_000][index]}
      }))
    },
    track.id
  );
  expect(fleetDwell.supports?.({...run, layer: tied, rows: [0, 1, 2, 3]})).toBe(true);
});

it('uses the same zone vertex limit in automatic admission and direct WebGPU runs', async () => {
  const coordinates: Coordinate[] = new Array<Coordinate>(500_000).fill([0, 0]);
  coordinates[1] = [1, 0];
  coordinates[2] = [0, 1];
  const makeZones = (ring: Coordinate[]) =>
    createLayer(
      {
        name: 'Zones',
        features: [
          {
            type: 'Feature',
            geometry: {type: 'Polygon', coordinates: [ring]},
            properties: {Zone: 'A'}
          }
        ]
      },
      'zones'
    );
  const zones = makeZones(coordinates);
  const oversized = makeZones([...coordinates, coordinates[0]]);
  const input = createInput();
  const device = {
    type: 'webgpu',
    isLost: false,
    limits: {maxBufferSize: 128 * 1024 ** 2, maxStorageBufferBindingSize: 128 * 1024 ** 2}
  } as Device;
  const run = {...input, device, values: {...input.values, zones: zones.id, slow: 0, gap: 1}};
  expect(fleetDwell.supports?.({...run, layers: [layer, zones]})).toBe(true);
  const rejected = {...run, layers: [layer, oversized]};
  expect(fleetDwell.supports?.(rejected)).toBe(false);
  const explicit = {...rejected, engine: 'WebGPU' as const};
  expect(() => fleetDwell.supports?.(explicit)).toThrow('500000 zone vertices limit');
  await expect(fleetDwell.run(rejected)).rejects.toThrow('500000 zone vertices limit');
});

it('packs two complete observations with equal weights and no residual padding values', () => {
  const packed = packTrendDesign(
    [
      {time: 100, index: 1},
      {time: 86_400_100, index: 0}
    ],
    new Float32Array([7, 2]),
    8
  );
  expect(Array.from(packed.predictors)).toEqual([0, 0, 1, 1, 0, 0, 0, 0]);
  expect(Array.from(packed.response)).toEqual([2, 2, 7, 7, NaN, NaN, NaN, NaN]);
  expect(packed.copies).toBe(2);
});

it('rejects row, pair, storage and working limits before allocating GPU resources', async () => {
  const limits = {maxBufferSize: 128 * 1024 ** 2, maxStorageBufferBindingSize: 64 * 1024 ** 2};
  expect(() => checkMotionCapacity(limits, 'Window', 'pairs', 2, 1, 0, 0)).toThrow('1 pairs limit');
  expect(() =>
    checkMotionCapacity(limits, 'Window', 'pairs', 1, 1, limits.maxStorageBufferBindingSize + 1, 0)
  ).toThrow('storage binding limit');
  expect(() => checkMotionCapacity(limits, 'Window', 'pairs', 1, 1, 0, 129 * 1024 ** 2)).toThrow(
    '128 MiB'
  );
  const input = createInput();
  const fakeDevice = {type: 'webgpu', isLost: false, limits} as Device;
  const rows = new Array<number>(250_001).fill(0);
  await expect(rollingWindow.run({...input, device: fakeDevice, rows})).rejects.toThrow(
    '250000 rows limit'
  );
  await expect(seriesTrend.run({...input, device: fakeDevice, rows})).rejects.toThrow(
    '250000 rows limit'
  );
  await expect(rollingWindow.run(input)).rejects.toThrow('requires a live shared WebGPU device');
  const controller = new AbortController();
  controller.abort(new Error('Stopped before submission'));
  await expect(seriesTrend.run({...input, signal: controller.signal})).rejects.toThrow(
    'Stopped before submission'
  );
});

it('checks the remaining batch budget against the actual output shape before allocating', async () => {
  const allocation = new Error('Reached GPU allocation');
  const createBuffer = vi.fn(() => {
    throw allocation;
  });
  const device = {
    type: 'webgpu',
    isLost: false,
    limits: {maxBufferSize: 128 * 1024 ** 2, maxStorageBufferBindingSize: 128 * 1024 ** 2},
    createBuffer
  } as unknown as Device;
  const selectedLayer = createLayer(
    {
      name: layer.name,
      features: layer.features.map((feature, index) => ({
        ...feature,
        properties: {
          ...feature.properties,
          ...(index === 0 && {unselected: 1}),
          ...(index === 1 && {windowMean: 1})
        }
      }))
    },
    layer.id
  );
  const zones = createLayer(
    {
      name: 'Zones',
      features: [0, 1].map(zone => ({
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
        properties: {zone}
      }))
    },
    'zones'
  );
  const input = {...createInput(), device};
  const window = {...input, layer: selectedLayer, layers: [selectedLayer], rows: [1, 3]};
  await expect(rollingWindow.run({...window, outputLimits: {cells: 33}})).rejects.toThrow(
    '33-cell output budget'
  );
  await expect(seriesTrend.run({...input, outputLimits: {cells: 33}})).rejects.toThrow(
    '33-cell output budget'
  );
  await expect(
    fleetDwell.run({
      ...input,
      rows: [1],
      layers: [layer, zones],
      values: {...input.values, track: 'Track', gap: 1, slow: 0, zones: zones.id},
      outputLimits: {rows: 1}
    })
  ).rejects.toThrow('1-row output budget');
  expect(createBuffer).not.toHaveBeenCalled();

  // Two selected rows keep three original fields and five window fields. The preflight
  // ignores the unselected field and counts the replaced window mean once.
  await expect(rollingWindow.run({...window, outputLimits: {rows: 2, cells: 34}})).rejects.toThrow(
    allocation
  );
  expect(createBuffer).toHaveBeenCalledTimes(1);
});

it('assembles nullable windows, latest trend geometry and dense zone summaries from results', async () => {
  const input = createInput();
  const window = assembleWindows(input, 2, {
    counts: new Uint32Array([3, 3, 1, 1]),
    valid: new Uint32Array([2, 2, 1, 0]),
    sums: new Float32Array([10, 10, 4, 0]),
    means: new Float32Array([5, 5, 4, NaN]),
    deviations: new Float32Array([1, NaN, 0, NaN])
  });
  expect(window.features.map(feature => feature.id)).toEqual([3, 2, 1, 4]);
  expect(window.features[1].properties).toMatchObject({
    windowCount: 3,
    windowValid: 2,
    windowSum: 10,
    windowMean: 5,
    differenceFromMean: null
  });
  expect(window.features[3].properties).toMatchObject({
    windowSum: null,
    windowMean: null,
    differenceFromMean: null
  });
  const series = await packTimedGroups(input, 'Track');
  const trend = assembleTrends(input, series, [
    {valid: 2, slope: -5, rSquared: 1},
    {valid: 1, slope: null, rSquared: null}
  ]);
  expect(trend.features[0].geometry).toBe(layer.features[2].geometry);
  expect(trend.features[0].properties).toMatchObject({
    series: '1',
    observations: 3,
    valid: 2,
    changePerDay: -5
  });
  expect(trend.features[1].properties).toMatchObject({
    series: 1,
    changePerDay: null,
    rSquared: null
  });
  const zones = createLayer(
    {
      name: 'Zones',
      features: [0, 1].map(index => ({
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
        properties: {zone: index}
      }))
    },
    'zones'
  );
  const dwell = assembleDwell(input, zones, 2, 3, {
    visits: new Uint32Array([2, 0]),
    tracks: new Uint32Array([1, 0]),
    durations: new Float32Array([90_000, 0]),
    means: new Float32Array([45_000, NaN])
  });
  expect(dwell.summary?.map(item => item.value)).toEqual([3, 2, 1]);
  expect(dwell.features.map(feature => feature.properties)).toEqual([
    {zone: 0, visits: 2, tracks: 1, dwellMinutes: 1.5, meanMinutes: 0.75},
    {zone: 1, visits: 0, tracks: 0, dwellMinutes: 0, meanMinutes: null}
  ]);
});

it('validates each contributor graph before compilation and releases its temporary buffers', async () => {
  const device = new NullDevice({});
  Object.defineProperty(device, 'type', {value: 'webgpu'});
  Object.assign(device.limits, {
    maxBufferSize: 256 * 1024 ** 2,
    maxStorageBufferBindingSize: 128 * 1024 ** 2,
    maxUniformBufferBindingSize: 65_536,
    maxComputeWorkgroupsPerDimension: 65_535,
    maxComputeInvocationsPerWorkgroup: 256,
    maxComputeWorkgroupSizeX: 256,
    maxComputeWorkgroupStorageSize: 16_384,
    maxStorageBuffersPerShaderStage: 8,
    minStorageBufferOffsetAlignment: 256
  });
  const input = {...createInput(), device};
  const halt = new Error('Graph validated');
  const compile = vi.spyOn(GPUCommandGraph.prototype, 'compileAsync').mockRejectedValue(halt);
  const destroy = vi.spyOn(device, 'destroy');
  const createBuffer = vi.spyOn(device, 'createBuffer');
  try {
    // Supply the count-only pass's status so the exact-capacity graph is checked as well.
    compile.mockResolvedValueOnce({
      encode() {
        for (const result of createBuffer.mock.results) {
          if (result.type !== 'return') continue;
          const buffer = result.value;
          if (buffer.id === 'moran-pair-required') buffer.write(new Uint32Array([8]));
          if (buffer.id === 'moran-pair-overflow') buffer.write(new Uint32Array([1]));
        }
      },
      destroy() {}
    } as unknown as CompiledGPUCommandGraph);
    expect(rollingWindow.supports?.(input)).toBe(true);
    await expect(rollingWindow.run(input)).rejects.toThrow(halt);
    await expect(seriesTrend.run(input)).rejects.toThrow(halt);
    const tracks = await collectTrackRows(input);
    await expect(splitTrackRows(input, tracks, 120_600)).rejects.toThrow(halt);
    const segments = [{...tracks[0], fixes: tracks[0].fixes.slice(0, 2)}];
    await expect(
      detectDwellStops(
        device,
        input.signal,
        segments,
        new Map([[tracks[0].identifier, 0]]),
        0,
        120_600
      )
    ).rejects.toThrow(halt);
    const packed = packTrajectory(segments, 'metric');
    await expect(
      measureDwellCenters(device, input.signal, packed.fixes, [{start: 0, end: 1}], [0, 0])
    ).rejects.toThrow(halt);
    const zones = createLayer(
      {
        name: 'Zones',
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
            properties: {zone: 0}
          }
        ]
      },
      'zones'
    );
    await expect(
      summarizeDwellZones(
        device,
        input.signal,
        zones,
        [0, 0],
        {
          centers: new Float32Array([0, 0]),
          durations: new Float32Array([60_000]),
          tracks: new Float32Array([0])
        },
        1
      )
    ).rejects.toThrow(halt);
    expect(compile).toHaveBeenCalledTimes(7);
    expect(createBuffer.mock.results.length).toBeGreaterThan(0);
    expect(
      createBuffer.mock.results.every(result => result.type === 'return' && result.value.destroyed)
    ).toBe(true);
    expect(destroy).not.toHaveBeenCalled();
  } finally {
    compile.mockRestore();
    createBuffer.mockRestore();
    destroy.mockRestore();
    device.destroy();
  }
});

it('publishes float32 thresholds for derived fields and preserves precision only on copied window fields', () => {
  const below = Math.fround(0.7);
  const source = createLayer(
    {
      name: 'Grid',
      summary: [
        {label: 'float32Fields', value: JSON.stringify(['Reading', 'windowCount'])},
        {
          label: 'grid',
          value: JSON.stringify({
            width: 2,
            height: 1,
            firstCenter: [0, 0],
            spacing: [1, 1],
            float32Cells: {windowMean: [0], mixed: [1]}
          })
        }
      ],
      features: [0, 1].map(index => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [index, 0]},
        properties: {Reading: below, windowCount: below, windowMean: below, mixed: below}
      }))
    },
    'grid'
  );
  const input = {...createInput(), layer: source, rows: [1]};
  const dataset = assembleWindows(input, 1, {
    counts: Uint32Array.of(1),
    valid: Uint32Array.of(1),
    sums: Float32Array.of(below),
    means: Float32Array.of(below),
    deviations: Float32Array.of(0)
  });
  expect(
    JSON.parse(
      String(dataset.summary?.find(entry => entry.label === 'float32Fields')?.value)
    ).sort()
  ).toEqual(['Reading', 'differenceFromMean', 'windowMean', 'windowSum']);
  const grid = JSON.parse(String(dataset.summary?.find(entry => entry.label === 'grid')?.value));
  expect(grid.float32Cells).toEqual({mixed: [1]});
  const windows = createLayer(dataset, 'windows');
  const filter = (field: string) =>
    compileAttributeQuery(windows, {
      match: 'all',
      rules: [{field, operator: 'atLeast', value: 0.7}]
    })(0);
  expect(filter('windowMean')).toBe(true);
  expect(filter('Reading')).toBe(true);
  const trend = createLayer(
    assembleTrends(
      input,
      [{identifier: 'A', rows: [{index: 0, time: 0}]}],
      [{valid: 1, slope: below, rSquared: below}]
    ),
    'trends'
  );
  for (const field of ['changePerDay', 'rSquared']) {
    expect(
      compileAttributeQuery(trend, {
        match: 'all',
        rules: [{field, operator: 'atLeast', value: 0.7}]
      })(0)
    ).toBe(true);
  }
});

it('preserves copied zone fields, grid cells and counts when there are no stops', async () => {
  const rounded = Math.fround(0.7);
  const zones = createLayer(
    {
      name: 'Grid zones',
      summary: [
        {label: 'float32Fields', value: JSON.stringify(['Measure', 'dwellMinutes', 'tracks'])},
        {
          label: 'grid',
          value: JSON.stringify({
            width: 2,
            height: 1,
            firstCenter: [0.5, 0.5],
            spacing: [1, 1],
            float32Bands: ['meanMinutes'],
            float32Cells: {Filled: [1], visits: [0]}
          })
        }
      ],
      features: [0, 1].map(left => ({
        type: 'Feature',
        geometry: {
          type: 'Polygon',
          coordinates: [
            [
              [left, 0],
              [left + 1, 0],
              [left + 1, 1],
              [left, 1],
              [left, 0]
            ]
          ]
        },
        properties: {
          Measure: rounded,
          Filled: rounded,
          visits: rounded,
          tracks: rounded,
          dwellMinutes: rounded,
          meanMinutes: rounded
        }
      }))
    },
    'zones'
  );
  const input = createInput();
  const run = {
    ...input,
    rows: [],
    layers: [layer, zones],
    values: {...input.values, zones: zones.id, slow: 0, gap: 1}
  };
  for (const dataset of [assembleDwell(run, zones, 0, 0), await analyzeTracks(run, 'zones')]) {
    expect(getReportSummary(dataset)?.map(item => item.value)).toEqual([0, 0, 0]);
    expect(dataset.summary?.find(item => item.label === 'float32Fields')?.value).toBe(
      '["Measure"]'
    );
    const grid = JSON.parse(String(dataset.summary?.find(item => item.label === 'grid')?.value));
    expect(grid.float32Bands).toEqual([]);
    expect(grid.float32Cells).toEqual({Filled: [1]});
    const result = createLayer(dataset, 'dwell');
    const matches = (field: string) =>
      result.features.map((_, row) =>
        compileAttributeQuery(result, {
          match: 'all',
          rules: [{field, operator: 'atLeast', value: 0.7}]
        })(row)
      );
    expect(matches('Measure')).toEqual([true, true]);
    expect(matches('Filled')).toEqual([true, true]);
    expect(result.features[0].properties).toMatchObject({
      visits: 0,
      tracks: 0,
      dwellMinutes: 0,
      meanMinutes: null
    });
  }
});
