// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUTrajectoryMetrics} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {expect, it, vi} from 'vitest';
import {greatCircleDistance} from '../src/map/projection';
import {createLayer, type MapLayer} from '../src/workspace/session';
import fleetDwell from '../src/workspace/processing/gpu/fleet-dwell';
import filterByAttribute from '../src/workspace/processing/gpu/filter';
import {runMotionGraph} from '../src/workspace/processing/gpu/gm-2-graph';
import {readFloat32Buffer} from '../src/workspace/processing/gpu/pack';
import rollingWindow from '../src/workspace/processing/gpu/rolling-window';
import seriesTrend from '../src/workspace/processing/gpu/series-trend';
import trackStops from '../src/workspace/processing/gpu/track-stops';
import {analyzeTracks} from '../src/workspace/processing/motion-tracks';
import {temporalTools} from '../src/workspace/processing/motion-time';
import {processingTools, runTool} from '../src/workspace/processing/registry';
import {getReportSummary} from '../src/workspace/processing/result-data';
import type {ToolRun, ToolValues} from '../src/workspace/processing/types';

const BASE_TIME = 1_704_067_200_000;
const DAY = 86_400_000;
const MEASUREMENTS = {measurement: 'Reading', group: 'Track'};

function createObservations(
  rows: readonly {
    time: number | string | null;
    track?: string;
    reading?: number | null;
    point?: [number, number];
  }[]
) {
  return createLayer(
    {
      name: 'Observations',
      features: rows.map(({point = [0, 0], track = 'A', time, reading}, index) => ({
        type: 'Feature',
        id: index,
        geometry: {type: 'Point', coordinates: point},
        properties: {
          Track: track,
          Time: typeof time === 'number' ? BASE_TIME + time : time,
          Reading: reading ?? null
        }
      }))
    },
    'observations'
  );
}

function createZones(south = -1, north = 1) {
  return createLayer(
    {
      name: 'Zones',
      features: [
        [-2, 0],
        [0, 2],
        [8, 9]
      ].map(([west, east], index) => ({
        type: 'Feature',
        geometry: {
          type: 'Polygon',
          coordinates: [
            [
              [west, south],
              [east, south],
              [east, north],
              [west, north],
              [west, south]
            ]
          ]
        },
        properties: {Zone: index}
      }))
    },
    'zones'
  );
}

async function getDevice() {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('GM-2 parity tests require WebGPU.');
  return device;
}

function createRun(
  device: Device,
  layer: MapLayer,
  values: ToolValues,
  rows = layer.features.map((_, index) => index),
  extra: MapLayer[] = []
): ToolRun {
  return {
    device,
    layer,
    rows,
    layers: [layer, ...extra],
    kind: layer.kind,
    values: {unit: 'milliseconds', time: 'Time', ...values},
    signal: new AbortController().signal
  };
}

const runCpuWindow = temporalTools.find(tool => tool.id === 'rolling-window')!.run;
const runCpuTrend = temporalTools.find(tool => tool.id === 'series-trend')!.run;

it('computes trailing windows with exact decimal boundaries, time ties, missing values and selected order', async () => {
  const device = await getDevice();
  const destroy = vi.spyOn(device, 'destroy');
  try {
    const layer = createObservations([
      {time: 0, reading: 4},
      {time: 120_600},
      {time: 120_600, reading: 8},
      {time: 120_601, reading: 12},
      {time: 0, track: 'B'},
      {time: '2024-01-01', reading: 99},
      {time: null, reading: 99}
    ]);
    const input = createRun(device, layer, {...MEASUREMENTS, minutes: 2.01}, [3, 1, 2, 0, 4]);
    const progress = vi.fn();
    const cpu = await runCpuWindow(input);
    const gpu = await rollingWindow.run({...input, progress});
    expect(gpu.source).toMatch(/WebGPU.*GPUIntervalOverlapJoin/);
    expect(getReportSummary(gpu)).toEqual(cpu.summary);
    expect(gpu.features).toEqual(cpu.features);
    expect(
      gpu.features.map(feature => [
        feature.id,
        feature.properties['windowCount'],
        feature.properties['windowValid'],
        feature.properties['windowMean']
      ])
    ).toEqual([
      [3, 3, 2, 10],
      [1, 3, 2, 6],
      [2, 3, 2, 6],
      [0, 1, 1, 4],
      [4, 1, 0, null]
    ]);
    expect(gpu.features[1].properties['differenceFromMean']).toBeNull();
    expect(progress).toHaveBeenLastCalledWith(1, expect.any(String));
    expect(destroy).not.toHaveBeenCalled();
    for (const run of [runCpuWindow, rollingWindow.run]) {
      await expect(run({...input, rows: []})).rejects.toThrow('No valid measurements');
      await expect(run({...input, rows: [2, 6]})).rejects.toThrow('Invalid timestamp');
    }
  } finally {
    destroy.mockRestore();
  }
}, 120000);

it('exposes float32 measurement, total, mean and deviation rounding in rolling windows', async () => {
  const layer = createObservations([
    {time: 0, reading: 16_777_217},
    {time: 60_000, reading: 0}
  ]);
  const input = createRun(await getDevice(), layer, {...MEASUREMENTS, minutes: 1});
  const [cpu, gpu] = await Promise.all([runCpuWindow(input), rollingWindow.run(input)]);
  expect(cpu.features[1].properties).toMatchObject({
    windowSum: 16_777_217,
    windowMean: 8_388_608.5,
    differenceFromMean: -8_388_608.5
  });
  expect(gpu.features[0].properties['windowSum']).toBe(16_777_216);
  expect(gpu.features[1].properties).toMatchObject({
    windowSum: 16_777_216,
    windowMean: 8_388_608,
    differenceFromMean: -8_388_608
  });
}, 120000);

it('fits daily slopes for two and three complete observations and retains undefined series', async () => {
  const layer = createObservations([
    {time: 2 * DAY, reading: 6},
    {time: 0, reading: 2},
    {time: DAY, reading: 4},
    {time: 2 * DAY, point: [6, 0]},
    {time: 0, track: 'B', reading: 3},
    {time: DAY, track: 'B'},
    {time: 2 * DAY, track: 'B', reading: 9},
    {time: 0, track: 'C', reading: 7},
    {time: 0, track: 'C', reading: 14},
    {time: 0, track: 'D', reading: 4},
    {time: DAY, track: 'D', reading: 4}
  ]);
  const input = createRun(await getDevice(), layer, MEASUREMENTS);
  const [cpu, gpu] = await Promise.all([runCpuTrend(input), seriesTrend.run(input)]);
  expect(gpu.source).toMatch(/WebGPU.*GPUOrdinaryLeastSquares/);
  expect(getReportSummary(gpu)).toEqual(cpu.summary);
  expect(gpu.summary).toContainEqual({label: 'Fitted', value: 3});
  expect(gpu.features.map(feature => feature.properties['valid'])).toEqual([3, 2, 2, 2]);
  expect(gpu.features[0].geometry).toBe(layer.features[3].geometry);
  for (const [index, expected] of cpu.features.entries()) {
    const {changePerDay, rSquared, ...other} = expected.properties;
    expect(gpu.features[index]).toMatchObject({geometry: expected.geometry, properties: other});
    for (const [field, value] of Object.entries({changePerDay, rSquared})) {
      const actual = gpu.features[index].properties[field];
      if (typeof value === 'number')
        expect(actual).toBeCloseTo(value, 5); // Float32 OLS, within 5e-6.
      else expect(actual).toBeNull();
    }
  }
  expect(gpu.features[0].properties['changePerDay']).toBeCloseTo(2, 5);
  expect(gpu.features[1].properties['changePerDay']).toBeCloseTo(3, 5);
  for (const run of [runCpuTrend, seriesTrend.run]) {
    await expect(run({...input, rows: []})).rejects.toThrow(
      'No series has two different observation times'
    );
    await expect(run({...input, rows: [7, 8]})).rejects.toThrow(
      'No series has two different observation times'
    );
  }
}, 120000);

it('reports when measurement rounding erases a small daily trend', async () => {
  const input = createRun(
    await getDevice(),
    createObservations([
      {time: 0, reading: 16_777_216},
      {time: DAY, reading: 16_777_217}
    ]),
    MEASUREMENTS
  );
  const [cpu, gpu] = await Promise.all([runCpuTrend(input), seriesTrend.run(input)]);
  expect(cpu.features[0].properties).toMatchObject({changePerDay: 1, rSquared: 1});
  expect(gpu.features[0].properties).toMatchObject({changePerDay: 0, rSquared: null});
}, 120000);

it('uses the first covering zone on a boundary, counts distinct tracks and preserves empty zones', async () => {
  const zones = createZones();
  const layer = createObservations([
    {time: 0},
    {time: 42_600},
    {time: 42_600},
    {time: 85_200},
    {time: 127_801, point: [4, 0]},
    {time: 170_401, point: [4, 0]},
    {time: 0, track: 'B', point: [1, 0]},
    {time: 42_600, track: 'B', point: [1, 0]},
    {time: null}
  ]);
  const input = createRun(
    await getDevice(),
    layer,
    {track: 'Track', slow: 0, gap: 0.71, minutes: 0.71, zones: zones.id},
    [7, 0, 1, 2, 3, 4, 5, 6],
    [zones]
  );
  const cpu = await analyzeTracks(input, 'zones');
  const gpu = await fleetDwell.run(input);
  expect(gpu.source).toMatch(/WebGPU.*GPUTrajectoryMetrics/);
  expect(gpu.source).toContain('moving steps below 0 m/s');
  expect(gpu.summary).toEqual(cpu.summary);
  expect(gpu.summary?.map(entry => entry.value)).toEqual([4, 3, 1]);
  expect(gpu.features).toEqual(cpu.features);
  expect(gpu.features.map(feature => feature.properties)).toMatchObject([
    {visits: 2, tracks: 1, dwellMinutes: 1.42, meanMinutes: 0.71},
    {visits: 1, tracks: 1, dwellMinutes: 0.71, meanMinutes: 0.71},
    {visits: 0, tracks: 0, dwellMinutes: 0, meanMinutes: null}
  ]);
  const empty = {...input, rows: []};
  const [emptyCpu, emptyGpu] = await Promise.all([
    analyzeTracks(empty, 'zones'),
    fleetDwell.run(empty)
  ]);
  expect(emptyGpu.features).toEqual(emptyCpu.features);
  expect(emptyGpu.summary).toEqual(emptyCpu.summary);
  expect(emptyGpu.source).toContain('fewer than two selected observations');
  const invalid = {...input, rows: [0, 8]};
  await expect(analyzeTracks(invalid, 'zones')).rejects.toThrow('Invalid timestamp');
  await expect(fleetDwell.run(invalid)).rejects.toThrow('Invalid timestamp');
}, 120000);

it('retains sub-meter latitude changes at the speed and zone boundaries', async () => {
  const zones = createZones(45, 46);
  const device = await getDevice();
  const settings = {track: 'Track', slow: 0, gap: 1, minutes: 1, zones: zones.id};
  const layer = createObservations([
    {time: 0, point: [-1, 45 - 1e-7]},
    {time: 60_000, point: [-1, 45 - 2e-7]}
  ]);
  const input = createRun(device, layer, settings, undefined, [zones]);
  const [cpu, gpu] = await Promise.all([analyzeTracks(input, 'zones'), fleetDwell.run(input)]);
  expect(cpu.summary?.map(entry => entry.value)).toEqual([0, 0, 0]);
  expect(gpu.summary).toEqual(cpu.summary);
  const stationary = createObservations([
    {time: 0, point: [-1, 45 - 1e-7]},
    {time: 60_000, point: [-1, 45 - 1e-7]}
  ]);
  const stationaryInput = createRun(device, stationary, settings, undefined, [zones]);
  const [stationaryCpu, stationaryGpu] = await Promise.all([
    analyzeTracks(stationaryInput, 'zones'),
    fleetDwell.run(stationaryInput)
  ]);
  expect(stationaryCpu.summary?.map(entry => entry.value)).toEqual([1, 0, 1]);
  expect(stationaryGpu.summary).toEqual(stationaryCpu.summary);
}, 120000);

it('falls back for a genuine seam crossing and keeps distant segments on WebGPU when split by a gap', async () => {
  const device = await getDevice();
  const tool = processingTools.find(({id}) => id === 'fleet-dwell')!;
  const zones = createZones(45, 46);
  const settings = {track: 'Track', slow: 0, gap: 1, minutes: 1, zones: zones.id};
  const seam = createObservations([
    {time: 0, point: [179, 45]},
    {time: 60_000, point: [-179, 45]}
  ]);
  await expect(
    fleetDwell.run(createRun(device, seam, settings, undefined, [zones]))
  ).rejects.toThrow(/CPU engine.*antimeridian/);
  const seamInput = createRun(device, seam, settings, undefined, [zones]);
  const automatic = await runTool(tool, seamInput);
  expect(automatic.summary).toContainEqual({label: 'Engine', value: 'CPU'});
  await expect(runTool(tool, {...seamInput, engine: 'WebGPU'})).rejects.toThrow(
    /antimeridian.*Choose the CPU engine/
  );
  const broad = createObservations([
    {time: 0, point: [150, 45]},
    {time: 30_000, point: [0, 45]},
    {time: 60_000, point: [-150, 45]}
  ]);
  await expect(
    fleetDwell.run(createRun(device, broad, settings, undefined, [zones]))
  ).rejects.toThrow(/CPU engine.*spans more than 180° of longitude/);
  const separated = createObservations([
    {time: 0, point: [179, 45]},
    {time: 60_000, point: [179, 45]},
    {time: 120_001, point: [-179, 45]},
    {time: 180_001, point: [-179, 45]}
  ]);
  const separatedInput = createRun(device, separated, settings, undefined, [zones]);
  const gpu = await runTool(tool, separatedInput);
  expect(gpu.summary).toContainEqual({label: 'Engine', value: 'WebGPU'});
  expect(gpu.summary).toContainEqual({label: 'Detected stops', value: 2});
}, 120000);

it('compares GPU stop durations with the rounded float32 minimum', async () => {
  const zones = createZones();
  const layer = createObservations([{time: 0}, {time: 16_777_219}]);
  const input = createRun(
    await getDevice(),
    layer,
    {
      track: 'Track',
      gap: 300,
      slow: 0,
      minutes: 16_777_220 / 60_000,
      zones: zones.id
    },
    undefined,
    [zones]
  );
  const [cpu, gpu] = await Promise.all([analyzeTracks(input, 'zones'), fleetDwell.run(input)]);
  expect(cpu.summary?.map(entry => entry.value)).toEqual([0, 0, 0]);
  expect(gpu.summary?.map(entry => entry.value)).toEqual([1, 1, 0]);
  expect(gpu.features[0].properties['dwellMinutes']).toBeCloseTo(16_777_220 / 60_000, 5);
}, 120000);

it('refuses a rolling-window pair count beyond its exact-output capacity', async () => {
  const layer = createObservations(Array.from({length: 1001}, () => ({time: 0, reading: 1})));
  const input = createRun(await getDevice(), layer, {...MEASUREMENTS, minutes: 1});
  const progress = vi.fn();
  await expect(rollingWindow.run({...input, progress})).rejects.toThrow(
    '1000000 window pairs limit'
  );
  expect(progress).toHaveBeenLastCalledWith(0.25, 'Counting time-window pairs on WebGPU');
}, 120000);

it('runs the ordinary one-second rolling-window workload on CPU in Automatic', async () => {
  const tool = processingTools.find(({id}) => id === 'rolling-window')!;
  const layer = createObservations(
    Array.from({length: 1500}, (_, index) => ({time: index * 1000, reading: index}))
  );
  const input = createRun(await getDevice(), layer, {...MEASUREMENTS, minutes: 60});
  const result = await runTool(tool, input);
  expect(result.summary).toContainEqual({label: 'Engine', value: 'CPU'});
  expect(result.features).toHaveLength(1500);
  expect(result.features[1499].properties).toMatchObject({
    windowCount: 1500,
    windowSum: 1_124_250,
    windowMean: 749.5
  });
  await expect(runTool(tool, {...input, engine: 'WebGPU'})).rejects.toThrow(
    /1000000 window pairs limit.*choose the CPU engine/i
  );
}, 120000);

it('applies the strict WebGPU speed boundary to a nonzero step', async () => {
  const device = await getDevice();
  const zones = createZones();
  const first: [number, number] = [0, 0];
  const last: [number, number] = [180, 0];
  const milliseconds = 1024;
  const layer = createObservations([
    {time: 0, point: first},
    {time: milliseconds, point: last}
  ]);
  const signal = new AbortController().signal;
  const distance = await runMotionGraph(
    device,
    signal,
    'dwell-speed-boundary',
    async ({graph, storage, submit}) => {
      const trackLengths = storage('lengths', 'float32', 1);
      graph.add(
        new GPUTrajectoryMetrics({
          spatialContext: {
            coordinateSpace: 'longitude-latitude',
            metric: 'great-circle',
            units: 'meters'
          },
          positions: storage('positions', 'float32x2', new Float32Array([...first, ...last])).view,
          timestamps: storage('times', 'float32', new Float32Array([0, milliseconds])).view,
          trackOffsets: storage('offsets', 'uint32', new Uint32Array([0, 2])).view,
          output: {trackLengths: trackLengths.view}
        })
      );
      await submit();
      return (await readFloat32Buffer(trackLengths.buffer, signal, 1))[0];
    }
  );
  expect(distance).toBeGreaterThan(0);
  // Dividing and multiplying by 1024 preserves the measured float32 cutoff exactly.
  const slow = (distance / milliseconds) * 1000;
  const input = createRun(
    device,
    layer,
    {track: 'Track', gap: 1, slow, minutes: 0, zones: zones.id},
    undefined,
    [zones]
  );
  const cpu = await analyzeTracks(input, 'zones');
  const equal = await fleetDwell.run(input);
  const higher = await fleetDwell.run({
    ...input,
    values: {...input.values, slow: slow * (1 + 2 ** -20)}
  });
  expect(cpu.summary?.[0].value).toBe(
    Number(greatCircleDistance(first, last) / (milliseconds / 1000) <= slow)
  );
  expect(equal.summary?.[0].value).toBe(0);
  expect(higher.summary?.[0].value).toBe(1);
}, 120000);

it('finds the same five-minute stop at high latitude in Detect stops and Dwell by zone', async () => {
  const device = await getDevice();
  const layer = createObservations(
    Array.from({length: 301}, (_, index) => ({
      time: index * 1000,
      point: [12, 60 + index * 0.0000009]
    }))
  );
  const zones = createLayer(
    {
      name: 'High latitude',
      features: [
        {
          type: 'Feature',
          geometry: {
            type: 'Polygon',
            coordinates: [
              [
                [11, 59],
                [13, 59],
                [13, 61],
                [11, 61],
                [11, 59]
              ]
            ]
          },
          properties: {Zone: 'A'}
        }
      ]
    },
    'zones'
  );
  const input = createRun(
    device,
    layer,
    {track: 'Track', slow: 0.3, gap: 1, minutes: 5, zones: zones.id},
    undefined,
    [zones]
  );
  const stops = await trackStops.run(input);
  expect(stops.features).toHaveLength(1);
  expect(stops.features[0].properties).toMatchObject({observations: 301, dwellMinutes: 5});
  const gpu = await fleetDwell.run(input);
  expect(gpu.summary?.map(entry => entry.value)).toEqual([1, 1, 0]);
  expect(gpu.features[0].properties).toMatchObject({visits: 1, tracks: 1, dwellMinutes: 5});
  expect(gpu.features).toEqual((await analyzeTracks(input, 'zones')).features);
}, 120000);

it('filters published WebGPU windows and trends at the original decimal threshold', async () => {
  const device = await getDevice();
  const windowSource = createObservations([
    {time: 0, reading: 0.7},
    {time: DAY, reading: 0.5}
  ]);
  const window = createLayer(
    await rollingWindow.run(createRun(device, windowSource, {...MEASUREMENTS, minutes: 1})),
    'windows'
  );
  expect(window.features[0].properties['windowMean']).toBe(Math.fround(0.7));
  const windowsKept = await filterByAttribute.run(
    createRun(device, window, {field: 'windowMean', operator: 'atLeast', value: 0.7})
  );
  expect(windowsKept.features.map(feature => feature.id)).toEqual([0]);
  const trendSource = createObservations([
    {time: 0, reading: 0},
    {time: DAY, reading: 0.7},
    {time: 0, track: 'B', reading: 0},
    {time: DAY, track: 'B', reading: 0.5}
  ]);
  const trend = createLayer(
    await seriesTrend.run(createRun(device, trendSource, MEASUREMENTS)),
    'trends'
  );
  expect(trend.features[0].properties['changePerDay']).toBe(Math.fround(0.7));
  const trendsKept = await filterByAttribute.run(
    createRun(device, trend, {field: 'changePerDay', operator: 'atLeast', value: 0.7})
  );
  expect(trendsKept.features.map(feature => feature.properties['series'])).toEqual(['A']);
}, 120000);
