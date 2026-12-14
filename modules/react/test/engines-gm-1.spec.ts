// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {beforeAll, expect, it, vi} from 'vitest';
import type {Device} from '@luma.gl/core/api';
import {type MapFeature, validateMapFeatures} from '../src/map/features';
import trackPaths from '../src/workspace/processing/gpu/track-paths';
import trackQuality from '../src/workspace/processing/gpu/track-quality';
import trackResample from '../src/workspace/processing/gpu/track-resample';
import trackStops from '../src/workspace/processing/gpu/track-stops';
import {analyzeTracks} from '../src/workspace/processing/motion-tracks';
import {getReportSummary} from '../src/workspace/processing/result-data';
import type {ToolRun, ToolValues} from '../src/workspace/processing/types';
import {createLayer, filterRows, loadLayers, saveLayers} from '../src/workspace/session';

const EPOCH = 1700000000000;
let device: Device;
beforeAll(async () => {
  const shared = await getWebGPUTestDevice();
  if (!shared) throw new Error('Track engine tests require WebGPU.');
  device = shared;
});

type Fix = readonly [
  elapsedMilliseconds: number | null,
  longitude: number,
  latitude?: number,
  track?: string
];

function makeInput(
  fixes: Fix[],
  values: ToolValues = {},
  rows = fixes.map((_, index) => index)
): ToolRun {
  const layer = createLayer(
    {
      name: 'Trajectory fixes',
      features: fixes.map(
        ([elapsed, longitude, latitude = 0, track = 'A']): MapFeature => ({
          type: 'Feature',
          geometry: {type: 'Point', coordinates: [longitude, latitude]},
          properties: {Track: track, Time: elapsed === null ? null : EPOCH + elapsed}
        })
      )
    },
    'track-fixes'
  );
  return {
    layer,
    rows,
    layers: [layer],
    kind: layer.kind,
    device,
    signal: new AbortController().signal,
    values: {
      track: 'Track',
      time: 'Time',
      unit: 'milliseconds',
      gap: 0.71,
      maximumSpeed: 3,
      mode: 'point',
      slow: 0.3,
      minutes: 0.71,
      interval: 15,
      ...values
    }
  };
}

const POINT_FIXES: Fix[] = [
  [0, 0],
  [42600, 0.002],
  [42600, 0.003],
  [85201, 0.006]
];

function expectFields(
  actual: MapFeature['properties'],
  expected: MapFeature['properties'],
  tolerances: Record<string, number> = {}
) {
  expect(Object.keys(actual).sort()).toEqual(Object.keys(expected).sort());
  for (const [key, value] of Object.entries(expected)) {
    const tolerance = tolerances[key];
    if (typeof value === 'number' && tolerance !== undefined) {
      expect(Math.abs(Number(actual[key]) - value), key).toBeLessThanOrEqual(tolerance);
    } else {
      expect(actual[key], key).toEqual(value);
    }
  }
}

it('publishes raw quality in selection order for both modes, including duplicates and gap equality', async () => {
  const destroys = vi.spyOn(device, 'destroy');
  const progress = vi.fn();
  try {
    for (const [mode, flags] of [
      ['point', [12, 0, 4, 2]],
      ['step', [12, 4, 0, 2]]
    ] as const) {
      const input = {...makeInput(POINT_FIXES, {mode}, [3, 1, 0, 2]), progress};
      const cpu = await analyzeTracks(input, 'quality');
      const gpu = await trackQuality.run(input);
      expect(gpu.source).toContain('WebGPU (addTrackQualityRecipe');
      expect(getReportSummary(gpu)).toEqual(getReportSummary(cpu));
      expect(gpu.summary?.find(item => item.label === 'float32Fields')?.value).toBe(
        JSON.stringify(['stepMeters', 'trackMeters'])
      );
      expect(gpu.features.map(feature => feature.properties.qualityFlags)).toEqual(flags);
      expect(gpu.features.map(feature => feature.geometry)).toEqual(
        cpu.features.map(feature => feature.geometry)
      );
      // At these short near-equatorial distances, allow a centimetre and 0.001 m/s for float32.
      const tolerances = {
        stepMeters: 0.01,
        speedMetersPerSecond: 0.001,
        trackMeters: 0.01,
        trackMaximumSpeed: 0.001
      };
      gpu.features.forEach((feature, index) =>
        expectFields(feature.properties, cpu.features[index].properties, tolerances)
      );
      expectFields(gpu.table![0], cpu.table![0], {Meters: 0.01, 'Peak (m/s)': 0.001});
    }
    expect(progress).toHaveBeenLastCalledWith(1, 'Track quality complete');
    expect(destroys).not.toHaveBeenCalled();
  } finally {
    destroys.mockRestore();
  }
}, 120000);

it('builds paths at the inclusive gap boundary, splits tied times and keeps display lines at the seam', async () => {
  const input = makeInput([
    [0, 179.75],
    [42600, -179.75],
    [42600, 1],
    [60000, 1.01],
    [120000, 2]
  ]);
  const cpu = await analyzeTracks(input, 'paths');
  const gpu = await trackPaths.run(input);
  expect(gpu.source).toContain('WebGPU (GPUTrajectorySplit, GPUTrajectoryMetrics');
  expect(getReportSummary(gpu) ?? []).toEqual(getReportSummary(cpu) ?? []);
  expect(gpu.summary).toEqual([
    {label: 'float32Fields', value: JSON.stringify(['meters', 'displacementMeters'])}
  ]);
  expect(cpu.summary).toBeUndefined();
  expect(gpu.features.map(feature => feature.geometry)).toEqual(
    cpu.features.map(feature => feature.geometry)
  );
  expect(gpu.features).toHaveLength(2);
  expect(gpu.features[0].geometry.type).toBe('MultiLineString');
  expect(gpu.features.map(feature => feature.properties.observations)).toEqual([2, 2]);
  // The fixture includes one absolute longitude near 180 degrees. Allow one decimetre.
  gpu.features.forEach((feature, index) =>
    expectFields(feature.properties, cpu.features[index].properties, {
      meters: 0.1,
      displacementMeters: 0.1,
      meanSpeed: 0.01,
      maximumSpeed: 0.01
    })
  );
  const [restored] = loadLayers(saveLayers([createLayer(gpu, 'measured-paths')]));
  for (const field of ['meters', 'displacementMeters']) {
    const stored = Number(gpu.features[0].properties[field]);
    const threshold = stored * (1 + 2 ** -26);
    expect(threshold).toBeGreaterThan(stored);
    expect(Math.fround(threshold)).toBe(stored);
    expect(
      filterRows(restored, {
        attributes: {
          match: 'all',
          rules: [{field, operator: 'between', value: [threshold, threshold]}]
        }
      })
    ).toEqual([0]);
  }
}, 120000);

it('detects a slow run at the inclusive decimal duration and gap limits, then separates a tied arrival', async () => {
  const input = makeInput(
    [
      [0, 179.9999],
      [249000, -179.9999],
      [498000, -179.9998],
      [498000, 1],
      [747000, 1],
      [996000, 1]
    ],
    {gap: 4.15, minutes: 8.3}
  );
  const cpu = await analyzeTracks(input, 'stops');
  const gpu = await trackStops.run(input);
  expect(gpu.source).toContain(
    'WebGPU (GPUTrajectorySplit, GPUTrajectoryMetrics, GPUSegmentedReduction)'
  );
  expect(gpu.summary).toEqual(cpu.summary);
  expect(gpu.features).toHaveLength(2);
  for (const [index, feature] of gpu.features.entries()) {
    expect(feature.geometry.type).toBe('Point');
    const geometry = feature.geometry as GeoJSON.Point;
    const expected = cpu.features[index].geometry as GeoJSON.Point;
    expect(geometry.coordinates[0]).toBeCloseTo(expected.coordinates[0], 5);
    expect(geometry.coordinates[1]).toBeCloseTo(expected.coordinates[1], 6);
    expectFields(feature.properties, cpu.features[index].properties);
  }
  expect(gpu.features[0].properties).toMatchObject({observations: 3, dwellMinutes: 8.3});
}, 120000);

it('samples each segment on its own fixed clock and attributes exact fixes to the incoming leg', async () => {
  const input = makeInput(
    [
      [0, 179.75],
      [30000, -179.75],
      [65000, -179.5],
      [65000, 1],
      [95000, 1.25],
      [135000, 5, 0, 'B'],
      [160000, 5.25, 0, 'B']
    ],
    {gap: 0.6}
  );
  const progress = vi.fn();
  await expect(trackResample.run({...input, progress, outputLimits: {rows: 9}})).rejects.toThrow(
    /9-row output budget/
  );
  expect(progress).toHaveBeenLastCalledWith(0.25, 'Splitting tracks at gaps on WebGPU');
  const cpu = await analyzeTracks(input, 'resample');
  const gpu = await trackResample.run({...input, outputLimits: {rows: 10, cells: 110}});
  expect(gpu.source).toContain('WebGPU (GPUTrajectorySplit, GPUTrajectoryResample');
  expect(gpu.summary).toEqual(cpu.summary);
  expect(gpu.features).toHaveLength(10);
  for (const [index, feature] of gpu.features.entries()) {
    expect(feature.geometry.type).toBe('Point');
    const geometry = feature.geometry as GeoJSON.Point;
    const expected = cpu.features[index].geometry as GeoJSON.Point;
    expect(geometry.coordinates[0]).toBeCloseTo(expected.coordinates[0], 5);
    expect(geometry.coordinates[1]).toBeCloseTo(expected.coordinates[1], 6);
    expectFields(feature.properties, cpu.features[index].properties, {stepSpeed: 0.01});
  }
  expect(gpu.features[1].geometry).toEqual({type: 'Point', coordinates: [180, 0]});
  expect(gpu.features[2].properties).toMatchObject({elapsedSeconds: 30, interpolated: false});
  expect(gpu.features[2].properties.stepSpeed).toBe(gpu.features[1].properties.stepSpeed);
}, 120000);

it('compares gap flags, shared rounded gap boundaries and interpolated coordinates', async () => {
  const roundedDown = 2 ** 24;
  const qualityInput = makeInput(
    [
      [0, 0],
      [roundedDown + 1, 0]
    ],
    {gap: roundedDown / 60000}
  );
  expect((await analyzeTracks(qualityInput, 'quality')).features[1].properties.qualityFlags).toBe(
    8
  );
  expect((await trackQuality.run(qualityInput)).features[1].properties.qualityFlags).toBe(0);
  const roundedUp = 2 ** 24 + 4;
  const gapInput = makeInput(
    [
      [0, 0],
      [roundedUp, 0.25]
    ],
    {
      gap: (roundedUp - 1) / 60000,
      interval: 16000
    }
  );
  expect((await analyzeTracks(gapInput, 'paths')).features).toHaveLength(1);
  expect((await trackPaths.run(gapInput)).features).toHaveLength(1);
  expect((await analyzeTracks(gapInput, 'resample')).features).toHaveLength(2);
  expect((await trackResample.run(gapInput)).features).toHaveLength(2);

  const interpolated = makeInput(
    [
      [0, 0],
      [45000, 0.1]
    ],
    {gap: 1}
  );
  const cpu = (await analyzeTracks(interpolated, 'resample')).features[1].geometry;
  const gpu = (await trackResample.run(interpolated)).features[1].geometry;
  expect(gpu).not.toEqual(cpu);
  expect((gpu as GeoJSON.Point).coordinates[0]).toBeCloseTo(
    (cpu as GeoJSON.Point).coordinates[0],
    6
  );
}, 120000);

it('keeps geographic stop centers for winding tracks and exposes the strict moving-speed cutoff', async () => {
  const loop = makeInput(
    [
      [0, 0],
      [60000, 120],
      [120000, -120]
    ],
    {slow: 300000, gap: 1}
  );
  expect((await analyzeTracks(loop, 'stops')).features[0].geometry).toEqual({
    type: 'Point',
    coordinates: [0, 0]
  });
  const center = (await trackStops.run(loop)).features[0].geometry as GeoJSON.Point;
  expect(center.coordinates[0]).toBeCloseTo(0, 5);

  const pair = makeInput(
    [
      [0, 0],
      [1024, 0.5]
    ],
    {minutes: 0}
  );
  const cpuPath = (await analyzeTracks(pair, 'paths')).features[0].properties;
  const gpuPath = (await trackPaths.run(pair)).features[0].properties;
  // 1024 ms is a power of two, so the contributor's multiplication is exact at
  // the f32 limit given by the very same GPU great-circle distance divided by 1024.
  expect(
    (
      await analyzeTracks(
        {...pair, values: {...pair.values, slow: Number(cpuPath.maximumSpeed)}},
        'stops'
      )
    ).features
  ).toHaveLength(1);
  const gpuLimit = Number(gpuPath.maximumSpeed);
  await expect(trackStops.run({...pair, values: {...pair.values, slow: gpuLimit}})).rejects.toThrow(
    /No stops match/
  );
  expect(
    (await trackStops.run({...pair, values: {...pair.values, slow: gpuLimit * 1.00001}})).features
  ).toHaveLength(1);
}, 120000);

it('retains a five-minute slow stop at high latitude and a stationary control', async () => {
  const slow: Fix[] = Array.from({length: 301}, (_, index) => [
    index * 1000,
    12,
    60 + index * 0.0000009,
    'Slow'
  ]);
  const stationary: Fix[] = Array.from({length: 301}, (_, index) => [
    index * 1000,
    13,
    60,
    'Stationary'
  ]);
  const input = makeInput([...slow, ...stationary], {minutes: 5, slow: 0.3});
  const cpu = await analyzeTracks(input, 'stops');
  const gpu = await trackStops.run(input);
  expect(gpu.features).toHaveLength(2);
  for (const [index, feature] of gpu.features.entries()) {
    expectFields(feature.properties, cpu.features[index].properties);
    expect(feature.properties).toMatchObject({observations: 301, dwellMinutes: 5});
    const actual = feature.geometry as GeoJSON.Point;
    const expected = cpu.features[index].geometry as GeoJSON.Point;
    expect(actual.coordinates[0]).toBeCloseTo(expected.coordinates[0], 7);
    expect(actual.coordinates[1]).toBeCloseTo(expected.coordinates[1], 7);
  }
}, 120000);

it('resamples mixed clock precision in either track order', async () => {
  const coarse: Fix[] = Array.from({length: 13}, (_, index) => [index * 1800000, 12, 0, 'Coarse']);
  const fine: Fix[] = [
    [0, 13, 0, 'Fine'],
    [30001, 13, 0, 'Fine']
  ];
  for (const fixes of [
    [...coarse, ...fine],
    [...fine, ...coarse]
  ]) {
    const input = makeInput(fixes, {gap: 30, interval: 30});
    const cpu = await analyzeTracks(input, 'resample');
    const gpu = await trackResample.run(input);
    expect(gpu.features).toHaveLength(723);
    expect(gpu.features).toEqual(cpu.features);
  }
}, 120000);

it('measures short steps far from Greenwich consistently across quality, paths, and resampling', async () => {
  const input = makeInput(
    [
      [0, 150.000006],
      [2000, 149.999994]
    ],
    {maximumSpeed: 0.3, interval: 1}
  );
  const cpuQuality = await analyzeTracks(input, 'quality');
  const gpuQuality = await trackQuality.run(input);
  const measuredSpeed = Number(gpuQuality.features[1].properties.speedMetersPerSecond);
  expect(gpuQuality.features.map(feature => feature.properties.qualityFlags)).toEqual([4, 4]);
  expect(measuredSpeed).toBeCloseTo(
    Number(cpuQuality.features[1].properties.speedMetersPerSecond),
    5
  );
  const gpuPath = (await trackPaths.run(input)).features[0].properties;
  expect(gpuPath.displacementMeters).toBeCloseTo(2 * measuredSpeed, 5);
  expect(gpuPath.meters).toBeCloseTo(2 * measuredSpeed, 5);
  const cpu = await analyzeTracks(input, 'resample');
  const gpu = await trackResample.run(input);
  const middle = gpu.features[1];
  expect((middle.geometry as GeoJSON.Point).coordinates[0]).toBeCloseTo(150, 8);
  expectFields(middle.properties, cpu.features[1].properties, {stepSpeed: 0.00001});
  expect(validateMapFeatures(gpu.features)).toHaveLength(3);
}, 120000);

it('publishes exact pole and antimeridian fixes that pass workspace validation', async () => {
  const input = makeInput(
    [
      [0, 179.9, 45.1],
      [1001, 180, 90],
      [3000, 180, 90]
    ],
    {interval: 1}
  );
  const result = await trackResample.run(input);
  expect(validateMapFeatures(result.features)).toHaveLength(4);
  expect((result.features[2].geometry as GeoJSON.Point).coordinates[1]).toBe(90);
  expect(result.features[3].geometry).toEqual({type: 'Point', coordinates: [180, 90]});
}, 120000);

it('handles empty selections, missing timestamps and cancellation without publishing partial results', async () => {
  for (const [product, engine] of [
    ['quality', trackQuality],
    ['paths', trackPaths],
    ['stops', trackStops],
    ['resample', trackResample]
  ] as const) {
    const input = makeInput([
      [0, 0],
      [1000, 0],
      [null, 0]
    ]);
    const empty = {...input, rows: []};
    if (product === 'quality') {
      expect((await engine.run(empty)).summary).toEqual(
        (await analyzeTracks(empty, product)).summary
      );
      expect((await engine.run(empty)).features).toEqual([]);
    } else {
      const emptyError = product === 'stops' ? /No stops match/ : /No connected tracks/;
      await expect(engine.run(empty)).rejects.toThrow(emptyError);
      await expect(analyzeTracks(empty, product)).rejects.toThrow(emptyError);
    }
    await expect(engine.run(input)).rejects.toThrow(/Invalid timestamp at row 3/);
    await expect(analyzeTracks(input, product)).rejects.toThrow(/Invalid timestamp at row 3/);
  }
  const controller = new AbortController();
  await expect(
    trackPaths.run({
      ...makeInput(POINT_FIXES),
      signal: controller.signal,
      progress: fraction => {
        if (fraction === 0.55) controller.abort();
      }
    })
  ).rejects.toMatchObject({name: 'AbortError'});
}, 120000);
