// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {afterEach, expect, test, vi} from 'vitest';
import * as sessions from '../src/interpolation/session';
import {parseMapFeatures} from '../src/map/features';
import {compileAttributeQuery} from '../src/workspace/attributes';
import * as devices from '../src/workspace/processing/gpu/device';
import {gridResult, type PointGrid} from '../src/workspace/processing/points-grid';
import {interpolatePoints} from '../src/workspace/processing/points-interpolation';
import {zonesTool} from '../src/workspace/processing/raster-zones';
import type {ToolRun} from '../src/workspace/processing/types';
import {createLayer} from '../src/workspace/session';

const samples = createLayer(
  {name: 'Stations', features: parseMapFeatures('lon,lat,reading\n0,0,0.7\n1,1,0.7')},
  'stations'
);

function makeRun(): ToolRun {
  return {
    layer: samples,
    layers: [samples],
    kind: samples.kind,
    rows: [0, 1],
    signal: new AbortController().signal,
    values: {
      field: 'reading',
      resolution: 4,
      radius: 100,
      minimum: 1,
      neighbors: 2,
      power: 2,
      manual: true,
      model: 'exponential',
      range: 50,
      sill: 1,
      nugget: 0.1
    }
  };
}

function readback(words: Float32Array | Uint32Array) {
  return {readAsync: vi.fn(async () => new Uint8Array(words.buffer))};
}

function mockPrediction(kriging = false, signal?: AbortSignal) {
  const positions = {destroy: vi.fn()};
  const measurements = {destroy: vi.fn()};
  const release = vi.fn();
  const values = readback(new Float32Array(16).fill(0.7));
  const destroy = vi.fn();
  const createBuffer = vi.fn().mockReturnValueOnce(positions).mockReturnValueOnce(measurements);
  vi.spyOn(devices, 'acquireSharedDevice').mockResolvedValueOnce({
    device: {createBuffer} as unknown as Awaited<
      ReturnType<typeof devices.acquireSharedDevice>
    >['device'],
    release,
    signal
  });
  if (kriging) {
    const session = {
      destroy,
      run: () => ({
        values,
        variance: readback(new Float32Array(16).fill(0.49)),
        crossValidation: {
          predictions: readback(new Float32Array(2).fill(0.7)),
          variance: readback(new Float32Array(2).fill(0.49))
        },
        status: {
          invalidCount: readback(new Uint32Array(1)),
          unresolvedCount: readback(new Uint32Array(1))
        }
      })
    };
    vi.spyOn(sessions, 'createKrigingSession').mockResolvedValueOnce(
      session as unknown as Awaited<ReturnType<typeof sessions.createKrigingSession>>
    );
  } else {
    const session = {
      destroy,
      run: () => ({values, counts: readback(new Uint32Array(16).fill(2))})
    };
    vi.spyOn(sessions, 'createIDWSession').mockResolvedValueOnce(
      session as unknown as Awaited<ReturnType<typeof sessions.createIDWSession>>
    );
  }
  return {positions, measurements, release, destroy, values};
}

afterEach(() => {
  vi.restoreAllMocks();
});

test.each([false, true])('publishes float32 interpolation bands with kriging=%s', async kriging => {
  mockPrediction(kriging);
  const result = await interpolatePoints(makeRun(), kriging);
  const data = createLayer(result, 'interpolation');
  const metadata = result.summary?.find(entry => entry.label === 'grid')?.value;
  expect(JSON.parse(String(metadata))).toEqual({
    width: 4,
    height: 4,
    spacing: [0.25, 0.25],
    firstCenter: [0.125, 0.875],
    float32Bands: kriging ? ['Estimate', 'Variance'] : ['Estimate']
  });
  expect(data.features[0].properties['Estimate']).toBe(Math.fround(0.7));
  expect(
    compileAttributeQuery(data, {
      match: 'all',
      rules: [{field: 'Estimate', operator: 'atLeast', value: 0.7}]
    })(0)
  ).toBe(true);
});

test.each([
  false,
  true
])('point-grid precision reaches filters and zonal exposure, float32=%s', async float32 => {
  const grid: PointGrid = {bounds: [0, 0, 1, 1], width: 2, height: 2, size: 4};
  const run = makeRun();
  const dataset = gridResult(
    grid,
    run,
    'Period change',
    'After',
    'Fixture',
    () => ({After: Math.fround(0.7), 'After count': 1}),
    false,
    float32 ? ['After'] : []
  );
  const layer = createLayer(dataset, 'periods');
  const matches = compileAttributeQuery(layer, {
    match: 'all',
    rules: [{field: 'After', operator: 'atLeast', value: 0.7}]
  });
  expect([0, 1, 2, 3].filter(matches)).toHaveLength(4);
  const zones = createLayer(
    {
      name: 'Coverage',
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
                [0, 1],
                [0, 0]
              ]
            ]
          },
          properties: {}
        }
      ]
    },
    'coverage'
  );
  const result = await zonesTool.run({
    ...run,
    layer,
    layers: [layer, zones],
    kind: layer.kind,
    rows: [0, 1, 2, 3],
    values: {field: 'After', zones: zones.id, threshold: 0.7}
  });
  expect(result.features[0].properties['Above threshold']).toBe(4);
});

test.each([
  false,
  true
])('releases every interpolation resource after throws, failed readback=%s', async failedReadback => {
  const {positions, measurements, destroy, release, values} = mockPrediction();
  const firstCleanupError = new Error('Session destructor threw');
  const secondCleanupError = new Error('Measurement destructor threw');
  const readError = new Error('Prediction readback failed');
  destroy.mockImplementation(() => {
    throw firstCleanupError;
  });
  measurements.destroy.mockImplementation(() => {
    throw secondCleanupError;
  });
  if (failedReadback) values.readAsync.mockRejectedValueOnce(readError);
  const cleanupError = {errors: [firstCleanupError, secondCleanupError]};
  await expect(interpolatePoints(makeRun(), false)).rejects.toMatchObject(
    failedReadback ? {cause: readError, errors: [readError, cleanupError]} : cleanupError
  );
  expect(destroy).toHaveBeenCalledExactlyOnceWith();
  expect(measurements.destroy).toHaveBeenCalledExactlyOnceWith();
  expect(positions.destroy).toHaveBeenCalledExactlyOnceWith();
  expect(release).toHaveBeenCalledExactlyOnceWith();
});

test('a withdrawn device loan prevents publishing completed readback', async () => {
  const loan = new AbortController();
  const {positions, measurements, destroy, release, values} = mockPrediction(false, loan.signal);
  const reason = new Error('Device loan withdrawn');
  values.readAsync.mockImplementationOnce(async () => {
    loan.abort(reason);
    return new Uint8Array(new Float32Array(16).fill(0.7).buffer);
  });
  await expect(interpolatePoints(makeRun(), false)).rejects.toBe(reason);
  expect(destroy).toHaveBeenCalledOnce();
  expect(measurements.destroy).toHaveBeenCalledOnce();
  expect(positions.destroy).toHaveBeenCalledOnce();
  expect(release).toHaveBeenCalledOnce();
});
