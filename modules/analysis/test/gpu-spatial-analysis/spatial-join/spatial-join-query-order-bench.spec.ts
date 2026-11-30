// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Opt-in timing comparison: yarn test-benchmarks. The equality checks also run in
// spatial-join-query-order.spec.ts.
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  createClusteredQueryScene,
  createNeighborRun,
  createSegments
} from './spatial-join-query-order-fixtures';
import {createPolygonJoinRun} from './spatial-join-sort-utils';

const median = (values: number[]) =>
  [...values].sort((left, right) => left - right)[Math.floor(values.length / 2)];

/** A/B harness: logs paired GPU times of querySort off and on (1e6 clustered points, ~5e4 polygons). */
it('A/B: querySort off vs on, 1e6 clustered points against ~5e4 polygons', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {columns, squares, points} = createClusteredQueryScene(1_000_000);
  const lines: string[] = [];
  const runs = {
    off: createPolygonJoinRun(device, squares, points, {
      spatialSort: true,
      candidateCapacity: points.length,
      querySort: false
    }),
    on: createPolygonJoinRun(device, squares, points, {
      spatialSort: true,
      candidateCapacity: points.length,
      querySort: true
    })
  };
  const expected = await runs.off.readResult();
  const actual = await runs.on.readResult();
  expect(actual).toEqual(expected);
  for (let index = 0; index < 3; index++) {
    await runs.off.encodeAndWait();
    await runs.on.encodeAndWait();
  }
  const samples: Record<'off' | 'on', number[]> = {off: [], on: []};
  for (let repeat = 0; repeat < 5; repeat++) {
    for (const mode of (repeat % 2 === 0 ? ['off', 'on'] : ['on', 'off']) as ('off' | 'on')[]) {
      const timings: number[] = [];
      for (let index = 0; index < 10; index++) {
        const start = performance.now();
        await runs[mode].encodeAndWait();
        timings.push(performance.now() - start);
      }
      samples[mode].push(median(timings));
    }
  }
  runs.off.destroy();
  runs.on.destroy();
  const off = median(samples.off);
  const on = median(samples.on);
  lines.push(
    `pip 1e6 clustered x ${squares.length} polygons: off ${off.toFixed(2)} ms  on ${on.toFixed(2)} ms  on/off ${(on / off).toFixed(3)}`
  );

  const segments = createSegments(50000, columns, 142);
  for (const neighborCount of [1, 4]) {
    const neighborRuns = {
      off: createNeighborRun(device, segments, points, {
        neighborCount,
        maxDistance: 2,
        querySort: false
      }),
      on: createNeighborRun(device, segments, points, {
        neighborCount,
        maxDistance: 2,
        querySort: true
      })
    };
    const neighborExpected = await neighborRuns.off.read();
    const neighborActual = await neighborRuns.on.read();
    expect(neighborActual).toEqual(neighborExpected);
    const neighborSamples: Record<'off' | 'on', number[]> = {off: [], on: []};
    for (let repeat = 0; repeat < 5; repeat++) {
      for (const mode of (repeat % 2 === 0 ? ['off', 'on'] : ['on', 'off']) as ('off' | 'on')[]) {
        await neighborRuns[mode].encodeAndWait();
        const timings: number[] = [];
        for (let index = 0; index < 5; index++) {
          const start = performance.now();
          await neighborRuns[mode].encodeAndWait();
          timings.push(performance.now() - start);
        }
        neighborSamples[mode].push(median(timings));
      }
    }
    neighborRuns.off.destroy();
    neighborRuns.on.destroy();
    const neighborOff = median(neighborSamples.off);
    const neighborOn = median(neighborSamples.on);
    lines.push(
      `nearest k=${neighborCount} 1e6 clustered x 5e4 segments: off ${neighborOff.toFixed(2)} ms  on ${neighborOn.toFixed(2)} ms  on/off ${(neighborOn / neighborOff).toFixed(3)}`
    );
  }
  // eslint-disable-next-line no-console
  console.log(`QUERY-SORT-AB\n${lines.join('\n')}`);
}, 900000);
