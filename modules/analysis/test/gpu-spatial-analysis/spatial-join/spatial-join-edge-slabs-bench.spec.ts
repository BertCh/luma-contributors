// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Opt-in timing comparison: yarn test-benchmarks. The equality checks also run in
// spatial-join-edge-slabs.spec.ts.
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {requireTestDevice} from '../../utils/require-test-device';
import {createLargeEdgeSlabRuns} from './spatial-join-edge-slabs-fixtures';

const median = (values: number[]) =>
  [...values].sort((left, right) => left - right)[Math.floor(values.length / 2)];

it('A/B: walk vs edge slabs, 5 polygons x 50k vertices x 1e6 points, plain and prepared', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {plain, prepared} = createLargeEdgeSlabRuns(device, 1_000_000, 1_500_000);
  const walkResult = await plain.walk.readResult();
  const slabResult = await plain.slabs.readResult();
  expect(slabResult.overflow).toBe(0);
  expect(slabResult).toEqual(walkResult);
  expect(await prepared.slabs.read()).toEqual(walkResult.featureRows);
  expect(await prepared.walk.read()).toEqual(walkResult.featureRows);
  const lines: string[] = [];
  const runs: Record<string, {encodeAndWait: () => Promise<void>}> = {
    'plain walk': plain.walk,
    'plain slabs': plain.slabs,
    'prepared walk': prepared.walk,
    'prepared slabs': prepared.slabs
  };
  const samples: Record<string, number[]> = Object.fromEntries(
    Object.keys(runs).map(name => [name, []])
  );
  for (const run of Object.values(runs)) {
    for (let index = 0; index < 2; index++) await run.encodeAndWait();
  }
  for (let repeat = 0; repeat < 5; repeat++) {
    for (const name of Object.keys(runs)) {
      const timings: number[] = [];
      for (let index = 0; index < 5; index++) {
        const start = performance.now();
        await runs[name].encodeAndWait();
        timings.push(performance.now() - start);
      }
      samples[name].push(median(timings));
    }
  }
  for (const name of Object.keys(runs)) {
    lines.push(`${name.padEnd(16)} ${median(samples[name]).toFixed(2)} ms`);
  }
  plain.walk.destroy();
  plain.slabs.destroy();
  prepared.walk.destroy();
  prepared.slabs.destroy();
  // eslint-disable-next-line no-console
  console.log(`EDGE-SLABS-AB\n${lines.join('\n')}`);
}, 900000);
