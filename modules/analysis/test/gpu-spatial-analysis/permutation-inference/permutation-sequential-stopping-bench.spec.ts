// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Opt-in timing comparison: yarn test-benchmarks. Exact stopping checks live in
// permutation-sequential-stopping.spec.ts.
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPU_GLOBAL_PERMUTATION_SUMMARY} from '../../../src/gpu-spatial-analysis/permutation-inference/index';
import {requireTestDevice} from '../../utils/require-test-device';
import {createGlobalPermutationHarness, createLocalPermutationHarness} from './permutation-harness';
import {createKnnWeights, createSeededRandom} from './permutation-oracle';

function createScene(count: number, seed: number) {
  const random = createSeededRandom(seed);
  const positions = Float64Array.from({length: count * 2}, () => random() * 100);
  const values = Float32Array.from(
    {length: count},
    (_, index) =>
      2 + Math.sin(positions[index * 2] / 15) + Math.cos(positions[index * 2 + 1] / 20) + random()
  );
  return {positions, values};
}

it('A/B: sequential stopping versus the full permutation run (10k rows, P = 999, h = 10)', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {positions, values} = createScene(10000, 21);
  const weights = createKnnWeights(positions, 6, true);
  const parameters = {seed: 1, permutationCount: 999, significanceLevel: 0.05};
  const time = async <Result>(run: () => Promise<Result>) => {
    await run();
    const start = performance.now();
    const result = await run();
    return {result, milliseconds: performance.now() - start};
  };
  const localOptions = {
    scene: {weights, values, rowStandardized: true},
    statistic: 'localMoran' as const,
    parameters,
    maximumPermutations: 999
  };
  const localOld = createLocalPermutationHarness(device, localOptions);
  const localNew = createLocalPermutationHarness(device, {
    ...localOptions,
    stopAfterExceedances: 10
  });
  const oldLocal = await time(() => localOld.run());
  const newLocal = await time(() => localNew.run());
  const savedLocal =
    newLocal.result.permutationCounts.reduce((total, used) => total + used, 0) / (10000 * 999);
  console.log(
    `A/B local LISA map: old ${oldLocal.milliseconds.toFixed(1)} ms, new ${newLocal.milliseconds.toFixed(1)} ms, ` +
      `mean fraction of permutations used ${savedLocal.toFixed(3)}`
  );
  const globalOptions = {
    scene: {weights, values, rowStandardized: true},
    statistic: 'moran' as const,
    parameters: {seed: 1, permutationCount: 999},
    maximumPermutations: 999
  };
  const globalOld = createGlobalPermutationHarness(device, globalOptions);
  const globalNew = createGlobalPermutationHarness(device, {
    ...globalOptions,
    stopAfterExceedances: 10
  });
  const oldGlobal = await time(() => globalOld.run());
  const newGlobal = await time(() => globalNew.run());
  console.log(
    `A/B global Moran: old ${oldGlobal.milliseconds.toFixed(1)} ms, new ${newGlobal.milliseconds.toFixed(1)} ms, ` +
      `L = ${newGlobal.result.results[GPU_GLOBAL_PERMUTATION_SUMMARY.permutationCount]}`
  );
  expect(
    newGlobal.result.results[GPU_GLOBAL_PERMUTATION_SUMMARY.permutationCount]
  ).toBeLessThanOrEqual(999);
  localOld.destroy();
  localNew.destroy();
  globalOld.destroy();
  globalNew.destroy();
});
