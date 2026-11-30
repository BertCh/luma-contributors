// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {BLOCK_ROWS} from '../../../src/gpu-spatial-analysis/permutation-inference/permutation-inference-kernels';
import {
  GPU_GLOBAL_PERMUTATION_SUMMARY,
  GPU_LOCAL_PERMUTATION_NOT_TESTED
} from '../../../src/gpu-spatial-analysis/permutation-inference/index';
import {
  createGlobalPermutationHarness,
  createLocalPermutationHarness,
  type GlobalPermutationReadback
} from './permutation-harness';
import {
  computeLocalPermutationOracle,
  createKnnWeights,
  createSeededRandom,
  createWeights
} from './permutation-oracle';
import {requireTestDevice} from '../../utils/require-test-device';

const R = GPU_GLOBAL_PERMUTATION_SUMMARY;
const f32 = Math.fround;

/** WGSL division permits 2.5 ULP error; the small integer operands here are exact f32 values.
 * Compare to the exact rational, using ULP = 2^(floor(log2(p)) - 23) for positive normal p.
 * https://www.w3.org/TR/WGSL/#floating-point-accuracy
 */
function expectProbability(actual: number, numerator: number, denominator: number): void {
  const expected = numerator / denominator;
  const tolerance = 2.5 * 2 ** (Math.floor(Math.log2(expected)) - 23);
  expect(Math.abs(actual - expected)).toBeLessThanOrEqual(tolerance);
}

function createScene(count: number, seed: number, clusters = false) {
  const random = createSeededRandom(seed);
  const positions = Float64Array.from({length: count * 2}, () => random() * 100);
  const values = Float32Array.from({length: count}, (_, index) =>
    clusters
      ? // Two far-apart spatial clusters: every interior row has an extreme local statistic.
        (positions[index * 2] < 50 ? 0 : 100) + random()
      : 2 + Math.sin(positions[index * 2] / 15) + Math.cos(positions[index * 2 + 1] / 20) + random()
  );
  return {positions, values};
}

/**
 * Local test, stopping on. The GPU equals the CPU oracle of the sequential rule exactly except for
 * rows where a simulated term lies within f32 rounding of the observed one (at most 0.5% of rows,
 * as in `gpu-local-permutation-test.spec.ts`), and every stopped row obeys the rule from its own
 * outputs: `exceedances == h`, `p == min(m h, L) / L` in f32, `h <= L <= P`.
 */
it('GPULocalPermutationTest with stopAfterExceedances equals the sequential oracle', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {positions, values} = createScene(700, 3);
  const weights = createKnnWeights(positions, 6, true);
  const permutations = 499;
  const target = 8;
  for (const alternative of ['two-sided', 'greater', 'lesser', 'directed'] as const) {
    const parameters = {seed: 17, permutationCount: permutations, significanceLevel: 0.05};
    const harness = createLocalPermutationHarness(device, {
      scene: {weights, values, rowStandardized: true},
      statistic: 'localMoran',
      parameters,
      maximumPermutations: 999,
      alternative,
      stopAfterExceedances: target
    });
    const result = await harness.run();
    const oracle = computeLocalPermutationOracle({
      weights,
      values,
      statistic: 'localMoran',
      ...parameters,
      maximumNeighbors: 32,
      alternative,
      rowStandardized: true,
      stopAfterExceedances: target
    });
    const multiplier = alternative === 'two-sided' ? 2 : 1;
    let mismatched = 0;
    let stopped = 0;
    for (let row = 0; row < values.length; row++) {
      const used = result.permutationCounts[row];
      if (oracle.exceedances[row] === GPU_LOCAL_PERMUTATION_NOT_TESTED) {
        expect(used).toBe(GPU_LOCAL_PERMUTATION_NOT_TESTED);
        expect(result.exceedances[row]).toBe(GPU_LOCAL_PERMUTATION_NOT_TESTED);
        continue;
      }
      expect(used).toBeGreaterThanOrEqual(1);
      expect(used).toBeLessThanOrEqual(permutations);
      if (result.exceedances[row] === target) {
        stopped++;
        expect(used).toBeGreaterThanOrEqual(target);
        expectProbability(result.pseudoPValues[row], Math.min(multiplier * target, used), used);
      } else {
        expect(used).toBe(permutations);
        expectProbability(
          result.pseudoPValues[row],
          Math.min(multiplier * (result.exceedances[row] + 1), permutations + 1),
          permutations + 1
        );
      }
      if (
        used !== oracle.permutationCounts[row] ||
        result.exceedances[row] !== oracle.exceedances[row]
      ) {
        mismatched++;
      }
    }
    expect(stopped, `${alternative} stopped rows`).toBeGreaterThan(0);
    expect(mismatched, `${alternative} rows that differ from the oracle`).toBeLessThanOrEqual(
      Math.max(1, values.length * 0.005)
    );
    harness.destroy();
  }
});

it('GPULocalPermutationTest with h > P equals the unstopped run bit for bit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {positions, values} = createScene(500, 4);
  const weights = createKnnWeights(positions, 6, true);
  const parameters = {seed: 5, permutationCount: 199, significanceLevel: 0.05};
  const scene = {weights, values, rowStandardized: true};
  const plain = createLocalPermutationHarness(device, {
    scene,
    statistic: 'localGeary',
    parameters,
    maximumPermutations: 255
  });
  // A target above the permutation count never stops (the maximum is 255, the count 199).
  const sequential = createLocalPermutationHarness(device, {
    scene,
    statistic: 'localGeary',
    parameters,
    maximumPermutations: 255,
    stopAfterExceedances: 255
  });
  const expected = await plain.run();
  const actual = await sequential.run();
  expect(actual.exceedances).toEqual(expected.exceedances);
  expect(actual.pseudoPValues.map(f32)).toEqual(expected.pseudoPValues.map(f32));
  expect(actual.significant).toEqual(expected.significant);
  expect(actual.classes).toEqual(expected.classes);
  expect(
    actual.permutationCounts.every(
      (used, row) =>
        used === (expected.exceedances[row] === GPU_LOCAL_PERMUTATION_NOT_TESTED ? used : 199)
    )
  ).toBe(true);
  plain.destroy();
  sequential.destroy();
});

it('GPULocalPermutationTest: ties stop every row at L = h, extreme rows never stop', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {positions, values: clustered} = createScene(600, 8, true);
  const weights = createKnnWeights(positions, 4, true);
  const permutations = 299;
  const parameters = {seed: 2, permutationCount: permutations, significanceLevel: 0.05};
  // Defined constant-rate local G: its positive denominator makes all raw lag ties valid,
  // so g = l = L after L permutations
  // and every tested row stops at exactly L = h with p = min(2 h, h) / h = 1.
  const ties = createLocalPermutationHarness(device, {
    scene: {weights, values: new Float32Array(600).fill(3), rowStandardized: true},
    statistic: 'localG',
    parameters,
    maximumPermutations: 999,
    stopAfterExceedances: 12
  });
  const tied = await ties.run();
  for (let row = 0; row < 600; row++) {
    expect(tied.permutationCounts[row], `row ${row}`).toBe(12);
    expect(tied.exceedances[row]).toBe(12);
    expect(tied.pseudoPValues[row]).toBe(1);
  }
  // 'greater' on two far-apart clusters: the interior rows have an observed local Moran that few
  // simulations reach, so most never get 40 exceedances, run all P and keep (M + 1) / (P + 1).
  const extreme = createLocalPermutationHarness(device, {
    scene: {weights, values: clustered, rowStandardized: true},
    statistic: 'localMoran',
    parameters,
    maximumPermutations: 999,
    alternative: 'greater',
    stopAfterExceedances: 40
  });
  const result = await extreme.run();
  let neverStopped = 0;
  for (let row = 0; row < 600; row++) {
    if (result.exceedances[row] < 40) {
      neverStopped++;
      expect(result.permutationCounts[row]).toBe(permutations);
      expectProbability(result.pseudoPValues[row], result.exceedances[row] + 1, permutations + 1);
    }
  }
  expect(neverStopped).toBeGreaterThan(300);
  ties.destroy();
  extreme.destroy();
});

/**
 * Index of the first permutation at which the exceedance count of `alternative` reaches `target`
 * in the unstopped run, from its reference distribution, or `permutations` when it never does.
 */
function findStoppingIndex(
  unstopped: GlobalPermutationReadback,
  permutations: number,
  target: number,
  alternative: 'two-sided' | 'greater' | 'lesser'
): {permutations: number; stopped: boolean} {
  let greater = 0;
  let lesser = 0;
  const observed = unstopped.results[R.observed];
  for (let index = 0; index < permutations; index++) {
    const simulated = unstopped.referenceDistribution[index];
    greater += simulated >= observed ? 1 : 0;
    lesser += simulated <= observed ? 1 : 0;
    const count =
      alternative === 'greater'
        ? greater
        : alternative === 'lesser'
          ? lesser
          : Math.min(greater, lesser);
    if (count >= target) {
      return {permutations: index + 1, stopped: true};
    }
  }
  return {permutations, stopped: false};
}

it('GPUGlobalPermutationTest with stopAfterExceedances equals the unstopped run and its in-order scan', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {positions, values} = createScene(900, 6);
  const secondValues = Float32Array.from(
    values,
    (value, index) => value + positions[index * 2] / 50
  );
  const weights = createKnnWeights(positions, 6, true);
  const permutations = 399;
  const target = 6;
  for (const statistic of ['moran', 'geary', 'getisOrdG', 'bivariateMoran', 'leesL'] as const) {
    for (const alternative of ['two-sided', 'greater', 'lesser'] as const) {
      const parameters = {seed: 31, permutationCount: permutations};
      const options = {
        scene: {weights, values, secondValues, rowStandardized: true},
        statistic,
        parameters,
        maximumPermutations: 511,
        alternative
      };
      const plain = createGlobalPermutationHarness(device, options);
      const sequential = createGlobalPermutationHarness(device, {
        ...options,
        stopAfterExceedances: target
      });
      const expected = await plain.run();
      const actual = await sequential.run();
      const label = `${statistic} ${alternative}`;
      const {permutations: used, stopped} = findStoppingIndex(
        expected,
        permutations,
        target,
        alternative
      );
      expect(actual.results[R.permutationCount], `${label} L`).toBe(used);
      expect(actual.results[R.observed]).toBe(expected.results[R.observed]);
      // The first L permutations are the unstopped run's, bit for bit; the rest are NaN.
      for (let index = 0; index < 511; index++) {
        if (index < used) {
          expect(actual.referenceDistribution[index], `${label} ref ${index}`).toBe(
            expected.referenceDistribution[index]
          );
        } else {
          expect(actual.referenceDistribution[index]).toBeNaN();
        }
      }
      const multiplier = alternative === 'two-sided' ? 2 : 1;
      if (stopped) {
        expect(actual.results[R.exceedances]).toBe(target);
        expect(actual.results[R.pseudoPValue]).toBe(
          f32(Math.min(multiplier * target, used)) / f32(used)
        );
      } else {
        expect(actual.results[R.exceedances]).toBe(expected.results[R.exceedances]);
        expect(actual.resultBits[R.pseudoPValue]).toBe(expected.resultBits[R.pseudoPValue]);
      }
      expect(actual.histogram.reduce((a, b) => a + b, 0)).toBe(used);
      plain.destroy();
      sequential.destroy();
    }
  }
});

it('GPUGlobalPermutationTest with h > P equals the unstopped run bit for bit', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {positions, values} = createScene(600, 12);
  const weights = createKnnWeights(positions, 5, true);
  const options = {
    scene: {weights, values, rowStandardized: true},
    statistic: 'moran' as const,
    parameters: {seed: 4, permutationCount: 255},
    maximumPermutations: 255
  };
  const plain = createGlobalPermutationHarness(device, options);
  const sequential = createGlobalPermutationHarness(device, {
    ...options,
    stopAfterExceedances: 255
  });
  const expected = await plain.run();
  const actual = await sequential.run();
  // Summary rows can differ only in fields that are NaN in both: compare bits.
  expect(actual.resultBits).toEqual(expected.resultBits);
  expect(actual.referenceDistribution.map(f32)).toEqual(expected.referenceDistribution.map(f32));
  expect(actual.histogram).toEqual(expected.histogram);
  plain.destroy();
  sequential.destroy();
});

it('GPUGlobalPermutationTest: a clustered scene never stops under greater and stops at L = h under lesser', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {positions, values} = createScene(800, 9, true);
  const weights = createKnnWeights(positions, 5, true);
  const permutations = 299;
  const target = 10;
  const run = async (alternative: 'greater' | 'lesser') => {
    const harness = createGlobalPermutationHarness(device, {
      scene: {weights, values, rowStandardized: true},
      statistic: 'moran',
      parameters: {seed: 8, permutationCount: permutations},
      maximumPermutations: 511,
      alternative,
      stopAfterExceedances: target
    });
    const result = await harness.run();
    harness.destroy();
    return result;
  };
  const greater = await run('greater');
  expect(greater.results[R.permutationCount]).toBe(permutations);
  expect(greater.results[R.exceedances]).toBe(0);
  expect(greater.results[R.pseudoPValue]).toBe(f32(1 / (permutations + 1)));
  const lesser = await run('lesser');
  expect(lesser.results[R.permutationCount]).toBe(target);
  expect(lesser.results[R.exceedances]).toBe(target);
  expect(lesser.results[R.pseudoPValue]).toBe(1);
});

it('sequential stopping preserves exact counts across permutation row blocks', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // One row past the shared 4096-row input reduction block also uses multiple 2048-row global pair blocks.
  const rows = BLOCK_ROWS + 1;
  const lastRow = rows - 1;
  const values = Float32Array.from({length: rows}, (_, row) => {
    if (row === 0) return 0;
    return row % 2 === 0 ? 1 : -1;
  });
  const weights = createWeights(
    Array.from({length: rows}, (_, row) => [[(row + 2) % lastRow, 1]] as const)
  );
  const scene = {weights, values, rowStandardized: true};
  const target = 10;
  const local = createLocalPermutationHarness(device, {
    scene,
    statistic: 'localMoran',
    parameters: {seed: 1, permutationCount: 23, significanceLevel: 0.05},
    maximumPermutations: 23,
    alternative: 'lesser',
    stopAfterExceedances: target
  });
  try {
    const result = await local.run();
    // The last row and its one neighbor are both +1 around a zero mean. Every simulated lag
    // is at most its observed lag, so the lesser tail reaches the target at permutation h.
    expect(result.overflow).toBe(0);
    expect(result.permutationCounts[lastRow]).toBe(target);
    expect(result.exceedances[lastRow]).toBe(target);
    expect(result.pseudoPValues[lastRow]).toBe(1);
  } finally {
    local.destroy();
  }

  const permutations = 79;
  const globalOptions = {
    scene,
    statistic: 'moran' as const,
    parameters: {seed: 1, permutationCount: permutations},
    maximumPermutations: permutations,
    alternative: 'lesser' as const
  };
  const plain = createGlobalPermutationHarness(device, globalOptions);
  const sequential = createGlobalPermutationHarness(device, {
    ...globalOptions,
    stopAfterExceedances: target
  });
  try {
    const expected = await plain.run();
    const actual = await sequential.run();
    const {permutations: used} = findStoppingIndex(expected, permutations, target, 'lesser');
    expect(actual.analysisCount).toBe(rows);
    expect(used).toBe(target);
    expect(actual.results[R.permutationCount]).toBe(target);
    // Two observed products are zero and all others are one. The sum of squares is the
    // number of nonzero rows.
    expect(actual.results[R.observed]).toBeCloseTo((rows - 2) / (rows - 1), 6);
    expect(actual.results[R.observed]).toBe(expected.results[R.observed]);
    expect(actual.referenceDistribution.slice(0, used)).toEqual(
      expected.referenceDistribution.slice(0, used)
    );
  } finally {
    plain.destroy();
    sequential.destroy();
  }

  const fullPermutations = 257;
  const twoSided = createGlobalPermutationHarness(device, {
    scene,
    statistic: 'moran',
    parameters: {seed: 1, permutationCount: fullPermutations},
    maximumPermutations: fullPermutations,
    stopAfterExceedances: target
  });
  try {
    // Finish a short submission first so the second must reset the stop state and fill the tail.
    const first = await twoSided.run({seed: 1, permutationCount: 1});
    expect(first.results[R.permutationCount]).toBe(1);
    expect(first.referenceDistribution[fullPermutations - 1]).toBeNaN();

    // All simulated values are below observed. The default two-sided test exhausts all batches
    // and the last value falls in the finalizer's second 256-lane stride.
    const second = await twoSided.run({seed: 1, permutationCount: fullPermutations});
    expect(second.results[R.permutationCount]).toBe(fullPermutations);
    expect(second.results[R.exceedances]).toBe(0);
    // The CPU oracle gives a final pair sum of -79 and scale 2^-12. Four f32 ULPs here
    // cover WGSL's 2.5-ULP division allowance propagated through the rounded multiply.
    const finalMoran = Math.fround(-79 / 4096);
    const finalMoranTolerance = 4 * 2 ** -29;
    expect(
      Math.abs(second.referenceDistribution[fullPermutations - 1] - finalMoran)
    ).toBeLessThanOrEqual(finalMoranTolerance);
  } finally {
    twoSided.destroy();
  }
});
