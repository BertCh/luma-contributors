// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {CPURankMarkovOperation} from '../../../src/gpu-spatial-analysis/distribution-dynamics/cpu-rank-markov-operation';
import {
  GPURankMarkovOperation,
  type RankMarkovOperationProps
} from '../../../src/gpu-spatial-analysis/distribution-dynamics/gpu-rank-markov-operation';
import {runOperationGraph, type OperationGraphRows} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  GEOGRAPHIC_INTERPOLATION,
  INTERPOLATED_TIES,
  RANK_MARKOV_OPTION_FIXTURES
} from './rank-markov-options-oracle';

const OUTPUT = {
  ranks: 'ranks',
  counts: 'counts',
  probabilities: 'probabilities',
  rowTotals: 'rowTotals',
  ignored: 'ignored',
  mobility: 'mobility',
  steadyStates: 'steadyStates',
  stateSparsity: 'stateSparsity',
  status: {converged: 'converged'}
};

const OUTPUT_NAMES = [
  'ranks',
  'counts',
  'probabilities',
  'rowTotals',
  'ignored',
  'mobility',
  'steadyStates',
  'stateSparsity',
  'converged'
];

function expectRows(actual: OperationGraphRows, expected: OperationGraphRows, name: string) {
  expect(actual.constructor, name).toBe(expected.constructor);
  expect(actual.length, name).toBe(expected.length);
  for (let index = 0; index < expected.length; index++) {
    const value = expected[index];
    const label = `${name}[${index}]`;
    if (Number.isNaN(value)) expect(Number.isNaN(actual[index]), label).toBe(true);
    else if (expected instanceof Uint32Array || value === 0)
      expect(actual[index], label).toBe(value);
    // Relative tolerance for float32 normalization and the existing stationary solver.
    else expect(Math.abs(actual[index] - value), label).toBeLessThanOrEqual(2e-6 * Math.abs(value));
  }
}

it.each(
  Object.entries(RANK_MARKOV_OPTION_FIXTURES)
)('matches both GPU rank routes to the CPU twin and the oracle for %s', async (_name, fixture) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const props: RankMarkovOperationProps = {
    rowCount: fixture.rowCount,
    periodCount: fixture.periodCount,
    values: 'values',
    mask: 'mask',
    tieOrder: 'average',
    missingPanel: 'interpolate',
    output: OUTPUT
  };
  const graphProps = {
    inputs: {
      values: {format: 'float32' as const, values: fixture.values},
      mask: {format: 'uint32' as const, values: fixture.mask}
    },
    outputs: OUTPUT_NAMES
  };
  const cpu = await runOperationGraph(device, {
    ...graphProps,
    operations: [new CPURankMarkovOperation(props)]
  });
  for (const rankingMethod of ['pairwise', 'sorted'] as const) {
    const gpu = await runOperationGraph(device, {
      ...graphProps,
      operations: [new GPURankMarkovOperation({...props, rankingMethod})]
    });
    for (const [name, expected] of Object.entries(fixture.expected)) {
      expectRows(gpu[name], expected, `${rankingMethod} ${name}`);
    }
    for (const name of OUTPUT_NAMES) expectRows(gpu[name], cpu[name], `${rankingMethod} ${name}`);
  }
});

it.each([
  'full-rank',
  'geographic-rank'
] as const)('matches the independent %s transition counts on GPU and CPU', async mode => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = GEOGRAPHIC_INTERPOLATION;
  const props: RankMarkovOperationProps = {
    rowCount: 3,
    periodCount: 3,
    values: 'values',
    mode,
    missingPanel: 'interpolate',
    output: {ranks: 'ranks', counts: 'counts', ignored: 'ignored'}
  };
  for (const operation of [new GPURankMarkovOperation(props), new CPURankMarkovOperation(props)]) {
    const result = await runOperationGraph(device, {
      inputs: {values: {format: 'float32', values: fixture.values}},
      outputs: ['ranks', 'counts', 'ignored'],
      operations: [operation]
    });
    expect(result['ranks']).toEqual(fixture.ranks);
    expect(result['counts']).toEqual(fixture.counts[mode]);
    expect(result['ignored']).toEqual(Uint32Array.of(0));
  }
});

it.each([
  'pairwise',
  'sorted'
] as const)('distinguishes the smallest normal float32 observation from zero on the GPU %s route', async rankingMethod => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const smallestNormal = 2 ** -126;
  const operation = new GPURankMarkovOperation({
    rowCount: 2,
    periodCount: 2,
    values: 'values',
    tieOrder: 'average',
    rankingMethod,
    output: {ranks: 'ranks', counts: 'counts'}
  });
  const result = await runOperationGraph(device, {
    inputs: {
      values: {format: 'float32', values: Float32Array.of(smallestNormal, 0, smallestNormal, 0)}
    },
    outputs: ['ranks', 'counts'],
    operations: [operation]
  });
  expect(result['ranks']).toEqual(Uint32Array.of(0, 2, 0, 2));
  expect(result['counts']).toEqual(Uint32Array.of(1, 0, 0, 0, 0, 0, 0, 0, 1));
});

it.each([
  'complete-case',
  'interpolate'
] as const)('uses the missing sentinel and publishes NaN mobility for a single included row with %s', async missingPanel => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = INTERPOLATED_TIES;
  const props: RankMarkovOperationProps = {
    rowCount: fixture.rowCount,
    periodCount: fixture.periodCount,
    values: 'values',
    mask: 'mask',
    tieOrder: 'average',
    missingPanel,
    rankingMethod: 'sorted',
    output: OUTPUT
  };
  const graphProps = {
    inputs: {
      values: {format: 'float32' as const, values: fixture.values},
      mask: {format: 'uint32' as const, values: Uint32Array.of(0, 1, 0, 0, 0, 0)}
    },
    outputs: OUTPUT_NAMES
  };
  const gpu = await runOperationGraph(device, {
    ...graphProps,
    operations: [new GPURankMarkovOperation(props)]
  });
  const cpu = await runOperationGraph(device, {
    ...graphProps,
    operations: [new CPURankMarkovOperation(props)]
  });
  expect(gpu['counts'][0]).toBe(4);
  expect(gpu['ignored']).toEqual(Uint32Array.of(20));
  expect(gpu['mobility'].every(Number.isNaN)).toBe(true);
  for (const name of OUTPUT_NAMES) expectRows(gpu[name], cpu[name], name);
});

it('sorts automatically above 64 rows and counts transitions to the highest half-rank state', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rowCount = 65;
  const stateCount = 129;
  const values = Float32Array.from({length: rowCount * 2}, (_, index) =>
    index < rowCount ? rowCount - index : index - rowCount + 1
  );
  const props: RankMarkovOperationProps = {
    values: 'values',
    rowCount,
    periodCount: 2,
    tieOrder: 'average',
    output: {ranks: 'ranks', counts: 'counts', mobility: 'mobility'}
  };
  const result = await runOperationGraph(device, {
    inputs: {values: {format: 'float32', values}},
    outputs: ['ranks', 'counts', 'mobility'],
    operations: [new GPURankMarkovOperation(props)]
  });
  const ranks = result['ranks'];
  const counts = result['counts'];
  const expectedCounts = new Uint32Array(stateCount ** 2);
  for (let row = 0; row < rowCount; row++) {
    const origin = 2 * row;
    const destination = 128 - origin;
    expect(ranks[row]).toBe(origin);
    expect(ranks[rowCount + row]).toBe(destination);
    expectedCounts[origin * stateCount + destination] = 1;
  }
  expect(counts).toEqual(expectedCounts);
  expect(result['mobility']).toEqual(Float32Array.of(2112 / 65));
});
