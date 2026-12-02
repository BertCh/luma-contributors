// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  computeNeighborhoodSummaryOnCPU,
  type CPUNeighborhoodSummaryOptions
} from '../../../src/gpu-spatial-analysis/neighborhood-summary/cpu-neighborhood-summary-operation';
import {
  GPUNeighborhoodSummary,
  type GPUNeighborhoodSummaryStatistic
} from '../../../src/gpu-spatial-analysis/neighborhood-summary/gpu-neighborhood-summary';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';
import {useCPUExecutorTestHooks} from '../segment-intersection/cpu-executor-test-hooks';

useCPUExecutorTestHooks();

function executeNeighborhoodSummary(
  valueData: number[],
  weightData: number[],
  statistics: GPUNeighborhoodSummaryStatistic[],
  options: Pick<CPUNeighborhoodSummaryOptions, 'includeFocal' | 'focalWeight'> = {}
) {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const rows = valueData.length;
    const slots = weightData.length;
    const offsets = createTransientView(graph, 'offsets', 'uint32', rows + 1);
    const neighbors = createTransientView(graph, 'neighbors', 'uint32', slots);
    const weights = createTransientView(graph, 'weights', 'float32', slots);
    const values = createTransientView(graph, 'values', 'float32', rows);
    const table = createTransientView(graph, 'table', 'float32', rows * statistics.length);
    const nodes = new GPUNeighborhoodSummary({
      weights: {offsets, neighbors, weights},
      values,
      statistics,
      ...options,
      output: {table}
    }).getCommandNodes(graph);
    const memory = createCPUGraphMemory();
    // Row zero has all the neighbors. The other rows are empty.
    const input = {
      offsets: Uint32Array.from({length: rows + 1}, (_, row) => (row ? slots : 0)),
      neighbors: Uint32Array.from({length: slots}, (_, slot) => slot + 1),
      weights: Float32Array.from(weightData),
      values: Float32Array.from(valueData)
    };
    memory.write(offsets, input.offsets);
    memory.write(neighbors, input.neighbors);
    memory.write(weights, input.weights);
    memory.write(values, input.values);
    executeCommandNodesOnCPU(nodes, memory);
    return {
      values: Array.from(memory.readFloat32(table)),
      words: Array.from(memory.readUint32(table, statistics.length)),
      input
    };
  } finally {
    device.destroy();
  }
}

it('F7 computes a one-member mean when the weighted product overflows', () => {
  const magnitude = 2 ** 80;
  expect(executeNeighborhoodSummary([0, magnitude], [magnitude], ['mean']).values).toEqual([
    magnitude,
    NaN
  ]);
  expect(executeNeighborhoodSummary([0, magnitude], [magnitude], ['sum', 'mean']).values).toEqual([
    Infinity,
    magnitude,
    0,
    NaN
  ]);
});

it('recovers a one-member mean from an underflowing product', () => {
  const magnitude = 2 ** -80;
  expect(executeNeighborhoodSummary([0, magnitude], [magnitude], ['sum']).values).toEqual([0, 0]);
  expect(executeNeighborhoodSummary([0, magnitude], [magnitude], ['sum', 'mean']).values).toEqual([
    0,
    magnitude,
    0,
    NaN
  ]);
});

it('keeps a finite deviation when the smallest relative weight underflows', () => {
  const magnitude = 2 ** 120;
  expect(
    executeNeighborhoodSummary(
      [0, 1 / magnitude, magnitude],
      [magnitude, 1 / magnitude],
      ['mean', 'standardDeviation']
    ).values
  ).toEqual([2 ** -119, 1, NaN, NaN, NaN, NaN]);
});

it('keeps a finite deviation between large values even when their relative weights underflow', () => {
  const magnitude = 2 ** 100;
  const weight = 2 ** 85;
  expect(
    executeNeighborhoodSummary(
      [0, magnitude, -magnitude],
      [weight, 1 / weight],
      ['standardDeviation']
    ).values
  ).toEqual([2 ** 16, NaN, NaN]);
});

it('keeps a tiny deviation when its square underflows', () => {
  const magnitude = 2 ** -90;
  const weight = 2 ** -80;
  expect(
    executeNeighborhoodSummary([0, -magnitude, magnitude], [weight, weight], ['standardDeviation'])
      .values
  ).toEqual([magnitude, NaN, NaN]);
});

it('keeps a finite mean when total weight overflows', () => {
  const weight = 2 ** 127;
  expect(
    executeNeighborhoodSummary([0, 1, 3], [weight, weight], ['weightSum', 'mean']).values
  ).toEqual([Infinity, 2, 0, NaN, 0, NaN]);
});

it('retains small weights on large values in the scaled mean', () => {
  const magnitude = 2 ** 120;
  expect(
    executeNeighborhoodSummary([0, 1 / magnitude, magnitude], [magnitude, 1 / magnitude], ['mean'])
      .values
  ).toEqual([2 ** -119, NaN, NaN]);
});

const MAXIMUM_FLOAT32 = Math.fround(3.4028234663852886e38);

it.each([
  {constant: MAXIMUM_FLOAT32, focal: 0},
  {constant: MAXIMUM_FLOAT32 - 2 ** 105, focal: MAXIMUM_FLOAT32}
])('F2 keeps the scaled mean of an unequal-weight constant row at $constant', ({
  constant,
  focal
}) => {
  const statistics = ['mean', 'standardDeviation'] as const;
  const options = {includeFocal: true, focalWeight: 0};
  const result = executeNeighborhoodSummary(
    [focal, constant, constant],
    [1, 1.1],
    [...statistics],
    options
  );
  const cpu = computeNeighborhoodSummaryOnCPU(result.input, {...options, statistics});
  expect(Array.from(cpu.table.slice(0, 2))).toEqual([constant, 0]);
  expect(result.values).toEqual(Array.from(cpu.table));
});

it.each([
  2 ** 80,
  2 ** 127
])('M5 keeps the population deviation of ±%s in value units', magnitude => {
  expect(
    executeNeighborhoodSummary([0, -magnitude, magnitude], [1, 1], ['standardDeviation']).values
  ).toEqual([magnitude, NaN, NaN]);
});

it.each([
  {
    values: [0, 1.25, -3.7, 12.05],
    weights: [0.25, 1.3, 0.4],
    words: [0x3ff99999, 0x3ea51ec0, 0x3e295a9e, 0x40c80e97]
  },
  {values: [0, 1, 1], weights: [1, 1.1], words: [0x40066666, 0x40066666, 0x3f800000, 0]}
])('preserves ordinary float32 words for $values', ({values, weights, words}) => {
  const result = executeNeighborhoodSummary(values, weights, [
    'weightSum',
    'sum',
    'mean',
    'standardDeviation'
  ]);
  // Captured from bed78b077's numeric WGSL using the same inputs.
  expect(result.words).toEqual(words);
});

for (const maximumNeighbors of [1, 8]) {
  it(`B6 scales both central squares and their denominator at capacity ${maximumNeighbors}`, () => {
    const device = createNullWebGPUDevice();
    try {
      const graph = new GPUCommandGraph(device);
      const offsets = createTransientView(graph, 'offsets', 'uint32', 4);
      const neighbors = createTransientView(graph, 'neighbors', 'uint32', 2);
      const weights = createTransientView(graph, 'weights', 'float32', 2);
      const values = createTransientView(graph, 'values', 'float32', 3);
      const table = createTransientView(graph, 'table', 'float32', 9);
      const nodes = new GPUNeighborhoodSummary({
        weights: {offsets, neighbors, weights},
        values,
        maximumNeighbors,
        statistics: ['sum', 'mean', 'standardDeviation'],
        output: {table}
      }).getCommandNodes(graph);
      const memory = createCPUGraphMemory();
      memory.write(offsets, Uint32Array.of(0, 2, 2, 2));
      memory.write(neighbors, Uint32Array.of(1, 2));
      memory.write(weights, Float32Array.of(2 ** 125, 2 ** 126));
      memory.write(values, Float32Array.of(0, -4, 2));
      executeCommandNodesOnCPU(nodes, memory);
      const actual = memory.readFloat32(table);
      // Exact ratio 1:2: weighted sum=0, mean=0, variance=(16+2*4)/3=8.
      expect(actual[0]).toBe(0);
      expect(actual[1]).toBe(0);
      expect(Number.isFinite(actual[2])).toBe(true);
      expect(Math.abs(actual[2] - Math.sqrt(8))).toBeLessThan(2e-7);
      for (const row of [1, 2]) {
        expect(actual[3 * row]).toBe(0); // Empty weighted sum is zero.
        expect(Number.isNaN(actual[3 * row + 1])).toBe(true);
        expect(Number.isNaN(actual[3 * row + 2])).toBe(true);
      }
    } finally {
      device.destroy();
    }
  });
}
