// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUProgressiveAggregationBatchParameterValues,
  getGPUProgressiveAggregationParameterValues,
  GPUProgressiveAggregation,
  type GPUProgressiveAggregationSettings
} from '../../../src/dataframe-analysis/progressive-aggregation/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  computePrefixReference,
  POPULATION,
  shuffledRows,
  type PopulationRow
} from './progressive-aggregation-oracle';

const SETTINGS: GPUProgressiveAggregationSettings = {
  valueRange: [-4, 4],
  confidence: 0.95,
  binCount: 2
};

function createStream(
  device: Device,
  populationRowCount: number,
  settings = SETTINGS,
  groupCount = 4
) {
  const {binCount} = settings;
  const histogramCount = groupCount * binCount;
  const parameterValues = getGPUProgressiveAggregationParameterValues(settings);
  const parameters = createInputBuffer(device, parameterValues);
  const buffers: Buffer[] = [parameters];
  const allocate = (length: number): Buffer => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    return buffer;
  };
  const state = {
    progress: allocate(2),
    count: allocate(groupCount),
    fixedPointSum: allocate(groupCount * 8),
    histogram: allocate(histogramCount)
  };
  const status = {complete: allocate(1), approximation: allocate(1), invalidCount: allocate(1)};
  const output = {
    rowCount: allocate(1),
    coverage: allocate(1),
    count: allocate(groupCount),
    sum: allocate(groupCount),
    mean: allocate(groupCount),
    validity: allocate(groupCount),
    countErrorBound: allocate(groupCount),
    sumErrorBound: allocate(groupCount),
    meanErrorBound: allocate(groupCount),
    histogram: allocate(histogramCount),
    histogramErrorBound: allocate(histogramCount)
  };
  function prepareBatch(batchSize: number) {
    const graph = new GPUCommandGraph(device);
    const keys = createInputBuffer(device, new Uint32Array(Math.max(batchSize, 1)));
    const values = createInputBuffer(device, new Float32Array(Math.max(batchSize, 1)));
    const offset = createInputBuffer(device, new Uint32Array(1));
    const integers = (name: string, buffer: Buffer) =>
      importGraphBuffer(graph, name, buffer, 'uint32');
    const floats = (name: string, buffer: Buffer) =>
      importGraphBuffer(graph, name, buffer, 'float32');
    const keyRows = integers('keys', keys);
    const valueRows = floats('values', values);
    try {
      graph.add(
        new GPUProgressiveAggregation({
          populationRowCount,
          rowOrder: 'uniform-random',
          rowOffset: integers('batch-offset', offset),
          groupCount,
          binCount,
          keys:
            batchSize > 0
              ? keyRows
              : graph.createDataView(keyRows.buffer, {
                  format: 'uint32',
                  length: 0,
                  byteOffset: keys.byteLength
                }),
          values:
            batchSize > 0
              ? valueRows
              : graph.createDataView(valueRows.buffer, {
                  format: 'float32',
                  length: 0,
                  byteOffset: values.byteLength
                }),
          parameters: integers('parameters', parameters),
          state: {
            progress: integers('progress', state.progress),
            count: integers('running-count', state.count),
            fixedPointSum: integers('running-sum', state.fixedPointSum),
            histogram: integers('running-histogram', state.histogram)
          },
          output: {
            rowCount: integers('rowCount', output.rowCount),
            coverage: floats('coverage', output.coverage),
            count: floats('count', output.count),
            sum: floats('sum', output.sum),
            mean: floats('mean', output.mean),
            validity: integers('validity', output.validity),
            countErrorBound: floats('count-bound', output.countErrorBound),
            sumErrorBound: floats('sum-bound', output.sumErrorBound),
            meanErrorBound: floats('mean-bound', output.meanErrorBound),
            histogram: floats('histogram', output.histogram),
            histogramErrorBound: floats('histogram-bound', output.histogramErrorBound),
            status: {
              complete: integers('complete', status.complete),
              approximation: integers('approximation', status.approximation),
              invalidCount: integers('invalidCount', status.invalidCount)
            }
          }
        })
      );
      const compiled = graph.compile();
      return {
        async submit(rowOffset: number, rows: readonly PopulationRow[], uncheckedOffset = false) {
          expect(rows).toHaveLength(batchSize);
          if (batchSize > 0) {
            keys.write(Uint32Array.from(rows, row => row[0]));
            values.write(Float32Array.from(rows, row => row[1]));
            offset.write(
              uncheckedOffset
                ? Uint32Array.of(rowOffset)
                : getGPUProgressiveAggregationBatchParameterValues(
                    rowOffset,
                    batchSize,
                    populationRowCount
                  )
            );
          }
          submitGraph(device, compiled);
          return Object.fromEntries(
            await Promise.all([
              ...Object.entries({
                ...status,
                rowCount: output.rowCount,
                validity: output.validity
              }).map(async ([name, buffer]) => [name, await readUint32(buffer)] as const),
              ...Object.entries(output)
                .filter(([name]) => name !== 'rowCount' && name !== 'validity')
                .map(async ([name, buffer]) => [name, await readFloat32(buffer)] as const)
            ])
          );
        },
        destroy() {
          compiled.destroy();
          keys.destroy();
          values.destroy();
          offset.destroy();
        }
      };
    } catch (error) {
      keys.destroy();
      values.destroy();
      offset.destroy();
      throw error;
    }
  }
  return {
    prepareBatch,
    reset() {
      for (const buffer of Object.values(state)) {
        buffer.write(new Uint32Array(buffer.byteLength / Uint32Array.BYTES_PER_ELEMENT));
      }
    },
    async submit(rowOffset: number, rows: readonly PopulationRow[]) {
      const batch = prepareBatch(rows.length);
      try {
        return await batch.submit(rowOffset, rows);
      } finally {
        batch.destroy();
      }
    },
    destroy() {
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

function expectReference(
  actual: Record<string, number[]>,
  expected: ReturnType<typeof computePrefixReference>
): void {
  const exactFields = new Set([
    'rowCount',
    'complete',
    'approximation',
    'invalidCount',
    'validity'
  ]);
  for (const [name, values] of Object.entries(expected)) {
    expect(actual[name]).toHaveLength(values.length);
    for (let index = 0; index < values.length; index++) {
      const actualValue = actual[name][index];
      const expectedValue = values[index];
      if (Number.isNaN(expectedValue)) {
        expect(Number.isNaN(actualValue), `${name}[${index}]`).toBe(true);
      } else if (exactFields.has(name) || expected.complete[0] === 1 || expectedValue === 0) {
        expect(actualValue, `${name}[${index}]`).toBe(Math.fround(expectedValue));
      } else {
        expect(Number.isFinite(actualValue), `${name}[${index}]`).toBe(true);
        expect(Math.abs(actualValue - expectedValue), `${name}[${index}]`).toBeLessThanOrEqual(
          2e-6 * Math.max(1, Math.abs(expectedValue))
        );
      }
    }
  }
}

it('refines all four estimates across independent graph submissions with zero, duplicate and out-of-order batches', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const stream = createStream(device, POPULATION.length);
  try {
    let previous: Record<string, number[]> | undefined;
    for (const [rowOffset, batchSize, prefixCount] of [
      [0, 0, 0],
      [4, 2, 0],
      [0, 4, 4],
      [0, 4, 4],
      [4, 0, 4],
      [4, 2, 6],
      [6, 1, 7],
      [7, 1, 8],
      [8, 0, 8]
    ]) {
      const result = await stream.submit(
        rowOffset,
        POPULATION.slice(rowOffset, rowOffset + batchSize)
      );
      expectReference(
        result,
        computePrefixReference(POPULATION, prefixCount, 4, [-4, 0, 4], SETTINGS.confidence)
      );
      for (const name of [
        'countErrorBound',
        'sumErrorBound',
        'meanErrorBound',
        'histogramErrorBound'
      ]) {
        for (const [index, radius] of result[name].entries()) {
          if (previous) expect(radius).toBeLessThanOrEqual(previous[name][index]);
        }
      }
      previous = result;
    }
  } finally {
    stream.destroy();
  }
});

it('retains small terms across cancellation, rounds the mean once and handles a positive-only range', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const magnitude = 2 ** 50;
  const settings = {...SETTINGS, valueRange: [-magnitude, magnitude] as const};
  const rows: PopulationRow[] = [
    [0, magnitude],
    [0, 0.0625],
    [0, -magnitude],
    [0, 1],
    [1, 1],
    [1, 1],
    [1, 9 * 2 ** -24]
  ];
  const stream = createStream(device, rows.length, settings, 2);
  const positive = createStream(device, 2, {...SETTINGS, valueRange: [2, 6]}, 2);
  try {
    expectReference(
      await stream.submit(0, rows.slice(0, 2)),
      computePrefixReference(rows, 2, 2, [-magnitude, 0, magnitude], SETTINGS.confidence)
    );
    const final = await stream.submit(2, rows.slice(2));
    expectReference(
      final,
      computePrefixReference(rows, rows.length, 2, [-magnitude, 0, magnitude], SETTINGS.confidence)
    );
    expect(final['sum'][0]).toBe(1.0625);
    expect(final['mean'][0]).toBe(0.265625);
    const exactSum = 2 + 9 * 2 ** -24;
    expect(final['mean'][1]).toBe(Math.fround(exactSum / 3));
    expect(final['mean'][1]).not.toBe(Math.fround(Math.fround(exactSum) / 3));
    const positiveRows: PopulationRow[] = [
      [0, 6],
      [1, 2]
    ];
    const partial = await positive.submit(0, positiveRows.slice(0, 1));
    expectReference(
      partial,
      computePrefixReference(positiveRows, 1, 2, [2, 4, 6], SETTINGS.confidence)
    );
    // The unseen group's census mean is at the lower endpoint of the declared fallback range.
    expect(partial['validity']).toEqual([1, 0]);
    expect(partial['mean']).toEqual([6, NaN]);
    const census = await positive.submit(1, positiveRows.slice(1));
    expect(census['validity']).toEqual([1, 1]);
    expect(census['mean']).toEqual([6, 2]);
  } finally {
    positive.destroy();
    stream.destroy();
  }
});

it('scales the exact partial sum before rounding through a float32 midpoint', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rows: PopulationRow[] = [
    [0, 1],
    [0, 1 + 2 ** -23],
    [0, -1]
  ];
  const stream = createStream(device, rows.length, SETTINGS, 1);
  try {
    const partial = await stream.submit(0, rows.slice(0, 2));
    expect(partial['complete']).toEqual([0]);
    expect(partial['sum']).toEqual([3 + 2 ** -22]);
    const census = await stream.submit(2, rows.slice(2));
    expect(census['complete']).toEqual([1]);
    expect(census['sum']).toEqual([1 + 2 ** -23]);
  } finally {
    stream.destroy();
  }
});

it('withholds invalid stream estimates, counts only usable rows and completes an empty population', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const stream = createStream(device, 6);
  const empty = createStream(device, 0);
  try {
    const first = await stream.submit(0, [
      [0, -1],
      [0, NaN],
      [0xffffffff, 2],
      [1, 5],
      [1, Infinity]
    ]);
    for (const result of [first, await stream.submit(5, [[0, 4]])]) {
      expect(result['complete']).toEqual([0]);
      expect(result['approximation']).toEqual([0]);
      expect(result['invalidCount']).toEqual([4]);
      expect(result['validity']).toEqual([0, 0, 0, 0]);
      for (const name of [
        'count',
        'sum',
        'mean',
        'histogram',
        'countErrorBound',
        'sumErrorBound',
        'meanErrorBound',
        'histogramErrorBound'
      ]) {
        expect(result[name].every(Number.isNaN), name).toBe(true);
      }
    }
    expect(first['rowCount']).toEqual([1]);
    const finished = await stream.submit(6, []);
    expect(finished['rowCount']).toEqual([2]);
    expect(finished['coverage'][0]).toBeCloseTo(1 / 3, 6);
    expectReference(
      await empty.submit(0, []),
      computePrefixReference([], 0, 4, [-4, 0, 4], SETTINGS.confidence)
    );
  } finally {
    empty.destroy();
    stream.destroy();
  }
});

it('uses the independently calculated Serfling radius at two confidence levels', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const population: PopulationRow[] = Array.from({length: 512}, (_, index) => [
    index % 3,
    ((index * 11) % 9) - 4
  ]);
  const order = shuffledRows(population, 348761);
  const lowerConfidence = 0.5;
  const higherConfidence = 0.99;
  const lower = createStream(device, order.length, {...SETTINGS, confidence: lowerConfidence});
  const higher = createStream(device, order.length, {...SETTINGS, confidence: higherConfidence});
  const edges = [-4, 0, 4];
  try {
    const first = await higher.submit(0, order.slice(0, 128));
    expectReference(first, computePrefixReference(order, 128, 4, edges, higherConfidence));
    const higherResult = await higher.submit(128, order.slice(128, 384));
    const lowerResult = await lower.submit(0, order.slice(0, 384));
    expectReference(higherResult, computePrefixReference(order, 384, 4, edges, higherConfidence));
    expectReference(lowerResult, computePrefixReference(order, 384, 4, edges, lowerConfidence));
    expect(higherResult['countErrorBound'][0]).toBeLessThan(64);
    for (const name of [
      'countErrorBound',
      'sumErrorBound',
      'meanErrorBound',
      'histogramErrorBound'
    ]) {
      expect(higherResult[name][0]).toBeGreaterThan(lowerResult[name][0]);
      for (const [index, radius] of higherResult[name].entries()) {
        expect(radius).toBeLessThanOrEqual(first[name][index]);
      }
    }
    expectReference(
      await higher.submit(384, order.slice(384)),
      computePrefixReference(order, 512, 4, edges, higherConfidence)
    );
  } finally {
    higher.destroy();
    lower.destroy();
  }
});

it('meets joint confidence on GPU readbacks across seeded orders on the global count route', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const groupCount = 257;
  const batchSize = 256;
  const trialCount = 128;
  const population: PopulationRow[] = Array.from({length: 3 * batchSize}, (_, index) => {
    if (index < 384) return [0, ((index * 11) % 9) - 4];
    if (index < 511) return [1, ((index * 13) % 9) - 4];
    if (index === 511) return [255, 4];
    return [256, index % 2 === 0 ? -2 : 2];
  });
  const truth = computePrefixReference(
    population,
    population.length,
    groupCount,
    [-4, 0, 4],
    SETTINGS.confidence
  );
  const stream = createStream(device, population.length, SETTINGS, groupCount);
  const batch = stream.prepareBatch(batchSize);
  const estimateNames = ['count', 'sum', 'mean', 'histogram'] as const;
  try {
    let coveredTrials = 0;
    for (let seed = 1; seed <= trialCount; seed++) {
      stream.reset();
      const order = shuffledRows(population, Math.imul(seed, 0x9e3779b9));
      const observedGroups = new Uint32Array(groupCount);
      let covered = true;
      for (let offset = 0; offset < population.length; offset += batchSize) {
        const prefixCount = offset + batchSize;
        const rows = order.slice(offset, prefixCount);
        for (const [group] of rows) observedGroups[group] = 1;
        const result = await batch.submit(offset, rows);
        expect(result['rowCount']).toEqual([prefixCount]);
        expect(result['validity']).toEqual(Array.from(observedGroups));
        expect(result['complete']).toEqual([Number(prefixCount === population.length)]);
        if (prefixCount === 2 * batchSize) {
          expect(result['countErrorBound'][256]).toBeLessThan(64);
        }
        for (const name of estimateNames) {
          const radii = result[`${name}ErrorBound`];
          for (let index = 0; index < radii.length; index++) {
            if (name === 'mean' && observedGroups[index] === 0) continue;
            if (!(Math.abs(result[name][index] - truth[name][index]) <= radii[index])) {
              covered = false;
            }
          }
        }
        if (prefixCount === population.length) {
          expect(result['count'][256]).toBe(256);
          expect(result['histogram'].slice(512)).toEqual([128, 128]);
          expect(result['count']).toEqual(truth.count);
          expect(result['histogram']).toEqual(truth.histogram);
        }
      }
      coveredTrials += Number(covered);
    }
    expect(coveredTrials / trialCount).toBeGreaterThanOrEqual(SETTINGS.confidence);
  } finally {
    batch.destroy();
    stream.destroy();
  }
});

it('places a value just below the exact zero edge in the first of 49 bins at completion', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const stream = createStream(device, 1, {...SETTINGS, valueRange: [-1, 48], binCount: 49}, 1);
  try {
    const rows: PopulationRow[] = [[0, -(2 ** -54)]];
    const expectedEdges = Array.from({length: 50}, (_, index) => index - 1);
    const result = await stream.submit(0, rows);
    expectReference(result, computePrefixReference(rows, 1, 1, expectedEdges, SETTINGS.confidence));
    expect(result['histogram']).toEqual([1, ...new Array<number>(48).fill(0)]);
    expect(result['complete']).toEqual([1]);
    expect(result['histogramErrorBound']).toEqual(new Array<number>(49).fill(0));
  } finally {
    stream.destroy();
  }
});

it('counts every finite in-range row and rounds exact census sums through a float32 midpoint', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const settings = {...SETTINGS, valueRange: [0, 1] as const, binCount: 1};
  const small = createStream(device, 2, settings, 1);
  const midpoint = createStream(device, 3, settings, 1);
  try {
    const smallRows: PopulationRow[] = [
      [0, 1],
      [0, 2 ** -100]
    ];
    const result = await small.submit(0, smallRows);
    expectReference(result, computePrefixReference(smallRows, 2, 1, [0, 1], SETTINGS.confidence));
    expect(result['rowCount']).toEqual([2]);
    expect(result['count']).toEqual([2]);
    expect(result['histogram']).toEqual([2]);
    expect(result['complete']).toEqual([1]);
    for (const name of [
      'countErrorBound',
      'sumErrorBound',
      'meanErrorBound',
      'histogramErrorBound'
    ]) {
      expect(result[name]).toEqual([0]);
    }
    const midpointRows: PopulationRow[] = [
      [0, 1],
      [0, 2 ** -24],
      [0, 2 ** -54]
    ];
    const rounded = await midpoint.submit(0, midpointRows);
    expectReference(
      rounded,
      computePrefixReference(midpointRows, 3, 1, [0, 1], SETTINGS.confidence)
    );
    expect(rounded['sum']).toEqual([1 + 2 ** -23]);
  } finally {
    midpoint.destroy();
    small.destroy();
  }
});

it('preserves minimum subnormal terms through cancellation at both supported range endpoints', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const maximum = 2 ** 64;
  const smallest = 2 ** -149;
  const edges = [-maximum, 0, maximum] as const;
  const rows: PopulationRow[] = [
    [0, maximum],
    [0, smallest],
    [0, -maximum],
    [1, -smallest],
    [1, -2 * smallest]
  ];
  const stream = createStream(
    device,
    rows.length,
    {...SETTINGS, valueRange: [-maximum, maximum]},
    2
  );
  try {
    const first = await stream.submit(0, rows.slice(0, 2));
    expect(first['invalidCount']).toEqual([0]);
    const result = await stream.submit(2, rows.slice(2));
    expectReference(
      result,
      computePrefixReference(rows, rows.length, 2, edges, SETTINGS.confidence)
    );
    expect(result['sum']).toEqual([smallest, -3 * smallest]);
    expect(result['mean']).toEqual([0, -2 * smallest]);
    expect(result['histogram']).toEqual([1, 2, 2, 0]);
  } finally {
    stream.destroy();
  }
});

it('reuses a compiled batch graph for new offsets and republishes from empty tail slices', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const stream = createStream(device, POPULATION.length);
  const batch = stream.prepareBatch(4);
  try {
    const edges = [-4, 0, 4];
    const firstRows = POPULATION.slice(0, 4);
    const secondRows = POPULATION.slice(4);
    const firstReference = computePrefixReference(POPULATION, 4, 4, edges, SETTINGS.confidence);
    expectReference(await batch.submit(0, firstRows), firstReference);
    expectReference(await stream.submit(4, []), firstReference);
    // Bypass the host packer to exercise the GPU's population-extent and replay guards.
    expectReference(await batch.submit(0xffffffff, secondRows, true), firstReference);
    expectReference(await batch.submit(0, secondRows), firstReference);
    expectReference(
      await batch.submit(4, secondRows),
      computePrefixReference(POPULATION, 8, 4, edges, SETTINGS.confidence)
    );
  } finally {
    batch.destroy();
    stream.destroy();
  }
});
