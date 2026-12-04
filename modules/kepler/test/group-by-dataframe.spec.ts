// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test, vi} from 'vitest';
import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  addKeplerGroupBy,
  compileKeplerGroupBy,
  type KeplerGroupByOperation,
  type KeplerGroupByProps
} from '../src/aggregation/kepler-group-by';
import {
  mergeKeplerGroupByPasses,
  planKeplerGroupByPasses
} from '../src/aggregation/kepler-group-by-passes';
import {importGraphBuffer} from '../../analysis/src/analysis-core/kernels/gpu-contributor-utils';
import {
  createInputBuffer,
  createOutputBuffer,
  createVectorView,
  readUint32,
  submitGraph
} from '../../analysis/test/utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../analysis/test/utils/require-test-device';
import {
  admittedNonfiniteGroup,
  floatWords,
  groupByFixtures,
  referenceGroupBy,
  type GroupByFixture
} from './group-by-dataframe-test-utils';

const DATAFRAME_ALLOWANCE = 1024 * 1024;
const operations = ['count', 'min', 'max', 'sum', 'mean'] as const;

async function executeGroupBy(
  device: Device,
  fixture: GroupByFixture,
  reducers: readonly KeplerGroupByOperation[],
  dataFrameAllowance?: number,
  measureColumns: readonly string[] = []
) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const dataFrameBuffers: Buffer[] = [];
  let peakDataFrameBytes = 0;
  const createDeviceBuffer = device.createBuffer.bind(device);
  const createBuffer = vi.spyOn(device, 'createBuffer').mockImplementation(props => {
    const buffer = createDeviceBuffer(props);
    if ('id' in props && /^(kepler-group-by-dataframe-|gpu-dataframe-)/.test(props.id ?? '')) {
      dataFrameBuffers.push(buffer);
      const liveBytes = dataFrameBuffers.reduce(
        (total, allocation) => total + (allocation.destroyed ? 0 : allocation.byteLength),
        0
      );
      peakDataFrameBytes = Math.max(peakDataFrameBytes, liveBytes);
    }
    return buffer;
  });
  let compiled: CompiledGPUCommandGraph | undefined;
  const capacity = fixture.keyWindow?.capacity ?? fixture.dictionaryCount + 1;
  const input = <Format extends 'uint32' | 'float32'>(
    name: string,
    format: Format,
    values: Uint32Array | Float32Array,
    chunkLengths = fixture.chunkLengths
  ) => {
    let offset = 0;
    const data = chunkLengths.map((length, chunkIndex) => {
      const buffer = createInputBuffer(device, values.slice(offset, offset + length));
      buffers.push(buffer);
      offset += length;
      return importGraphBuffer(graph, `${name}-${chunkIndex}`, buffer, format, length);
    });
    return createVectorView(name, format, data);
  };
  const output = <Format extends 'uint32' | 'float32'>(
    name: string,
    format: Format,
    length = capacity
  ) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    return {
      view: importGraphBuffer(graph, name, buffer, format, length),
      read: () => readUint32(buffer, length)
    };
  };

  try {
    const keys = output('keys', 'uint32');
    const keyValidity = output('key-validity', 'uint32');
    const firstRows = output('first-rows', 'uint32');
    const status = output('status', 'uint32', 4);
    const measures = reducers.map((operation, index) => ({
      name: `measure-${index}`,
      operation,
      values: output(`values-${index}`, operation === 'count' ? 'uint32' : 'float32'),
      validity: output(`validity-${index}`, 'uint32')
    }));
    const props: KeplerGroupByProps = {
      source: {datasetId: 'categories', revision: 1},
      settings: {
        keyColumn: 'category',
        population: 'all',
        numericalPolicy: 'float32',
        aggregations: measures.map(({name, operation}, index) => ({
          name,
          operation,
          column: measureColumns[index] ?? 'amount'
        }))
      },
      sourceFields: ['category', 'amount', 'secondary'],
      key: input('source-key', 'uint32', Uint32Array.from(fixture.key)),
      keyValidity: input('source-key-validity', 'uint32', Uint32Array.from(fixture.keyValidity)),
      dictionaryCount: fixture.dictionaryCount,
      keyWindow: fixture.keyWindow,
      columns: {
        amount: {
          values: input(
            'source-values',
            'float32',
            Float32Array.from(fixture.values),
            fixture.valueChunkLengths
          ),
          ...(fixture.validity && {
            validity: input(
              'source-validity',
              'uint32',
              Uint32Array.from(fixture.validity),
              fixture.valueChunkLengths
            )
          })
        },
        ...(fixture.secondaryMeasure && {
          secondary: {
            values: input(
              'secondary-values',
              'float32',
              Float32Array.from(fixture.secondaryMeasure.values)
            ),
            validity: input(
              'secondary-validity',
              'uint32',
              Uint32Array.from(fixture.secondaryMeasure.validity)
            )
          }
        })
      },
      outputs: {
        keys: keys.view,
        keyValidity: keyValidity.view,
        firstSourceRows: firstRows.view,
        status: status.view,
        measures: Object.fromEntries(
          measures.map(({name, values, validity}) => [
            name,
            {values: values.view, validity: validity.view}
          ])
        )
      }
    };
    let dataFrameByteLength = 0;
    if (dataFrameAllowance === undefined) {
      addKeplerGroupBy(graph, props);
      compiled = graph.compile();
    } else {
      const result = compileKeplerGroupBy(graph, props, dataFrameAllowance);
      compiled = result.compiled;
      dataFrameByteLength = result.dataFrameByteLength;
    }
    submitGraph(device, compiled);
    const nodeIds = compiled.preflight.nodes.map(node => node.id);
    const dataFrameNodeIndex = nodeIds.indexOf('kepler-group-by-dataframe-aggregate');
    const dataFrameWorkload = compiled.preflight.nodes[dataFrameNodeIndex];
    const dataFrameStep =
      dataFrameNodeIndex < 0
        ? undefined
        : compiled
            .getExecutionPlan({maximumInvocationCount: 1, maximumCommandCount: 1})
            .steps.find(step => step.firstNodeIndex === dataFrameNodeIndex);
    return {
      dataFrameByteLength,
      peakDataFrameBytes,
      nodeIds,
      dataFrameWorkload,
      dataFrameStep,
      words: {
        keys: await keys.read(),
        keyValidity: await keyValidity.read(),
        firstRows: await firstRows.read(),
        status: await status.read(),
        measures: await Promise.all(
          measures.map(async ({values, validity}) => ({
            values: await values.read(),
            validity: await validity.read()
          }))
        )
      }
    };
  } finally {
    createBuffer.mockRestore();
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
}

test('published Group By matches the direct primitive and CPU reference word for word', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const [name, fixture] of Object.entries(groupByFixtures)) {
    const reducers = name === 'signedZeros' ? (['min', 'max'] as const) : operations;
    const direct = await executeGroupBy(device, fixture, reducers);
    const published = await executeGroupBy(device, fixture, reducers, DATAFRAME_ALLOWANCE);
    expect(published.words).toEqual(direct.words);
    expect(published.nodeIds.includes('kepler-group-by-dataframe-aggregate')).toBe(
      name !== 'empty'
    );
    if (name === 'empty') expect(published.dataFrameByteLength).toBe(0);
    else expect(published.dataFrameByteLength).toBeGreaterThan(0);
    if (name !== 'empty' && name !== 'signedZeros') {
      expect(published.nodeIds).toContain('kepler-group-by-aggregate-3-finalize');
      expect(published.nodeIds).toContain('kepler-group-by-aggregate-4-finalize');
      expect(published.nodeIds).not.toContain('kepler-group-by-aggregate-1-finalize');
      expect(published.nodeIds).not.toContain('kepler-group-by-aggregate-2-finalize');
    }

    const expected = referenceGroupBy(fixture, reducers);
    const {words} = published;
    expect(words.status).toEqual(expected.status);
    const groupCount = expected.keys.length;
    expect(words.keys.slice(0, groupCount)).toEqual(expected.keys);
    expect(words.keyValidity.slice(0, groupCount)).toEqual(expected.keyValidity);
    expect(words.firstRows.slice(0, groupCount)).toEqual(expected.firstRows);
    for (const [index, operation] of reducers.entries()) {
      const measure = expected.measures[index];
      const values = words.measures[index].values.slice(0, groupCount);
      if (name === 'signedZeros') {
        // The direct comparison above covers the sign bits on this device. WGSL permits an
        // implementation to ignore the sign of zero, so the portable oracle checks magnitude.
        expect(values.map(word => word & 0x7fffffff)).toEqual([0, 0]);
      } else {
        expect(values).toEqual(operation === 'count' ? measure.values : floatWords(measure.values));
      }
      expect(words.measures[index].validity.slice(0, groupCount)).toEqual(measure.validity);
    }
  }
});

test('published Group By falls back with an insufficient allowance or a sum-only request', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const [reducers, allowance] of [
    [operations, 4],
    // The mixed fixture has 248 B of persistent storage and up to 196 B of query scratch.
    [operations, 248],
    [['sum'], DATAFRAME_ALLOWANCE]
  ] as const) {
    const fixture = groupByFixtures.mixed;
    const direct = await executeGroupBy(device, fixture, reducers);
    const fallback = await executeGroupBy(device, fixture, reducers, allowance);
    expect(fallback.dataFrameByteLength).toBe(0);
    expect(fallback.peakDataFrameBytes).toBe(0);
    expect(fallback.nodeIds).toEqual(direct.nodeIds);
    expect(fallback.words).toEqual(direct.words);
  }
});

test('published Group By bounds peak buffers and marks a nested step as oversized', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const allowance = 444;
  const result = await executeGroupBy(device, groupByFixtures.mixed, operations, allowance);
  expect(result.peakDataFrameBytes).toBeGreaterThan(248);
  expect(result.peakDataFrameBytes).toBeLessThanOrEqual(allowance);
  expect(result.dataFrameByteLength).toBe(result.peakDataFrameBytes);
  expect(result.dataFrameWorkload?.commandCount).toBeGreaterThan(1);
  expect(result.dataFrameWorkload?.maximumInvocationCount).toBeGreaterThan(256);
  expect(result.dataFrameStep).toMatchObject({nodeCount: 1, exceedsBudget: true});
});

test('published Group By delegates only counts for unaligned batches', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const validity of [groupByFixtures.mixed.validity, undefined]) {
    const fixture = {...groupByFixtures.mixed, validity, valueChunkLengths: [4, 3]};
    const direct = await executeGroupBy(device, fixture, operations);
    const published = await executeGroupBy(device, fixture, operations, DATAFRAME_ALLOWANCE);
    expect(published.dataFrameByteLength).toBeGreaterThan(0);
    expect(published.nodeIds).toContain('kepler-group-by-dataframe-aggregate');
    expect(published.nodeIds).not.toContain('kepler-group-by-count-clear');
    expect(published.nodeIds).toContain('kepler-group-by-aggregate-1-finalize');
    expect(published.nodeIds).toContain('kepler-group-by-aggregate-2-finalize');
    expect(published.words).toEqual(direct.words);
    if (!validity) expect(published.words.status).toEqual([4, 0, 2, 0]);
  }
});

test('published extrema apply each field mask within the null-key group', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const result = await executeGroupBy(
    device,
    admittedNonfiniteGroup,
    ['count', 'min', 'max', 'min', 'max'],
    DATAFRAME_ALLOWANCE,
    ['amount', 'amount', 'amount', 'secondary', 'secondary']
  );
  expect(result.dataFrameByteLength).toBeGreaterThan(0);
  for (const measureIndex of [1, 2, 3, 4]) {
    expect(result.nodeIds).not.toContain(`kepler-group-by-aggregate-${measureIndex}-finalize`);
  }
  expect(result.words.status).toEqual([1, 0, 2, 0]);
  expect(result.words.keys[0]).toBe(2);
  expect(result.words.keyValidity[0]).toBe(0);
  expect(result.words.firstRows[0]).toBe(0);
  expect(result.words.measures.map(measure => measure.values[0])).toEqual([
    5, 0x40a00000, 0x40a00000, 0xc2200000, 0xc0400000
  ]);
  expect(result.words.measures.map(measure => measure.validity[0])).toEqual([1, 1, 1, 1, 1]);
});

test('float32 overflow has the same output words as the direct route on the same device', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const maximumFloat32 = 3.4028234663852886e38;
  const fixture = {
    ...groupByFixtures.nonfiniteWindow,
    values: [NaN, Infinity, maximumFloat32, maximumFloat32, NaN, 5, -Infinity]
  };
  const direct = await executeGroupBy(device, fixture, operations);
  const published = await executeGroupBy(device, fixture, operations, DATAFRAME_ALLOWANCE);
  expect(published.dataFrameByteLength).toBeGreaterThan(0);
  expect(published.words).toEqual(direct.words);
  // WGSL allows an indeterminate result after runtime overflow. Keep the absolute check on
  // the status words that describe membership, invalid keys and the original source values.
  expect(published.words.status.slice(0, 3)).toEqual([2, 1, 3]);
});

test('published Group By merges passes in first occurrence order', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = groupByFixtures.mixed;
  const reducers = ['count', 'min'] as const;
  const {passes} = planKeplerGroupByPasses({
    keySlotCount: fixture.dictionaryCount + 1,
    rowCount: fixture.key.length,
    measureCount: reducers.length,
    maximumSlotsPerPass: 3,
    maximumMeasuresPerPass: 1
  });
  const results = [];
  for (const pass of passes) {
    const passReducers = reducers.slice(pass.measureStart, pass.measureEnd);
    const {words, dataFrameByteLength} = await executeGroupBy(
      device,
      {...fixture, keyWindow: {start: pass.keyStart, capacity: pass.keyCapacity}},
      passReducers,
      DATAFRAME_ALLOWANCE
    );
    expect(dataFrameByteLength).toBeGreaterThan(0);
    const [groupCount] = words.status;
    results.push({
      pass,
      keys: Uint32Array.from(words.keys.slice(0, groupCount)),
      firstRows: Uint32Array.from(words.firstRows.slice(0, groupCount)),
      values: words.measures.map(({values}, index) => {
        const words = Uint32Array.from(values.slice(0, groupCount));
        return passReducers[index] === 'count' ? words : new Float32Array(words.buffer);
      }),
      validity: words.measures.map(({validity}) => Uint32Array.from(validity.slice(0, groupCount)))
    });
  }
  const merged = mergeKeplerGroupByPasses(results, reducers.length, [true, false]);
  const expected = referenceGroupBy(fixture, reducers);
  expect(merged.groupCount).toBe(expected.keys.length);
  expect(Array.from(merged.slots)).toEqual(expected.keys);
  expect(Array.from(merged.firstRows)).toEqual(expected.firstRows);
  expect(merged.values.map(values => Array.from(values))).toEqual(
    expected.measures.map(measure => measure.values)
  );
  expect(merged.validity.map(validity => Array.from(validity))).toEqual(
    expected.measures.map(measure => measure.validity)
  );
});
