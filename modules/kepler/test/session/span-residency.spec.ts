// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {prepareArrowTableForGPUAnalytics} from '@luma-contributors/analysis/analysis-core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GPUVector} from '@luma.gl/graph/gpu-data';
import * as arrow from 'apache-arrow';
import {expect, test, vi} from 'vitest';
import {ResidentSqlGpuRuntime} from '../../../../examples/deck/kepler-compute/src/resident-sql-gpu-runtime';
import {SqlExecutionRefusal} from '../../../../examples/deck/kepler-compute/src/sql-backend-router';
import {requireTestDevice} from '../../../analysis/test/utils/require-test-device';
import {KeplerArrowStreamPublisher} from '../../src/session/arrow-stream-publisher';
import {
  getRetainedArrowArrayBufferBytes,
  KeplerComputeSession,
  type KeplerArrowDataset
} from '../../src/session/compute-session';
import {estimateKeplerResidentRowCacheByteLength} from '../../src/session/resident-dataset';
import {
  encodeSpanRows,
  makeSpanResidencyFixture,
  makeSpanScalarOutputs,
  SPAN_LAYOUTS,
  SPAN_NAMES,
  SPAN_NORMALIZATION
} from './span-residency-oracle';

async function readWords(vector: GPUVector, batchIndex: number, wordCount: number) {
  if (wordCount === 0) return new Uint32Array();
  const chunk = vector.data[batchIndex];
  const bytes = await chunk.buffer.readAsync(chunk.byteOffset, wordCount * 4);
  return new Uint32Array(bytes.buffer, bytes.byteOffset, wordCount);
}

async function expectSpanReadback(dataset: KeplerArrowDataset) {
  expect(Object.keys(dataset.timeSpanColumns)).toEqual(SPAN_NAMES);
  for (const name of SPAN_NAMES) {
    const span = dataset.timeSpanColumns[name];
    const prepared = dataset.prepared.timeSpanColumns![name];
    expect(span.metadata).toBe(prepared);
    expect(span.metadata).toMatchObject(SPAN_LAYOUTS[name]);
    expect(span.values.format).toBe(SPAN_LAYOUTS[name].format);
    expect(span.validity.format).toBe('uint32');
    expect(span.values.data.map(chunk => chunk.length)).toEqual([3, 0, 2]);
    expect(span.validity.data.map(chunk => chunk.length)).toEqual([3, 0, 2]);
    expect(span.values.data[1].buffer.byteLength).toBe(8);
    expect(span.validity.data[1].buffer.byteLength).toBe(8);
    for (const batchIndex of [0, 1, 2]) {
      const expected = encodeSpanRows(name, batchIndex);
      const words = await readWords(span.values, batchIndex, expected.words.length);
      const validity = await readWords(span.validity, batchIndex, expected.validity.length);
      expect(words).toEqual(prepared.chunks[batchIndex]);
      expect(validity).toEqual(prepared.validity[batchIndex]);
      expect(words).toEqual(expected.words);
      expect(validity).toEqual(expected.validity);
    }
  }
}

test('Arrow import and append retain exact words, validity, and earlier buffers', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const session = new KeplerComputeSession({device, memoryBudgetBytes: 1 << 20});
  const table = makeSpanResidencyFixture();
  const stream = new KeplerArrowStreamPublisher({
    session,
    id: 'stream',
    normalization: SPAN_NORMALIZATION,
    maximumQueuedBytes: 1024,
    maximumQueuedBatches: 1,
    maximumBatchRows: 4,
    dictionaryEvolution: 'fixed'
  });
  try {
    const imported = session.importArrowDataset({
      id: 'import',
      table,
      normalization: SPAN_NORMALIZATION
    });
    await expectSpanReadback(imported.value);
    expect(Object.keys(imported.value.columns)).toEqual(['value']);
    expect(() =>
      session.openExplorer('import', {
        workingMemoryBudgetBytes: 1024,
        dimensions: [{id: 'duration', kind: 'range', column: 'duration'}]
      })
    ).toThrow('Unknown dimension column');

    const first = await stream.enqueue(table.batches[0]);
    const firstSpan = first.value.timeSpanColumns['duration'];
    const firstBuffer = firstSpan.values.data[0].buffer;
    const write = vi.spyOn(firstBuffer, 'write');
    await stream.enqueue(table.batches[1]);
    await stream.enqueue(table.batches[2]);
    const completed = await stream.finish();
    expect(completed.batches.map(batch => batch.sourceRowOffset)).toEqual([0, 3, 3]);
    expect(completed.value.timeSpanColumns['duration'].values.data[0].buffer).toBe(firstBuffer);
    expect(completed.value.timeSpanColumns['duration'].metadata.chunks[0]).toBe(
      firstSpan.metadata.chunks[0]
    );
    expect(write).not.toHaveBeenCalled();
    write.mockRestore();
    expect(firstSpan.values.data).toHaveLength(1);
    await expectSpanReadback(completed.value);
    for (const dataset of [imported.value, completed.value]) {
      expect(await readWords(dataset.columns['value'], 0, 3)).toEqual(Uint32Array.of(11, 12, 13));
      expect(await readWords(dataset.timeColumns['timestamp'].timestamps, 0, 6)).toEqual(
        Uint32Array.of(0xfffffff9, 0xffffffff, 0, 0, 8, 0)
      );
      expect(dataset.timeColumns['timestamp'].metadata.unit).toBe('nanosecond');
    }
    await stream.dispose(Promise.resolve());
    expect(firstBuffer.destroyed).toBe(true);
    await session.removeDataset('import', Promise.resolve());
    expect(session.registry.memoryUsage.totalBytes).toBe(0);
  } finally {
    await stream.dispose(Promise.resolve());
    await session.destroy(Promise.resolve());
  }
});

test.each([
  'arrow',
  'lazy'
] as const)('%s adoption retains prepared span and validity bytes beside borrowed scalar storage', async mode => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const session = new KeplerComputeSession({device, memoryBudgetBytes: 1 << 20});
  const table = makeSpanResidencyFixture(false);
  const prepared = prepareArrowTableForGPUAnalytics(table, SPAN_NORMALIZATION);
  const outputs = makeSpanScalarOutputs(device);
  const destroy = vi.fn(() => outputs.destroy());
  const request = session.registry.beginRequest('span-result', []);
  const schema = [{name: 'value', format: 'sint32'}] as const;
  const cpuBytes =
    mode === 'arrow'
      ? getRetainedArrowArrayBufferBytes(table, prepared)
      : estimateKeplerResidentRowCacheByteLength(schema, [3, 0, 2]) + 160;
  // Scalar bytes include chunk offsets and padding. Spans use 160 live and 48 empty bytes.
  const gpuBytes = 88 + 160 + 48;
  const cpuReservation = session.registry.reserveMemory(cpuBytes, 'cpu', 'source');
  const gpuReservation = session.registry.reserveMemory(gpuBytes, 'gpu', 'source');
  const options = {id: 'result', ...outputs, destroy, request, cpuReservation, gpuReservation};
  try {
    const snapshot =
      mode === 'arrow'
        ? session.adoptArrowDataset({...options, table, prepared})
        : session.adoptResidentDataset({
            ...options,
            schema,
            timeSpanColumns: prepared.timeSpanColumns
          });
    expect(snapshot?.value.uploadedBufferBytes).toBe(gpuBytes);
    expect(snapshot?.value.retainedArrayBufferBytes).toBe(cpuBytes);
    expect(session.registry.memoryUsage.totalBytes).toBe(cpuBytes + gpuBytes);
    expect(cpuReservation.isActive || gpuReservation.isActive).toBe(false);
    const value = snapshot!.value;
    await expectSpanReadback(value);
    expect(value.columns['value'].data[0].buffer).toBe(outputs.columns.value.data[0].buffer);
    expect(value.columns['value'].data[0].byteOffset).toBe(4);
    expect(await readWords(value.columns['value'], 0, 3)).toEqual(Uint32Array.of(11, 12, 13));
    const spanBuffers = Object.values(value.timeSpanColumns).flatMap(span =>
      [...span.values.data, ...span.validity.data].map(chunk => chunk.buffer)
    );
    await session.removeDataset('result', Promise.resolve());
    expect(spanBuffers.every(buffer => buffer.destroyed)).toBe(true);
    expect(destroy).toHaveBeenCalledOnce();
    expect(session.registry.memoryUsage.totalBytes).toBe(0);
  } finally {
    cpuReservation.release();
    gpuReservation.release();
    await session.registry.finishRequest(request);
    await session.destroy(Promise.resolve());
    if (!destroy.mock.calls.length) outputs.destroy();
  }
});

test('GPU SQL refuses span wildcards and executes a scalar projection', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const session = new KeplerComputeSession({device, memoryBudgetBytes: 16 << 20});
  const runtime = new ResidentSqlGpuRuntime(session);
  try {
    session.importArrowDataset({
      id: 'events',
      table: new arrow.Table(
        new arrow.RecordBatch({
          value: arrow.makeData({type: new arrow.Int32(), data: Int32Array.of(11, 12)}),
          elapsed: arrow.makeData({
            type: new arrow.DurationNanosecond(),
            data: BigInt64Array.of(-7n, 8n)
          })
        })
      ),
      normalization: SPAN_NORMALIZATION
    });
    expect(() => runtime.planner.query('SELECT * FROM events WHERE value = 11')).toThrow(
      SqlExecutionRefusal
    );
    expect(() => runtime.planner.query('SELECT events.* FROM events WHERE value = 11')).toThrow(
      'Column "elapsed" contains Arrow durations or intervals unsupported by GPU SQL'
    );
    const execution = await runtime.execute(
      runtime.planner.query('SELECT value FROM events WHERE value = 11')
    );
    try {
      expect(execution.rowCount).toBe(1);
      const {source, resident} = execution.dataset.value;
      await resident?.ensureRows([0]);
      expect(source.schema.fields.map(field => field.name)).toEqual(['value']);
      expect(source.getChild('value')?.get(0)).toBe(11);
    } finally {
      await execution.discard?.();
    }
  } finally {
    runtime.destroy();
    await session.destroy(Promise.resolve());
  }
});
