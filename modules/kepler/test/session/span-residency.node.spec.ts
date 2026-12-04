// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {prepareArrowTableForGPUAnalytics} from '@luma-contributors/analysis/analysis-core';
import {NullDevice} from '@luma.gl/core/test-utils';
import * as arrow from 'apache-arrow';
import {expect, test, vi} from 'vitest';
import {DuckDBRuntime} from '../../../../examples/deck/kepler-compute/src/duckdb-runtime';
import {ResidentSqlGpuRuntime} from '../../../../examples/deck/kepler-compute/src/resident-sql-gpu-runtime';
import {runSqlWithFallback} from '../../../../examples/deck/kepler-compute/src/sql-backend-router';
import {KeplerArrowStreamPublisher} from '../../src/session/arrow-stream-publisher';
import {
  getPreparedArrowUploadByteLength,
  getRetainedArrowArrayBufferBytes,
  KeplerComputeSession
} from '../../src/session/compute-session';
import {estimateKeplerResidentRowCacheByteLength} from '../../src/session/resident-dataset';
import {
  encodeSpanRows,
  makeSpanResidencyFixture,
  makeSpanScalarOutputs,
  SPAN_LAYOUTS,
  SPAN_NAMES,
  SPAN_NORMALIZATION,
  SPAN_ROWS
} from './span-residency-oracle';

// Five live rows at (12 + 8 + 12) bytes, plus six eight-byte empty buffers.
const SPAN_UPLOAD_BYTES = 208;

function makeSingleRowTemporalTable() {
  return new arrow.Table(
    new arrow.RecordBatch({
      timestamp: arrow.makeData({
        type: new arrow.TimestampNanosecond(),
        data: BigInt64Array.of(1n)
      }),
      duration: arrow.makeData({type: new arrow.DurationNanosecond(), data: BigInt64Array.of(-1n)})
    })
  );
}

function makeDevice() {
  const device = new NullDevice({});
  // The NullDevice defaults to no storage bindings. Exercise the uploader with a fixed small cap.
  Object.defineProperty(device.limits, 'maxStorageBufferBindingSize', {value: 1024});
  return device;
}

test('prepared Kepler time span bytes match sliced Arrow rows and charge empty allocations', () => {
  const table = makeSpanResidencyFixture().select(SPAN_NAMES);
  const prepared = prepareArrowTableForGPUAnalytics(table, SPAN_NORMALIZATION);
  expect(table.batches.map(batch => batch.getChild('duration')!.data[0].offset)).toEqual([1, 0, 2]);
  expect(prepared.sourceBatches.map(batch => batch.sourceRowCount)).toEqual([3, 0, 2]);
  expect(prepared.sourceBatches.map(batch => batch.sourceRowIndexOffset)).toEqual([0, 3, 3]);
  expect(getPreparedArrowUploadByteLength(prepared)).toBe(SPAN_UPLOAD_BYTES);
  for (const name of SPAN_NAMES) {
    const column = prepared.timeSpanColumns![name];
    expect(column).toMatchObject(SPAN_LAYOUTS[name]);
    for (const [batchIndex, batch] of table.batches.entries()) {
      const values = Array.from(batch.getChild(name)!, value => {
        if (value === null || typeof value === 'bigint') return value;
        const [first, second] = value as Int32Array;
        return name === 'calendar' ? first * 12 + second : [first, second];
      });
      expect(values).toEqual(SPAN_ROWS[name][batchIndex]);
      const expected = encodeSpanRows(name, batchIndex);
      expect(column.chunks[batchIndex]).toEqual(expected.words);
      expect(column.validity[batchIndex]).toEqual(expected.validity);
    }
  }
});

test('span admission rejects conflicting names and misaligned batches before upload', () => {
  const table = makeSpanResidencyFixture(false);
  const prepared = prepareArrowTableForGPUAnalytics(table, SPAN_NORMALIZATION);
  const duration = prepared.timeSpanColumns!['duration'];
  expect(() =>
    getPreparedArrowUploadByteLength({
      ...prepared,
      timeSpanColumns: {value: {...duration, name: 'value'}}
    })
  ).toThrow(
    'KeplerComputeSession timeSpanColumns["value"] must match the column name and be distinct'
  );
  expect(() =>
    getPreparedArrowUploadByteLength({
      ...prepared,
      timeSpanColumns: {duration: {...duration, chunks: duration.chunks.slice(1)}}
    })
  ).toThrow(
    'KeplerComputeSession timeSpanColumns["duration"] must have one value chunk and one validity chunk per source batch (3)'
  );
  expect(() =>
    getPreparedArrowUploadByteLength({
      ...prepared,
      timeSpanColumns: {
        duration: {
          ...duration,
          chunks: [duration.chunks[0].subarray(2), ...duration.chunks.slice(1)]
        }
      }
    })
  ).toThrow(
    'KeplerComputeSession timeSpanColumns["duration"] batch 0 requires 6 value words and 3 validity rows'
  );
});

test('import and stream reject an undersized GPU reservation before creating span buffers', async () => {
  const table = makeSpanResidencyFixture(false).select(SPAN_NAMES);
  const first = new arrow.Table(table.schema, [table.batches[0]]);
  const prepared = prepareArrowTableForGPUAnalytics(first, SPAN_NORMALIZATION);
  const device = makeDevice();
  // The first three rows alone require 96 GPU bytes.
  const session = new KeplerComputeSession({
    device,
    memoryBudgetBytes: getRetainedArrowArrayBufferBytes(first, prepared) + 95
  });
  const allocate = vi.spyOn(device, 'createBuffer');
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
    expect(() =>
      session.importArrowDataset({id: 'import', table: first, normalization: SPAN_NORMALIZATION})
    ).toThrow(/budget/);
    await expect(stream.enqueue(table.batches[0])).rejects.toMatchObject({reason: 'memory-budget'});
    expect(allocate).not.toHaveBeenCalled();
    expect(session.registry.memoryUsage.totalBytes).toBe(0);
  } finally {
    allocate.mockRestore();
    await stream.dispose(Promise.resolve());
    await session.destroy(Promise.resolve());
    device.destroy();
  }
});

test.each([23, 24])('mixed timestamp and duration admission with %i GPU bytes', async gpuBudget => {
  const table = makeSingleRowTemporalTable();
  const prepared = prepareArrowTableForGPUAnalytics(table, SPAN_NORMALIZATION);
  const cpuBytes = getRetainedArrowArrayBufferBytes(table, prepared);
  const device = makeDevice();
  const session = new KeplerComputeSession({device, memoryBudgetBytes: cpuBytes + gpuBudget});
  const stream = new KeplerArrowStreamPublisher({
    session,
    id: 'stream',
    normalization: SPAN_NORMALIZATION,
    maximumQueuedBytes: 1024,
    maximumQueuedBatches: 1,
    maximumBatchRows: 1,
    dictionaryEvolution: 'fixed'
  });
  const allocate = vi.spyOn(device, 'createBuffer');
  const importTable = () =>
    session.importArrowDataset({id: 'import', table, normalization: SPAN_NORMALIZATION});
  try {
    expect(getPreparedArrowUploadByteLength(prepared)).toBe(24);
    if (gpuBudget === 24) {
      expect(importTable().value.uploadedBufferBytes).toBe(24);
      expect(session.registry.memoryUsage.totalBytes).toBe(cpuBytes + 24);
      await session.removeDataset('import', Promise.resolve());
      expect((await stream.enqueue(table.batches[0])).value.uploadedBufferBytes).toBe(24);
      expect(session.registry.memoryUsage.totalBytes).toBe(cpuBytes + 24);
    } else {
      expect(importTable).toThrow(/memory budget/);
      await expect(stream.enqueue(table.batches[0])).rejects.toMatchObject({
        reason: 'memory-budget'
      });
      expect(allocate).not.toHaveBeenCalled();
      expect(session.registry.memoryUsage.totalBytes).toBe(0);
    }
  } finally {
    allocate.mockRestore();
    await stream.dispose(Promise.resolve());
    await session.destroy(Promise.resolve());
    device.destroy();
  }
});

test.each([
  'sequential',
  'queued'
] as const)('streamed shared slices match exact one-shot memory with %s appends', async mode => {
  const original = new arrow.RecordBatch({
    duration: arrow.makeData({
      type: new arrow.DurationNanosecond(),
      data: BigInt64Array.of(-9007199254740993n, 0n, 2n, 3n),
      nullBitmap: Uint8Array.of(0b1011)
    })
  });
  const first = original.slice(0, 2);
  const second = original.slice(2, 4);
  const table = new arrow.Table(original.schema, [first, second]);
  const sourceBytes = getRetainedArrowArrayBufferBytes(table);
  const firstSourceBytes = getRetainedArrowArrayBufferBytes(new arrow.Table(first.schema, [first]));
  const secondSourceBytes = getRetainedArrowArrayBufferBytes(
    new arrow.Table(second.schema, [second])
  );
  expect(firstSourceBytes).toBe(sourceBytes);
  expect(secondSourceBytes).toBe(sourceBytes);
  expect(first.getChild('duration')!.data[0].values.buffer).toBe(
    second.getChild('duration')!.data[0].values.buffer
  );
  // Four rows with two value words and one validity word per row in each of CPU and GPU storage.
  const retainedBytes = sourceBytes + 48;
  const device = makeDevice();
  const session = new KeplerComputeSession({device, memoryBudgetBytes: retainedBytes + 48});
  try {
    const imported = session.importArrowDataset({
      id: 'import',
      table,
      normalization: SPAN_NORMALIZATION
    });
    expect(imported.value.retainedArrayBufferBytes).toBe(retainedBytes);
    expect(session.registry.memoryUsage.totalBytes).toBe(retainedBytes + 48);
    await session.removeDataset('import', Promise.resolve());
    const stream = new KeplerArrowStreamPublisher({
      session,
      id: 'stream',
      normalization: SPAN_NORMALIZATION,
      maximumQueuedBytes: 2 * sourceBytes,
      maximumQueuedBatches: 2,
      maximumBatchRows: 2,
      dictionaryEvolution: 'fixed'
    });
    try {
      const firstAppend = stream.enqueue(first);
      // Attach the lease in the first publication's continuation, before the next job runs.
      const leasedPrefix = firstAppend.then(() =>
        session.registry.acquireDataset('stream', {allowIncomplete: true})
      );
      const queuedAppend = mode === 'queued' ? stream.enqueue(second) : undefined;
      if (queuedAppend) {
        // The queue limit still counts each slice independently.
        expect(stream.queuedBytes).toBe(2 * sourceBytes);
        expect(session.registry.memoryUsage.reservedBytes.cpu).toBe(sourceBytes);
      }
      const lease = await leasedPrefix;
      try {
        const appended = await (queuedAppend ?? stream.enqueue(second));
        expect(appended.value.retainedArrayBufferBytes).toBe(
          imported.value.retainedArrayBufferBytes
        );
        expect(session.registry.memoryUsage.totalBytes).toBe(retainedBytes + 48);
        const completed = await stream.finish();
        expect(completed.value.retainedArrayBufferBytes).toBe(retainedBytes);
        expect(completed.batches.map(batch => batch.sourceRowOffset)).toEqual([0, 2]);
        await stream.dispose(Promise.resolve());
        expect(lease.isValid()).toBe(true);
        expect(session.registry.memoryUsage.totalBytes).toBe(sourceBytes + 24 + 24);
      } finally {
        await lease.release();
      }
      expect(session.registry.memoryUsage.totalBytes).toBe(0);
    } finally {
      await stream.dispose(Promise.resolve());
    }
  } finally {
    await session.destroy(Promise.resolve());
    device.destroy();
  }
});

test('routed SQL refuses DuckDB registration when lazy Arrow rows omit a retained span', async () => {
  const source = new arrow.Table({
    elapsed: arrow.makeVector(
      arrow.makeData({type: new arrow.DurationNanosecond(), data: BigInt64Array.of(-7n)})
    )
  });
  const prepared = prepareArrowTableForGPUAnalytics(source, SPAN_NORMALIZATION);
  const device = makeDevice();
  const session = new KeplerComputeSession({device, memoryBudgetBytes: 4096});
  const outputs = makeSpanScalarOutputs(device, [[11]]);
  const destroy = vi.fn(() => outputs.destroy());
  const request = session.registry.beginRequest('lazy-sql', []);
  const schema = [{name: 'value', format: 'sint32'}] as const;
  const cpuReservation = session.registry.reserveMemory(
    estimateKeplerResidentRowCacheByteLength(schema, [1]) + 12,
    'cpu',
    'source'
  );
  const gpuReservation = session.registry.reserveMemory(36, 'gpu', 'source');
  const planner = new ResidentSqlGpuRuntime(session);
  const connection = {
    query: vi.fn(async () => arrow.tableFromArrays({value: Int32Array.of(11)})),
    getTableNames: vi.fn(async () => ['events']),
    insertArrowTable: vi.fn(async () => {}),
    destroy: vi.fn(async () => {})
  };
  let duckDb: DuckDBRuntime | undefined;
  try {
    const lazy = session.adoptResidentDataset({
      id: 'events',
      ...outputs,
      destroy,
      schema,
      timeSpanColumns: prepared.timeSpanColumns,
      request,
      cpuReservation,
      gpuReservation
    })!;
    const runtime = new DuckDBRuntime({
      session,
      datasetId: 'events',
      createConnection: async () => connection
    });
    duckDb = runtime;
    await runtime.initialize();
    for (const sql of ['SELECT * FROM events', 'SELECT elapsed FROM events']) {
      const executeGpu = vi.fn(async () => 1);
      const executeDuckDb = vi.fn(async () => {
        if (!runtime.sourceRegistered) await runtime.registerSource();
        await runtime.runSql(sql);
      });
      await expect(
        runSqlWithFallback({sql, planner: planner.planner, executeGpu, executeDuckDb})
      ).rejects.toThrow(
        /DuckDB cannot register lazy relation .* omits retained time spans \["elapsed"\]/
      );
      expect(executeGpu).not.toHaveBeenCalled();
      expect(executeDuckDb).toHaveBeenCalledOnce();
    }
    expect(runtime.sourceRegistered).toBe(false);
    expect(runtime.currentResult).toBeUndefined();
    expect(lazy.value.resident?.readbackByteLength).toBe(0);
    expect(connection.insertArrowTable).not.toHaveBeenCalled();
    expect(connection.query).not.toHaveBeenCalled();
  } finally {
    await duckDb?.destroy();
    planner.destroy();
    cpuReservation.release();
    gpuReservation.release();
    await session.registry.finishRequest(request);
    await session.destroy(Promise.resolve());
    if (!destroy.mock.calls.length) outputs.destroy();
    device.destroy();
  }
});

test('lazy adoption charges shared timestamp and span backing bytes once', async () => {
  const prepared = prepareArrowTableForGPUAnalytics(
    makeSingleRowTemporalTable(),
    SPAN_NORMALIZATION
  );
  const words = Uint32Array.of(1, 0, 1, 0xffffffff, 0xffffffff, 1);
  const timeColumns = {
    value: {
      ...prepared.timeColumns['timestamp'],
      name: 'value',
      chunks: [words.subarray(0, 2)],
      validity: [words.subarray(2, 3)]
    }
  };
  const timeSpanColumns = {
    duration: {
      ...prepared.timeSpanColumns!['duration'],
      chunks: [words.subarray(3, 5)],
      validity: [words.subarray(5, 6)]
    }
  };
  const device = makeDevice();
  const session = new KeplerComputeSession({device, memoryBudgetBytes: 1024});
  const outputs = makeSpanScalarOutputs(device, [[1]]);
  const destroy = vi.fn(() => outputs.destroy());
  const request = session.registry.beginRequest('lazy-span-result', []);
  const schema = [{name: 'value', format: 'sint32'}] as const;
  const cpuBytes = estimateKeplerResidentRowCacheByteLength(schema, [1]) + 24;
  // Two padded scalar buffers use 24 bytes, plus 12 each for timestamp and duration.
  const cpuReservation = session.registry.reserveMemory(cpuBytes, 'cpu', 'source');
  const gpuReservation = session.registry.reserveMemory(48, 'gpu', 'source');
  try {
    const adopted = session.adoptResidentDataset({
      id: 'lazy-result',
      ...outputs,
      destroy,
      schema,
      timeColumns,
      timeSpanColumns,
      request,
      cpuReservation,
      gpuReservation
    });
    expect(adopted?.value.retainedArrayBufferBytes).toBe(cpuBytes);
    expect(adopted?.value.uploadedBufferBytes).toBe(48);
    expect(session.registry.memoryUsage.totalBytes).toBe(cpuBytes + 48);
    await session.removeDataset('lazy-result', Promise.resolve());
    expect(destroy).toHaveBeenCalledOnce();
  } finally {
    cpuReservation.release();
    gpuReservation.release();
    await session.registry.finishRequest(request);
    await session.destroy(Promise.resolve());
    if (!destroy.mock.calls.length) outputs.destroy();
    device.destroy();
  }
});

test('an append upload failure frees staged span buffers and keeps the published prefix', async () => {
  const table = makeSpanResidencyFixture(false).select(SPAN_NAMES);
  const device = makeDevice();
  const session = new KeplerComputeSession({device, memoryBudgetBytes: 4096});
  const stream = new KeplerArrowStreamPublisher({
    session,
    id: 'stream',
    normalization: SPAN_NORMALIZATION,
    maximumQueuedBytes: 1024,
    maximumQueuedBatches: 1,
    maximumBatchRows: 4,
    dictionaryEvolution: 'fixed'
  });
  const createBuffer = device.createBuffer.bind(device);
  const staged: ReturnType<typeof createBuffer>[] = [];
  const allocate = vi.spyOn(device, 'createBuffer');
  try {
    const prefix = await stream.enqueue(table.batches[0]);
    const buffer = prefix.value.timeSpanColumns['duration'].values.data[0].buffer;
    const committed = session.registry.memoryUsage.totalBytes;
    allocate.mockImplementation(options => {
      // Fail while creating validity for the second span, after the first span pair succeeded.
      if (staged.length === 3) throw new Error('Injected validity allocation failure');
      const allocated = createBuffer(options);
      staged.push(allocated);
      return allocated;
    });
    await expect(stream.enqueue(table.batches[2])).rejects.toThrow(
      'Injected validity allocation failure'
    );
    expect(staged).toHaveLength(3);
    expect(staged.every(chunk => chunk.destroyed)).toBe(true);
    expect(stream.snapshot?.population?.state).toBe('failed');
    expect(stream.snapshot?.value.timeSpanColumns['duration'].values.data[0].buffer).toBe(buffer);
    expect(buffer.destroyed).toBe(false);
    expect(session.registry.memoryUsage.totalBytes).toBe(committed);
    await stream.dispose(Promise.resolve());
    expect(buffer.destroyed).toBe(true);
  } finally {
    allocate.mockRestore();
    await stream.dispose(Promise.resolve());
    await session.destroy(Promise.resolve());
    device.destroy();
  }
});

test('invalid and already-cancelled adoption leaves caller buffers and reservations live', async () => {
  const table = makeSpanResidencyFixture(false);
  const prepared = prepareArrowTableForGPUAnalytics(table, SPAN_NORMALIZATION);
  const device = makeDevice();
  const session = new KeplerComputeSession({device, memoryBudgetBytes: 4096});
  const outputs = makeSpanScalarOutputs(device);
  const destroy = vi.fn(() => outputs.destroy());
  const request = session.registry.beginRequest('span-result', []);
  const cpuReservation = session.registry.reserveMemory(
    getRetainedArrowArrayBufferBytes(table, prepared),
    'cpu',
    'source'
  );
  // Two scalar vectors, each with 5 data words and 2 padding words per chunk.
  const gpuReservation = session.registry.reserveMemory(
    88 + SPAN_UPLOAD_BYTES - 1,
    'gpu',
    'source'
  );
  const allocate = vi.spyOn(device, 'createBuffer');
  const options = {
    id: 'result',
    table,
    prepared,
    ...outputs,
    destroy,
    request,
    cpuReservation,
    gpuReservation
  };
  try {
    const duration = prepared.timeSpanColumns!['duration'];
    if (duration.kind !== 'duration') throw new Error('Fixture requires a duration column');
    expect(() =>
      session.adoptArrowDataset({
        ...options,
        prepared: {
          ...prepared,
          timeSpanColumns: {...prepared.timeSpanColumns, duration: {...duration, unit: 'second'}}
        }
      })
    ).toThrow(
      'KeplerComputeSession prepared.timeSpanColumns["duration"] must match the retained Arrow duration or interval layout and unit'
    );
    expect(() => session.adoptArrowDataset(options)).toThrow(
      'Adopted outputs exceed their memory reservations'
    );
    expect(allocate).not.toHaveBeenCalled();
    gpuReservation.resize(88 + SPAN_UPLOAD_BYTES);
    request.cancel();
    expect(session.adoptArrowDataset(options)).toBeNull();
    expect(
      session.adoptResidentDataset({
        ...options,
        schema: [{name: 'value', format: 'sint32'}],
        timeSpanColumns: prepared.timeSpanColumns
      })
    ).toBeNull();
    expect(allocate).not.toHaveBeenCalled();
    expect(outputs.columns.value.data.every(chunk => !chunk.buffer.destroyed)).toBe(true);
    expect(cpuReservation.isActive && gpuReservation.isActive).toBe(true);
    expect(destroy).not.toHaveBeenCalled();
  } finally {
    allocate.mockRestore();
    outputs.destroy();
    cpuReservation.release();
    gpuReservation.release();
    await session.registry.finishRequest(request);
    await session.destroy(Promise.resolve());
    device.destroy();
  }
});

test.each([
  'cancel during upload',
  'allocation failure'
] as const)('adoption rolls back staged span uploads on %s', async failure => {
  const table = makeSpanResidencyFixture(false).select(SPAN_NAMES);
  const prepared = prepareArrowTableForGPUAnalytics(table, SPAN_NORMALIZATION);
  const device = makeDevice();
  const session = new KeplerComputeSession({device, memoryBudgetBytes: 4096});
  const request = session.registry.beginRequest('span-result', []);
  const cpuBytes = getRetainedArrowArrayBufferBytes(table, prepared);
  const cpuReservation = session.registry.reserveMemory(cpuBytes, 'cpu', 'source');
  const gpuReservation = session.registry.reserveMemory(SPAN_UPLOAD_BYTES, 'gpu', 'source');
  const destroy = vi.fn();
  const createBuffer = device.createBuffer.bind(device);
  const staged: ReturnType<typeof createBuffer>[] = [];
  const allocate = vi.spyOn(device, 'createBuffer').mockImplementation(options => {
    if (failure === 'allocation failure' && staged.length === 7)
      throw new Error('Injected adoption validity allocation failure');
    const buffer = createBuffer(options);
    staged.push(buffer);
    if (failure === 'cancel during upload' && staged.length === 1) request.cancel();
    return buffer;
  });
  const adopt = () =>
    session.adoptArrowDataset({
      id: 'result',
      table,
      prepared,
      columns: {},
      validity: {},
      destroy,
      request,
      cpuReservation,
      gpuReservation
    });
  try {
    if (failure === 'allocation failure') {
      expect(adopt).toThrow('Injected adoption validity allocation failure');
      expect(staged).toHaveLength(7);
    } else {
      expect(adopt()).toBeNull();
      expect(staged.length).toBeGreaterThan(0);
    }
    expect(staged.every(buffer => buffer.destroyed)).toBe(true);
    expect(session.registry.getDataset('result')).toBeUndefined();
    expect(cpuReservation.isActive && gpuReservation.isActive).toBe(true);
    expect(destroy).not.toHaveBeenCalled();
  } finally {
    allocate.mockRestore();
    cpuReservation.release();
    gpuReservation.release();
    await session.registry.finishRequest(request);
    await session.destroy(Promise.resolve());
    device.destroy();
  }
});

test('retiring an adopted dataset disposes its own spans while another dataset is leased', async () => {
  const table = makeSpanResidencyFixture(false).select(SPAN_NAMES);
  const prepared = prepareArrowTableForGPUAnalytics(table, SPAN_NORMALIZATION);
  const device = makeDevice();
  const session = new KeplerComputeSession({device, memoryBudgetBytes: 4096});
  const request = session.registry.beginRequest('span-result', []);
  const cpuBytes = getRetainedArrowArrayBufferBytes(table, prepared);
  const cpuReservation = session.registry.reserveMemory(cpuBytes, 'cpu', 'source');
  const gpuReservation = session.registry.reserveMemory(SPAN_UPLOAD_BYTES, 'gpu', 'source');
  const destroy = vi.fn();
  try {
    const first = session.adoptArrowDataset({
      id: 'first',
      table,
      prepared,
      columns: {},
      validity: {},
      destroy,
      request,
      cpuReservation,
      gpuReservation
    })!;
    const second = session.importArrowDataset({
      id: 'second',
      table,
      normalization: SPAN_NORMALIZATION
    });
    const firstSpan = first.value.timeSpanColumns['duration'];
    const secondSpan = second.value.timeSpanColumns['duration'];
    const lease = session.registry.acquireDataset('second');
    try {
      // JavaScript can replace a TypeScript readonly property. Disposal must retain its handles.
      Reflect.set(first.value, 'timeSpanColumns', second.value.timeSpanColumns);
      await session.removeDataset('first', Promise.resolve());
      const firstChunks = [...firstSpan.values.data, ...firstSpan.validity.data];
      const secondChunks = [...secondSpan.values.data, ...secondSpan.validity.data];
      expect(firstChunks.every(chunk => chunk.buffer.destroyed)).toBe(true);
      expect(secondChunks.every(chunk => !chunk.buffer.destroyed)).toBe(true);
      expect(destroy).toHaveBeenCalledOnce();
    } finally {
      await lease.release();
    }
  } finally {
    cpuReservation.release();
    gpuReservation.release();
    await session.registry.finishRequest(request);
    await session.destroy(Promise.resolve());
    device.destroy();
  }
});

test('span-only Arrow adoption retains batch topology and recovers from the prepared words', async () => {
  const table = makeSpanResidencyFixture(false).select(SPAN_NAMES);
  const prepared = prepareArrowTableForGPUAnalytics(table, SPAN_NORMALIZATION);
  const device = makeDevice();
  const replacement = makeDevice();
  const session = new KeplerComputeSession({device, memoryBudgetBytes: 4096});
  const request = session.registry.beginRequest('span-result', []);
  const cpuBytes = getRetainedArrowArrayBufferBytes(table, prepared);
  const cpuReservation = session.registry.reserveMemory(cpuBytes, 'cpu', 'source');
  const gpuReservation = session.registry.reserveMemory(SPAN_UPLOAD_BYTES, 'gpu', 'source');
  const destroy = vi.fn();
  try {
    const adopted = session.adoptArrowDataset({
      id: 'result',
      table,
      prepared,
      columns: {},
      validity: {},
      destroy,
      request,
      cpuReservation,
      gpuReservation
    })!;
    expect(adopted.value.analytics.table.numRows).toBe(5);
    expect(adopted.value.uploadedBufferBytes).toBe(SPAN_UPLOAD_BYTES);
    expect(
      adopted.value.timeSpanColumns['duration'].values.data.map(chunk => chunk.length)
    ).toEqual([3, 0, 2]);
    const previousBuffer = adopted.value.timeSpanColumns['duration'].values.data[0].buffer;
    await session.registry.finishRequest(request);
    await session.handleDeviceLoss();
    expect(destroy).toHaveBeenCalledOnce();
    expect(previousBuffer.destroyed).toBe(true);
    expect(session.registry.memoryUsage.totalBytes).toBe(cpuBytes);
    const [restored] = await session.recoverDevice(replacement);
    expect(restored.value.prepared).toBe(prepared);
    expect(restored.batches.map(batch => batch.sourceRowOffset)).toEqual([0, 3, 3]);
    const restoredBuffer = restored.value.timeSpanColumns['duration'].values.data[0].buffer;
    expect(restoredBuffer).not.toBe(previousBuffer);
    for (const name of SPAN_NAMES) {
      const span = restored.value.timeSpanColumns[name];
      for (const [batchIndex, {sourceRowCount}] of prepared.sourceBatches.entries()) {
        if (!sourceRowCount) continue;
        const expected = encodeSpanRows(name, batchIndex);
        for (const [vector, words] of [
          [span.values, expected.words],
          [span.validity, expected.validity]
        ] as const) {
          const chunk = vector.data[batchIndex];
          const bytes = await chunk.buffer.readAsync(chunk.byteOffset, words.byteLength);
          expect(new Uint32Array(bytes.buffer, bytes.byteOffset, words.length)).toEqual(words);
        }
      }
    }
    expect(restored.value.uploadedBufferBytes).toBe(SPAN_UPLOAD_BYTES);
    expect(session.registry.memoryUsage.totalBytes).toBe(cpuBytes + SPAN_UPLOAD_BYTES);
  } finally {
    cpuReservation.release();
    gpuReservation.release();
    await session.registry.finishRequest(request);
    await session.destroy(Promise.resolve());
    replacement.destroy();
    device.destroy();
  }
});
