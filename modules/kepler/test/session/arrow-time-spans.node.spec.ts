// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {prepareArrowTableForGPUAnalytics} from '@luma-contributors/analysis/analysis-core';
import {NullDevice} from '@luma.gl/core/test-utils';
import * as arrow from 'apache-arrow';
import {expect, test, vi} from 'vitest';
import {KeplerArrowStreamPublisher} from '../../src/session/arrow-stream-publisher';
import {
  getRetainedArrowArrayBufferBytes,
  KeplerComputeSession
} from '../../src/session/compute-session';

const NORMALIZATION = {extendedTemporalTypes: true};
// Two rows with two duration words, one month word, two day-time words and one mask per column.
const RETAINED_TIME_SPAN_BYTES = 2 * (12 + 8 + 12);
const UNSUPPORTED_COLUMNS =
  'Kepler resident Arrow datasets cannot publish duration or interval columns ["duration","calendar","dayTime"]';

function makeTimeSpanTable(): arrow.Table {
  return new arrow.Table(
    new arrow.RecordBatch({
      id: arrow.makeData({type: new arrow.Uint32(), data: Uint32Array.of(1, 2)}),
      duration: arrow.makeData({
        type: new arrow.DurationNanosecond(),
        data: BigInt64Array.of(-9007199254740993n, 23n),
        nullBitmap: Uint8Array.of(0b01)
      }),
      calendar: arrow.makeData({type: new arrow.IntervalYearMonth(), data: Int32Array.of(-13, 4)}),
      dayTime: arrow.makeData({
        type: new arrow.IntervalDayTime(),
        data: Int32Array.of(-1, 500, 2, -5)
      })
    })
  );
}

test('Kepler refuses selected Arrow time spans before allocation and can import the scalar selection', async () => {
  const table = makeTimeSpanTable();
  const device = new NullDevice({});
  const session = new KeplerComputeSession({device, memoryBudgetBytes: 1024});
  const createBuffer = vi.spyOn(device, 'createBuffer');
  try {
    expect(() =>
      session.importArrowDataset({id: 'spans', table, normalization: NORMALIZATION})
    ).toThrow(UNSUPPORTED_COLUMNS);
    expect(createBuffer).not.toHaveBeenCalled();
    expect(session.registry.getDataset('spans')).toBeUndefined();
    expect(session.registry.memoryUsage.totalBytes).toBe(0);

    const snapshot = session.importArrowDataset({
      id: 'spans',
      table,
      normalization: {...NORMALIZATION, columns: ['id']}
    });
    expect(Object.keys(snapshot.value.columns)).toEqual(['id']);
    expect(snapshot.value.columns['id'].length).toBe(2);
  } finally {
    createBuffer.mockRestore();
    await session.destroy(Promise.resolve());
    device.destroy();
  }
});

test('retained Arrow bytes include all time span value and validity buffers once', () => {
  const table = makeTimeSpanTable();
  const prepared = prepareArrowTableForGPUAnalytics(table, NORMALIZATION);
  const sourceBytes = getRetainedArrowArrayBufferBytes(table);
  expect(getRetainedArrowArrayBufferBytes(table, prepared)).toBe(
    sourceBytes + RETAINED_TIME_SPAN_BYTES
  );

  const duration = prepared.timeSpanColumns!['duration'];
  const alias = {...duration, chunks: [duration.chunks[0].subarray(2)]};
  expect(
    getRetainedArrowArrayBufferBytes(table, {
      ...prepared,
      timeSpanColumns: {...prepared.timeSpanColumns, alias}
    })
  ).toBe(sourceBytes + RETAINED_TIME_SPAN_BYTES);
});

test.each(['memory-budget', 'unsupported-layout'] as const)(
  'Arrow streaming rejects time spans before publication (%s)',
  async failure => {
    const table = makeTimeSpanTable();
    const sourceBytes = getRetainedArrowArrayBufferBytes(table);
    // Admit the original Arrow batch while leaving one byte too little for the time span buffers.
    const memoryBudgetBytes =
      failure === 'memory-budget' ? sourceBytes + RETAINED_TIME_SPAN_BYTES - 1 : 1024;
    const device = new NullDevice({});
    const session = new KeplerComputeSession({device, memoryBudgetBytes});
    const publisher = new KeplerArrowStreamPublisher({
      session,
      id: 'stream',
      normalization: NORMALIZATION,
      maximumQueuedBytes: 1024,
      maximumQueuedBatches: 1,
      maximumBatchRows: 2,
      dictionaryEvolution: 'fixed'
    });
    const createBuffer = vi.spyOn(device, 'createBuffer');
    try {
      const pending = publisher.enqueue(table.batches[0]);
      expect(session.registry.memoryUsage.totalBytes).toBe(sourceBytes);
      if (failure === 'memory-budget') {
        await expect(pending).rejects.toMatchObject({name: 'KeplerAllocationError', reason: failure});
      } else {
        await expect(pending).rejects.toThrow(UNSUPPORTED_COLUMNS);
      }
      expect(publisher.state).toBe('failed');
      expect(publisher.snapshot).toBeUndefined();
      expect(session.registry.getDataset('stream')).toBeUndefined();
      expect(session.registry.memoryUsage.totalBytes).toBe(0);
      expect(createBuffer).not.toHaveBeenCalled();
    } finally {
      createBuffer.mockRestore();
      await publisher.dispose(Promise.resolve());
      await session.destroy(Promise.resolve());
      device.destroy();
    }
  }
);
