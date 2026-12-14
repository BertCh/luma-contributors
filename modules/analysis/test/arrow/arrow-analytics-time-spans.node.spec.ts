// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {runInNewContext} from 'node:vm';
import {getArrowVectorBufferSource} from '@luma.gl/graph/arrow/adapters';
import * as arrow from 'apache-arrow';
import {expect, it, vi} from 'vitest';
import {
  prepareArrowBatchesForGPUAnalytics,
  prepareArrowTableForGPUAnalytics
} from '../../src/analysis-core/graph-support/arrow-analytics-normalization';
import {makeGPUTimeSpanVectorFromPreparedArrowColumn} from '../../src/analysis-core/graph-support/arrow-analytics-time-upload';
import {createNullWebGPUDevice} from '../../src/testing/gpu-contributor-test-utils';
import {
  encodeExpectedTimeWords,
  EXPECTED_NUMERIC_ROWS,
  makeExtendedNumericSource
} from '../analysis-core/arrow-extended-numeric-oracle';
import {
  encodeExpectedTimeSpanRows,
  EXPECTED_TIME_SPAN_NAMES,
  makeArrowTimeSpansFixture,
  readArrowTimeSpanRows
} from './arrow-analytics-time-spans-oracle';

const EXTENDED = {extendedTemporalTypes: true};

it('preserves exact duration ticks and independently signed intervals across nullable slices', () => {
  const source = makeArrowTimeSpansFixture();
  const prepared = prepareArrowTableForGPUAnalytics(source, EXTENDED);
  const columns = prepared.timeSpanColumns!;
  expect(prepared.table.schema.fields).toEqual([]);
  expect(Object.keys(prepared.timeColumns)).toEqual([]);
  expect(prepared.conversions).toEqual([]);
  expect(prepared.sourceRowCount).toBe(7);
  expect(prepared.sourceBatches).toEqual([
    {sourceBatchIndex: 0, sourceRowIndexOffset: 0, sourceRowCount: 3},
    {sourceBatchIndex: 1, sourceRowIndexOffset: 3, sourceRowCount: 4}
  ]);
  expect(Object.keys(columns)).toEqual(EXPECTED_TIME_SPAN_NAMES);
  for (const unit of ['second', 'millisecond', 'microsecond', 'nanosecond'] as const) {
    expect(columns[`${unit}s`]).toMatchObject({kind: 'duration', unit, format: 'uint32x2'});
  }
  expect(columns['calendar']).toMatchObject({kind: 'year-month', unit: 'month', format: 'sint32'});
  expect(columns['dayTime']).toMatchObject({
    kind: 'day-time',
    units: ['day', 'millisecond'],
    format: 'sint32x2'
  });
  expect(columns['nanoseconds'].nullable).toBe(true);
  expect(columns['nanoseconds'].metadata.get('description')).toBe('elapsed duration');
  expect(columns['nanoseconds'].metadata).not.toBe(source.schema.fields[3].metadata);
  expect(source.batches.map(batch => batch.getChild('nanoseconds')!.data[0].offset)).toEqual([
    1, 2
  ]);

  // Check Arrow's logical decoding before using it as the oracle for each physical layout.
  expect(readArrowTimeSpanRows(source.batches[0], 'seconds')).toEqual([7n, 8n, null]);
  expect(readArrowTimeSpanRows(source.batches[0], 'milliseconds')).toEqual([null, 12n, 13n]);
  expect(readArrowTimeSpanRows(source.batches[0], 'microseconds')).toEqual([16777217n, -16n, 17n]);
  expect(readArrowTimeSpanRows(source.batches[0], 'nanoseconds')).toEqual([
    9007199254740993n,
    null,
    -9007199254740993n
  ]);
  expect(readArrowTimeSpanRows(source.batches[0], 'calendar')).toEqual([-13, 16777217, null]);
  expect(readArrowTimeSpanRows(source.batches[0], 'dayTime')).toEqual([
    null,
    [-16777217, 17],
    [9, -2147483648]
  ]);
  expect(columns['nanoseconds'].chunks[0]).toEqual(
    Uint32Array.of(1, 0x00200000, 0, 0, 0xffffffff, 0xffdfffff)
  );
  for (const [name, column] of Object.entries(columns)) {
    for (const [batchIndex, batch] of source.batches.entries()) {
      const expected = encodeExpectedTimeSpanRows(
        readArrowTimeSpanRows(batch, name),
        name === 'calendar' ? 1 : 2
      );
      expect(column.chunks[batchIndex], name).toEqual(expected.words);
      expect(column.validity[batchIndex], name).toEqual(expected.validity);
    }
  }
  // Owned words survive edits to the sliced Arrow physical storage.
  source.batches[0].getChild('nanoseconds')!.set(0, 42n);
  expect(columns['nanoseconds'].chunks[0][0]).toBe(1);
});

it('captures the opt-in and column selection before batch iteration', () => {
  const source = makeArrowTimeSpansFixture();
  const options = {...EXTENDED, columns: ['nanoseconds', 'calendar']};
  const batches = prepareArrowBatchesForGPUAnalytics(source, options);
  options.extendedTemporalTypes = false;
  options.columns.push('dayTime');
  const prepared = Array.from(batches);
  expect(prepared.map(batch => batch.sourceBatches[0].sourceRowIndexOffset)).toEqual([0, 3]);
  for (const [batchIndex, batch] of prepared.entries()) {
    expect(Object.keys(batch.timeSpanColumns!)).toEqual(['nanoseconds', 'calendar']);
    const expected = encodeExpectedTimeSpanRows(
      readArrowTimeSpanRows(source.batches[batchIndex], 'nanoseconds'),
      2
    );
    expect(batch.timeSpanColumns!['nanoseconds'].chunks).toEqual([expected.words]);
    expect(batch.timeSpanColumns!['nanoseconds'].validity).toEqual([expected.validity]);
  }
});

it('requires the opt-in and refuses unsupported units and absolute-time declarations', () => {
  const source = makeArrowTimeSpansFixture();
  expect(() => prepareArrowTableForGPUAnalytics(source, {columns: ['seconds']})).toThrow(
    'Unsupported analytics type Duration<SECOND> for "seconds"'
  );
  expect(() => prepareArrowTableForGPUAnalytics(source, {columns: ['calendar']})).toThrow(
    'Unsupported analytics type Interval<YEAR_MONTH> for "calendar"'
  );
  expect(() =>
    prepareArrowTableForGPUAnalytics(source, {extendedTemporalTypes: 'true' as never})
  ).toThrow(
    /^prepareArrowTableForGPUAnalytics extendedTemporalTypes must be a boolean; received true/
  );
  expect(() =>
    prepareArrowBatchesForGPUAnalytics(source, {extendedTemporalTypes: 'true' as never})
  ).toThrow(
    /^prepareArrowBatchesForGPUAnalytics extendedTemporalTypes must be a boolean; received true/
  );
  for (const name of ['seconds', 'calendar']) {
    expect(() =>
      prepareArrowTableForGPUAnalytics(source, {
        ...EXTENDED,
        columns: [name],
        timeColumns: {[name]: 'second'}
      })
    ).toThrow(`prepareArrowTableForGPUAnalytics timeColumns["${name}"] is for absolute time`);
  }
  const unsupported = new arrow.Table(
    new arrow.Schema([
      new arrow.Field('interval', new arrow.Interval(arrow.IntervalUnit.MONTH_DAY_NANO))
    ])
  );
  expect(() => prepareArrowTableForGPUAnalytics(unsupported, EXTENDED)).toThrow(
    /^prepareArrowTableForGPUAnalytics column "interval" interval unit received MONTH_DAY_NANO; expected YEAR_MONTH or DAY_TIME/
  );
  const unknownDuration = new arrow.Table(
    new arrow.Schema([new arrow.Field('duration', new arrow.Duration(99 as arrow.TimeUnit))])
  );
  expect(() => prepareArrowTableForGPUAnalytics(unknownDuration, EXTENDED)).toThrow(
    /^prepareArrowTableForGPUAnalytics column "duration" duration unit received 99; expected second, millisecond, microsecond or nanosecond/
  );
  expect(() =>
    prepareArrowTableForGPUAnalytics(unsupported, {...EXTENDED, columns: []})
  ).not.toThrow();
});

it('checks selected temporal layouts at iterator creation even with zero rows', () => {
  const emptyBatch = new arrow.RecordBatch({
    duration: arrow.makeData({type: new arrow.DurationSecond()}),
    interval: arrow.makeData({type: new arrow.Interval(arrow.IntervalUnit.MONTH_DAY_NANO)})
  });
  for (const batches of [[], [emptyBatch]]) {
    const source = new arrow.Table(emptyBatch.schema, batches);
    expect(() =>
      prepareArrowBatchesForGPUAnalytics(source, {...EXTENDED, columns: ['interval']})
    ).toThrow(
      'prepareArrowBatchesForGPUAnalytics column "interval" interval unit received MONTH_DAY_NANO; expected YEAR_MONTH or DAY_TIME'
    );
    expect(() =>
      prepareArrowBatchesForGPUAnalytics(source, {
        ...EXTENDED,
        columns: ['duration'],
        timeColumns: {duration: 'second'}
      })
    ).toThrow('prepareArrowBatchesForGPUAnalytics timeColumns["duration"] is for absolute time');
    expect(() => prepareArrowBatchesForGPUAnalytics(source, {columns: ['duration']})).toThrow(
      'prepareArrowBatchesForGPUAnalytics Unsupported analytics type Duration<SECOND> for "duration"; extendedTemporalTypes must be true'
    );
    const valid = Array.from(
      prepareArrowBatchesForGPUAnalytics(source, {...EXTENDED, columns: ['duration']})
    );
    expect(valid.map(batch => batch.timeSpanColumns!['duration'].chunks[0].length)).toEqual(
      batches.map(() => 0)
    );
  }
});

it('refuses a validity bitmap outside Arrow JS signed index bounds', () => {
  const source = new arrow.Table(
    new arrow.RecordBatch({
      duration: arrow.makeData({
        type: new arrow.DurationSecond(),
        offset: 2 ** 31,
        data: BigInt64Array.of(7n, 0n),
        nullCount: 1,
        // The range must be rejected before touching the bitmap, so no huge backing store is needed.
        nullBitmap: Uint8Array.of(1)
      })
    })
  );
  const failure =
    'column "duration" batch 0 validity bitmap exclusive end (offset + row count) must be at most 2147483647';
  expect(() => prepareArrowTableForGPUAnalytics(source, EXTENDED)).toThrow(
    `prepareArrowTableForGPUAnalytics ${failure}`
  );
  expect(() => Array.from(prepareArrowBatchesForGPUAnalytics(source, EXTENDED))).toThrow(
    `prepareArrowBatchesForGPUAnalytics ${failure}`
  );
});

it('accepts foreign typed-array brands for preparation and upload', () => {
  const intervalValues = runInNewContext('Int32Array.of(-1, 2)') as Int32Array;
  const durationValues = runInNewContext('BigInt64Array.of(-9007199254740993n)') as BigInt64Array;
  const interval = Object.assign(
    arrow.makeData({type: new arrow.IntervalDayTime(), data: Int32Array.of(0, 0)}),
    {values: intervalValues}
  );
  const duration = Object.assign(
    arrow.makeData({type: new arrow.DurationNanosecond(), data: BigInt64Array.of(0n)}),
    {values: durationValues}
  );
  const source = new arrow.Table(new arrow.RecordBatch({interval, duration}));
  const columns = prepareArrowTableForGPUAnalytics(source, EXTENDED).timeSpanColumns!;
  expect(columns['interval'].chunks[0]).toEqual(Uint32Array.of(0xffffffff, 2));
  expect(columns['duration'].chunks[0]).toEqual(Uint32Array.of(0xffffffff, 0xffdfffff));

  const foreign = runInNewContext(
    '({chunks: [Uint32Array.of(0xffffffff, 2)], validity: [Uint32Array.of(1)]})'
  ) as {
    chunks: Uint32Array[];
    validity: Uint32Array[];
  };
  const device = createNullWebGPUDevice();
  try {
    const upload = makeGPUTimeSpanVectorFromPreparedArrowColumn(device, {
      ...columns['interval'],
      ...foreign
    });
    try {
      expect(upload.values.format).toBe('sint32x2');
      expect(upload.values.length).toBe(1);
      expect(upload.validity.length).toBe(1);
    } finally {
      upload.destroy();
    }
  } finally {
    device.destroy();
  }
});

it('allows null rows with no backing values and refuses missing words for live rows', () => {
  const type = new arrow.IntervalDayTime();
  const source = (nullBitmap: number) =>
    new arrow.Table(
      new arrow.RecordBatch({
        interval: arrow.makeData({
          type,
          length: 2,
          data: Int32Array.of(-2, 3),
          nullBitmap: Uint8Array.of(nullBitmap)
        })
      })
    );
  const prepared = prepareArrowTableForGPUAnalytics(source(0b01), EXTENDED).timeSpanColumns![
    'interval'
  ];
  expect(prepared.chunks[0]).toEqual(Uint32Array.of(0xfffffffe, 3, 0, 0));
  expect(prepared.validity[0]).toEqual(Uint32Array.of(1, 0));
  expect(() => prepareArrowTableForGPUAnalytics(source(0b11), EXTENDED)).toThrow(
    /^prepareArrowTableForGPUAnalytics column "interval" batch 0 values require 4 components for valid row 1; received 2/
  );
  const wrongType = Object.assign(arrow.makeData({type, data: Int32Array.of(-1, 2)}), {
    values: Uint32Array.of(0xffffffff, 2)
  });
  expect(() =>
    prepareArrowTableForGPUAnalytics(
      new arrow.Table(new arrow.RecordBatch({interval: wrongType})),
      EXTENDED
    )
  ).toThrow(
    /^prepareArrowTableForGPUAnalytics column "interval" batch 0 values must use Int32Array/
  );
});

it('keeps existing Date, Timestamp, dictionary and vector bytes with the option enabled', () => {
  const source = makeExtendedNumericSource();
  const spans = makeArrowTimeSpansFixture();
  const mixed = source.assign(spans);
  const legacy = prepareArrowTableForGPUAnalytics(mixed, {
    columns: source.schema.fields.map(field => field.name),
    extendedNumericTypes: true
  });
  const extended = prepareArrowTableForGPUAnalytics(mixed, {
    ...EXTENDED,
    extendedNumericTypes: true
  });
  expect(legacy).not.toHaveProperty('timeSpanColumns');
  expect(extended.sourceRowCount).toBe(legacy.sourceRowCount);
  expect(extended.timeColumns).toEqual(legacy.timeColumns);
  expect(extended.conversions).toEqual(legacy.conversions);
  const physicalBytes = (values: ArrayBufferView) =>
    new Uint8Array(values.buffer, values.byteOffset, values.byteLength);
  for (const name of ['amount', 'half', 'position']) {
    const before = legacy.table.getChild(name)!;
    const after = extended.table.getChild(name)!;
    expect(physicalBytes(getArrowVectorBufferSource(after))).toEqual(
      physicalBytes(getArrowVectorBufferSource(before))
    );
    expect(after.data.map(data => data.nullBitmap)).toEqual(
      before.data.map(data => data.nullBitmap)
    );
    expect(after.data.map(data => data.children.map(child => child.nullBitmap))).toEqual(
      before.data.map(data => data.children.map(child => child.nullBitmap))
    );
  }
  const enabled = prepareArrowTableForGPUAnalytics(source, {
    ...EXTENDED,
    extendedNumericTypes: true
  });
  const time = enabled.timeColumns['time'];
  expect(time).toMatchObject({unit: 'nanosecond', timeZone: 'UTC'});
  for (const [batchIndex, expected] of EXPECTED_NUMERIC_ROWS.entries()) {
    const batch = enabled.table.batches[batchIndex];
    expect(Array.from(batch.getChild('amount')!)).toEqual(expected.amount);
    expect(Array.from(batch.getChild('half')!)).toEqual(expected.half);
    expect(
      Array.from(batch.getChild('position')!, (row: arrow.Vector | null) =>
        row === null ? null : Array.from(row)
      )
    ).toEqual(expected.position);
    expect(Array.from(time.chunks[batchIndex])).toEqual(encodeExpectedTimeWords(expected.time));
    expect(Array.from(time.validity[batchIndex])).toEqual(
      expected.time.map(value => Number(value !== null))
    );
  }
  const date = new arrow.Table({
    date: arrow
      .makeVector({
        type: new arrow.DateDay(),
        data: Int32Array.of(10, -1, 2),
        nullBitmap: Uint8Array.of(0b011)
      })
      .slice(1)
  });
  const dates = prepareArrowTableForGPUAnalytics(date, EXTENDED).timeColumns;
  expect(dates).toEqual(prepareArrowTableForGPUAnalytics(date).timeColumns);
  expect(Array.from(dates['date'].chunks[0])).toEqual(encodeExpectedTimeWords([-86400000n, null]));
  expect(dates['date'].validity[0]).toEqual(Uint32Array.of(1, 0));
});

it('preflights malformed upload topology and binding budgets before allocating', () => {
  const source = makeArrowTimeSpansFixture();
  const columns = prepareArrowTableForGPUAnalytics(source, EXTENDED).timeSpanColumns!;
  const column = columns['dayTime'];
  const device = createNullWebGPUDevice();
  const createBuffer = vi.spyOn(device, 'createBuffer');
  try {
    for (const format of ['float32', 'uint32x2']) {
      expect(() =>
        makeGPUTimeSpanVectorFromPreparedArrowColumn(device, {...column, format} as never)
      ).toThrow(
        `makeGPUTimeSpanVectorFromPreparedArrowColumn column "dayTime" layout received kind day-time, format ${format}`
      );
    }
    for (const [name, metadata] of [
      ['dayTime', {units: ['millisecond', 'day']}],
      ['dayTime', {unit: 'second'}],
      ['calendar', {unit: 'day'}],
      ['nanoseconds', {unit: 'month'}],
      ['nanoseconds', {kind: 'timestamp'}]
    ] as const) {
      expect(() =>
        makeGPUTimeSpanVectorFromPreparedArrowColumn(device, {
          ...columns[name],
          ...metadata
        } as never)
      ).toThrow(`makeGPUTimeSpanVectorFromPreparedArrowColumn column "${name}" layout received`);
    }
    expect(() =>
      makeGPUTimeSpanVectorFromPreparedArrowColumn(device, {...column, validity: []})
    ).toThrow(
      'makeGPUTimeSpanVectorFromPreparedArrowColumn column "dayTime" chunks and validity must have the same batch count; received 2 and 0'
    );
    expect(() =>
      makeGPUTimeSpanVectorFromPreparedArrowColumn(device, {
        ...column,
        chunks: [column.chunks[0], Uint32Array.of(1)]
      })
    ).toThrow(
      'makeGPUTimeSpanVectorFromPreparedArrowColumn column "dayTime" chunks[1] and validity[1] must be Uint32Array with 2 value words per validity row'
    );
    Object.assign(device.limits, {maxStorageBufferBindingSize: 24});
    expect(() => makeGPUTimeSpanVectorFromPreparedArrowColumn(device, column)).toThrow(
      'makeGPUTimeSpanVectorFromPreparedArrowColumn column "dayTime" chunks[1] needs 32 bytes in one binding (limit 24); use smaller Arrow record batches'
    );
    Object.assign(device.limits, {maxStorageBufferBindingSize: 64, maxBufferSize: 24});
    expect(() => makeGPUTimeSpanVectorFromPreparedArrowColumn(device, column)).toThrow(
      'makeGPUTimeSpanVectorFromPreparedArrowColumn column "dayTime" chunks[1] byteLength (device maxBufferSize) must be at most 24'
    );
    expect(createBuffer).not.toHaveBeenCalled();
  } finally {
    createBuffer.mockRestore();
    device.destroy();
  }
});

it('releases buffers from earlier allocations when a later batch fails', () => {
  const source = makeArrowTimeSpansFixture();
  const column = prepareArrowTableForGPUAnalytics(source, EXTENDED).timeSpanColumns!['dayTime'];
  const device = createNullWebGPUDevice();
  const createBuffer = device.createBuffer.bind(device);
  const destroyed = vi.fn();
  let allocationCount = 0;
  const createTrackedBuffer = vi.spyOn(device, 'createBuffer').mockImplementation(props => {
    allocationCount++;
    if (allocationCount === 3) throw new Error('fixture allocation failure');
    const buffer = createBuffer(props);
    const destroy = buffer.destroy.bind(buffer);
    vi.spyOn(buffer, 'destroy').mockImplementation(() => {
      destroyed();
      destroy();
    });
    return buffer;
  });
  try {
    expect(() => makeGPUTimeSpanVectorFromPreparedArrowColumn(device, column)).toThrow(
      'fixture allocation failure'
    );
    expect(destroyed).toHaveBeenCalledTimes(2);
  } finally {
    createTrackedBuffer.mockRestore();
    device.destroy();
  }
});
