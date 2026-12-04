// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {GPUData, GPUVector} from '@luma.gl/graph/gpu-data';
import * as arrow from 'apache-arrow';

export const SPAN_NORMALIZATION = {extendedTemporalTypes: true};

export const SPAN_LAYOUTS = {
  duration: {kind: 'duration', format: 'uint32x2', unit: 'nanosecond'},
  calendar: {kind: 'year-month', format: 'sint32', unit: 'month'},
  dayTime: {kind: 'day-time', format: 'sint32x2', units: ['day', 'millisecond']}
} as const;

type SpanName = keyof typeof SPAN_LAYOUTS;
type SpanValue = bigint | number | readonly [number, number] | null;

export const SPAN_NAMES = Object.keys(SPAN_LAYOUTS) as SpanName[];
export const SPAN_ROWS: Record<SpanName, readonly (readonly SpanValue[])[]> = {
  duration: [[-9007199254740993n, null, 0n], [], [9223372036854775807n, -9223372036854775808n]],
  calendar: [[-13, 0, null], [], [16777217, -2147483648]],
  dayTime: [
    [null, [-1, 500], [2, -5]],
    [],
    [
      [0, 0],
      [-3, -2147483648]
    ]
  ]
};

export function makeSpanResidencyFixture(includeTimestamp = true): arrow.Table {
  const duration = new arrow.DurationNanosecond();
  const calendar = new arrow.IntervalYearMonth();
  const dayTime = new arrow.IntervalDayTime();
  const scalar = new arrow.Int32();
  const timestamp = new arrow.TimestampNanosecond('UTC');
  const first = new arrow.RecordBatch({
    duration: arrow.makeData({
      type: duration,
      data: BigInt64Array.of(91n, -9007199254740993n, 789n, 0n, 92n),
      nullBitmap: Uint8Array.of(0b11011)
    }),
    value: arrow.makeData({type: scalar, data: Int32Array.of(88, 11, 12, 13, 99)}),
    calendar: arrow.makeData({
      type: calendar,
      data: Int32Array.of(93, -13, 0, 77, 94),
      nullBitmap: Uint8Array.of(0b10111)
    }),
    dayTime: arrow.makeData({
      type: dayTime,
      data: Int32Array.of(7, 8, 9, 10, -1, 500, 2, -5, 11, 12),
      nullBitmap: Uint8Array.of(0b11101)
    }),
    ...(includeTimestamp
      ? {
          timestamp: arrow.makeData({
            type: timestamp,
            data: BigInt64Array.of(99n, -7n, 0n, 8n, 100n)
          })
        }
      : {})
  }).slice(1, 4);
  const second = new arrow.RecordBatch({
    duration: arrow.makeData({
      type: duration,
      data: BigInt64Array.of(95n, 96n, 9223372036854775807n, -9223372036854775808n)
    }),
    value: arrow.makeData({type: scalar, data: Int32Array.of(101, 102, -21, 22)}),
    calendar: arrow.makeData({type: calendar, data: Int32Array.of(97, 98, 16777217, -2147483648)}),
    dayTime: arrow.makeData({
      type: dayTime,
      data: Int32Array.of(13, 14, 15, 16, 0, 0, -3, -2147483648)
    }),
    ...(includeTimestamp
      ? {
          timestamp: arrow.makeData({type: timestamp, data: BigInt64Array.of(101n, 102n, 9n, -10n)})
        }
      : {})
  }).slice(2);
  return new arrow.Table(first.schema, [
    first,
    new arrow.RecordBatch(first.schema, undefined),
    second
  ]);
}

/** Byte-level CPU reference for hand-specified rows, independent of the normalization packer. */
export function encodeSpanRows(name: SpanName, batchIndex: number) {
  const rows = SPAN_ROWS[name][batchIndex];
  const rowByteLength = name === 'calendar' ? 4 : 8;
  const bytes = new DataView(new ArrayBuffer(rows.length * rowByteLength));
  rows.forEach((row, rowIndex) => {
    const byteOffset = rowIndex * rowByteLength;
    if (typeof row === 'bigint') bytes.setBigInt64(byteOffset, row, true);
    else if (typeof row === 'number') bytes.setInt32(byteOffset, row, true);
    else if (row) {
      bytes.setInt32(byteOffset, row[0], true);
      bytes.setInt32(byteOffset + 4, row[1], true);
    }
  });
  return {
    words: new Uint32Array(bytes.buffer),
    validity: Uint32Array.from(rows, row => (row === null ? 0 : 1))
  };
}

/** Stand-in producer with dedicated scalar buffers and a nonzero byte offset in each chunk. */
export function makeSpanScalarOutputs(device: Device, chunks = [[11, 12, 13], [], [-21, 22]]) {
  const createVector = <Format extends 'sint32' | 'uint32'>(name: string, format: Format) =>
    new GPUVector<Format>({
      name,
      format,
      type: 'data',
      ownsData: true,
      data: chunks.map(
        values =>
          new GPUData<Format>({
            buffer: device.createBuffer({
              data: Int32Array.of(
                999,
                ...values.map(value => (format === 'sint32' ? value : 1)),
                999
              ),
              usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
            }),
            format,
            length: values.length,
            byteOffset: 4,
            ownsBuffer: true
          })
      )
    });
  const value = createVector('value', 'sint32');
  const validity = createVector('value-validity', 'uint32');
  return {
    columns: {value},
    validity: {value: validity},
    destroy() {
      value.destroy();
      validity.destroy();
    }
  };
}
