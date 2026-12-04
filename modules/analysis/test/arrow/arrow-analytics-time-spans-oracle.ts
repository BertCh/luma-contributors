// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as arrow from 'apache-arrow';

const DURATIONS = [
  ['seconds', new arrow.DurationSecond(), [7n, 8n, -9n], 0b10111, 10n],
  ['milliseconds', new arrow.DurationMillisecond(), [-11n, 12n, 13n], 0b11101, -14n],
  ['microseconds', new arrow.DurationMicrosecond(), [16777217n, -16n, 17n], 0b11111, 18n],
  [
    'nanoseconds',
    new arrow.DurationNanosecond(),
    [9007199254740993n, 24n, -9007199254740993n],
    0b11011,
    9007199254740992n
  ]
] as const;

export const EXPECTED_TIME_SPAN_NAMES = [
  'seconds',
  'milliseconds',
  'microseconds',
  'nanoseconds',
  'calendar',
  'dayTime'
] as const;

export function makeArrowTimeSpansFixture(): arrow.Table {
  const yearMonth = new arrow.IntervalYearMonth();
  const dayTime = new arrow.IntervalDayTime();
  const schema = new arrow.Schema([
    ...DURATIONS.map(
      ([name, type]) =>
        new arrow.Field(name, type, true, new Map([['description', 'elapsed duration']]))
    ),
    new arrow.Field('calendar', yearMonth, true),
    new arrow.Field('dayTime', dayTime, true)
  ]);
  const first = new arrow.RecordBatch(
    schema,
    arrow.makeData({
      type: new arrow.Struct(schema.fields),
      length: 5,
      children: [
        ...DURATIONS.map(([, type, ticks, validity]) =>
          arrow.makeData({
            type,
            data: BigInt64Array.of(99n, ...ticks, 101n),
            nullBitmap: Uint8Array.of(validity)
          })
        ),
        arrow.makeData({
          type: yearMonth,
          data: Int32Array.of(92, -13, 16777217, 211, 100),
          nullBitmap: Uint8Array.of(0b10111)
        }),
        arrow.makeData({
          type: dayTime,
          data: Int32Array.of(1, 2, 3, 4, -16777217, 17, 9, -2147483648, 5, 6),
          nullBitmap: Uint8Array.of(0b11101)
        })
      ]
    })
  ).slice(1, 4);
  const second = new arrow.RecordBatch(
    schema,
    arrow.makeData({
      type: new arrow.Struct(schema.fields),
      length: 6,
      children: [
        ...DURATIONS.map(([, type, , , firstVisibleTick]) =>
          arrow.makeData({
            type,
            data: BigInt64Array.of(
              41n,
              42n,
              firstVisibleTick,
              0n,
              -9223372036854775808n,
              9223372036854775807n
            )
          })
        ),
        arrow.makeData({
          type: yearMonth,
          data: Int32Array.of(81, 82, 25, 0, -2147483648, 2147483647)
        }),
        arrow.makeData({
          type: dayTime,
          data: Int32Array.of(4, 5, 6, 7, -8, 9, 0, 0, 19, -45, 2147483647, -16777217),
          nullBitmap: Uint8Array.of(0b101111)
        })
      ]
    })
  ).slice(2);
  return new arrow.Table(schema, [first, second]);
}

/** Arrow decodes year-month intervals as [years, months], unlike the physical total-month field. */
export function readArrowTimeSpanRows(batch: arrow.RecordBatch, name: string) {
  const vector = batch.getChild(name)!;
  return Array.from({length: vector.length}, (_, rowIndex) => {
    const value: bigint | Int32Array | null = vector.get(rowIndex);
    if (value === null || typeof value === 'bigint') return value;
    if (
      arrow.DataType.isInterval(vector.type) &&
      vector.type.unit === arrow.IntervalUnit.YEAR_MONTH
    ) {
      const [years, months] = value;
      return years * 12 + months;
    }
    return Array.from(value);
  });
}

/** Independently encode decoded Arrow rows into the documented little-endian GPU layout. */
export function encodeExpectedTimeSpanRows(
  rows: ReturnType<typeof readArrowTimeSpanRows>,
  width: number
) {
  const bytes = new DataView(new ArrayBuffer(rows.length * width * Uint32Array.BYTES_PER_ELEMENT));
  const validity = new Uint32Array(rows.length);
  rows.forEach((value, rowIndex) => {
    if (value === null) return;
    validity[rowIndex] = 1;
    const offset = rowIndex * width * Uint32Array.BYTES_PER_ELEMENT;
    if (typeof value === 'bigint') {
      bytes.setBigInt64(offset, value, true);
    } else if (typeof value === 'number') {
      bytes.setInt32(offset, value, true);
    } else {
      bytes.setInt32(offset, value[0], true);
      bytes.setInt32(offset + 4, value[1], true);
    }
  });
  return {words: new Uint32Array(bytes.buffer), validity};
}
