// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as arrow from 'apache-arrow';

// Expected logical rows, independent of the dictionary codes, half bits and list parent bitmap.
export const EXPECTED_NUMERIC_ROWS = [
  {
    amount: [0, null, null, -12],
    half: [-0, 2 ** -24, null, -3.25],
    position: [[1, 2, 3], null, [0, null, -2], [-1, 4, 9]],
    time: [-9007199254740993n, null, -9007199254740992n, 1n]
  },
  {
    amount: [7, 0, null],
    half: [0, Infinity, NaN],
    position: [
      [2, 1, 0],
      [null, 3, 5],
      [0, 0, 0]
    ],
    time: [9007199254740993n, 9007199254740992n, null]
  }
] as const;

export function makeExtendedNumericSource(): arrow.Table {
  const dictionaryType = new arrow.Dictionary(new arrow.Int16(), new arrow.Int8(), 11);
  const halfType = new arrow.Float16();
  const listType = new arrow.FixedSizeList(
    3,
    new arrow.Field('component', halfType, true, new Map([['units', 'meters']]))
  );
  const timestampType = new arrow.TimestampNanosecond('UTC');
  const schema = new arrow.Schema([
    new arrow.Field('amount', dictionaryType, true),
    new arrow.Field('half', halfType, true),
    new arrow.Field('position', listType, true, new Map([['coordinates', 'xyz']])),
    new arrow.Field('time', timestampType, true)
  ]);
  const first = new arrow.RecordBatch(
    schema,
    arrow.makeData({
      type: new arrow.Struct(schema.fields),
      length: 5,
      children: [
        arrow.makeData({
          type: dictionaryType,
          data: Int8Array.of(0, 2, -1, 1, 0),
          nullBitmap: Uint8Array.of(0b11011),
          dictionary: arrow.vectorFromArray([-12, null, 0], dictionaryType.dictionary)
        }),
        arrow.makeData({
          type: halfType,
          data: Uint16Array.of(0x3c00, 0x8000, 0x0001, 0x3c00, 0xc280),
          nullBitmap: Uint8Array.of(0b10111)
        }),
        arrow.makeData({
          type: listType,
          child: arrow.vectorFromArray(
            [100, 101, 102, 1, 2, 3, 9, 8, 7, 0, null, -2, -1, 4, 9],
            halfType
          ).data[0],
          nullBitmap: Uint8Array.of(0b11011)
        }),
        arrow.makeData({
          type: timestampType,
          data: BigInt64Array.of(99n, -9007199254740993n, 123n, -9007199254740992n, 1n),
          nullBitmap: Uint8Array.of(0b11011)
        })
      ]
    })
  ).slice(1);
  const second = new arrow.RecordBatch(
    schema,
    arrow.makeData({
      type: new arrow.Struct(schema.fields),
      length: 3,
      children: [
        arrow.makeData({
          type: dictionaryType,
          data: Int8Array.of(1, 0, 2),
          dictionary: arrow.vectorFromArray([0, 7, null], dictionaryType.dictionary)
        }),
        arrow.makeData({type: halfType, data: Uint16Array.of(0, 0x7c00, 0x7e00)}),
        arrow.makeData({
          type: listType,
          child: arrow.vectorFromArray([2, 1, 0, null, 3, 5, 0, 0, 0], halfType).data[0]
        }),
        arrow.makeData({
          type: timestampType,
          data: BigInt64Array.of(9007199254740993n, 9007199254740992n, -1n),
          nullBitmap: Uint8Array.of(0b011)
        })
      ]
    })
  );
  return new arrow.Table(schema, [first, second]);
}

/** DataView independently encodes signed 64-bit ticks in little-endian byte order. */
export function encodeExpectedTimeWords(rows: readonly (bigint | null)[]): number[] {
  const bytes = new DataView(new ArrayBuffer(rows.length * 8));
  rows.forEach((ticks, row) => bytes.setBigInt64(row * 8, ticks ?? 0n, true));
  return Array.from({length: rows.length * 2}, (_, word) => bytes.getUint32(word * 4, true));
}

export function getExpectedVectorValidity(
  rows: readonly (readonly (number | null)[] | null)[]
): number[] {
  return rows.map(row => Number(row !== null && row.every(value => value !== null)));
}

/** Both representations select the second width-two row of the same padded child buffer. */
export function makeOffsetNumericLists(
  childType: arrow.Int16 | arrow.Int32
): readonly [arrow.Table, arrow.Table] {
  const type = new arrow.FixedSizeList(2, new arrow.Field('component', childType));
  const child = arrow.makeData({
    type: childType,
    length: 4,
    data: childType.ArrayType.of(10, 11, 20, 21, 90, 91, 92, 93)
  });
  const sliced = new arrow.Vector([arrow.makeData({type, child})]).slice(1);
  const offset = new arrow.Vector([arrow.makeData({type, child, offset: 1, length: 1})]);
  return [new arrow.Table({position: sliced}), new arrow.Table({position: offset})];
}
