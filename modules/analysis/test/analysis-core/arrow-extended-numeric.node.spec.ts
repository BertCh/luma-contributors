// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getArrowVectorBufferSource} from '@luma.gl/graph/arrow/adapters';
import * as arrow from 'apache-arrow';
import {expect, it} from 'vitest';
import {
  prepareArrowBatchesForGPUAnalytics,
  prepareArrowMeasureColumnsForGPUAnalytics,
  prepareArrowTableForGPUAnalytics
} from '../../src/analysis-core/graph-support/arrow-analytics-normalization';
import {
  encodeExpectedTimeWords,
  EXPECTED_NUMERIC_ROWS,
  makeExtendedNumericSource,
  makeOffsetNumericLists
} from './arrow-extended-numeric-oracle';

const EXTENDED = {extendedNumericTypes: true};

it('decodes sliced and batch-local physical values, preserving both levels of list nulls', () => {
  const result = prepareArrowTableForGPUAnalytics(makeExtendedNumericSource(), EXTENDED);
  expect(result.sourceRowCount).toBe(7);
  expect(result.sourceBatches).toEqual([
    {sourceBatchIndex: 0, sourceRowIndexOffset: 0, sourceRowCount: 4},
    {sourceBatchIndex: 1, sourceRowIndexOffset: 4, sourceRowCount: 3}
  ]);
  expect(result.conversions.map(({targetType}) => targetType)).toEqual([
    'Int32',
    'Float32',
    String(new arrow.FixedSizeList(3, new arrow.Field('component', new arrow.Float32())))
  ]);
  expect(Object.keys(result.dictionaries)).toEqual([]);
  const positionField = result.table.schema.fields[2];
  expect(positionField.metadata.get('coordinates')).toBe('xyz');
  expect(positionField.type.children?.[0].metadata.get('units')).toBe('meters');
  for (const [index, expected] of EXPECTED_NUMERIC_ROWS.entries()) {
    const batch = result.table.batches[index];
    expect(Array.from(batch.getChild('amount')!)).toEqual(expected.amount);
    expect(Array.from(batch.getChild('half')!)).toEqual(expected.half);
    expect(
      Array.from(batch.getChild('position')!, (row: arrow.Vector | null) =>
        row === null ? null : Array.from(row)
      )
    ).toEqual(expected.position);
    expect(Array.from(result.timeColumns['time'].chunks[index])).toEqual(
      encodeExpectedTimeWords(expected.time)
    );
    expect(Array.from(result.timeColumns['time'].validity[index])).toEqual(
      expected.time.map(value => Number(value !== null))
    );
  }
  expect(result.timeColumns['time']).toMatchObject({unit: 'nanosecond', timeZone: 'UTC'});
});

it('keeps raw tick units and signs for every existing Date and Timestamp route', () => {
  const ticks = BigInt64Array.of(-9223372036854775808n, 9223372036854775807n, -1n);
  const nullBitmap = Uint8Array.of(0b011);
  for (const [data, unit] of [
    [arrow.makeData({type: new arrow.TimestampSecond(), data: ticks, nullBitmap}), 'second'],
    [
      arrow.makeData({type: new arrow.TimestampMillisecond(), data: ticks, nullBitmap}),
      'millisecond'
    ],
    [
      arrow.makeData({type: new arrow.TimestampMicrosecond(), data: ticks, nullBitmap}),
      'microsecond'
    ],
    [
      arrow.makeData({type: new arrow.TimestampNanosecond(), data: ticks, nullBitmap}),
      'nanosecond'
    ],
    [arrow.makeData({type: new arrow.DateMillisecond(), data: ticks, nullBitmap}), 'millisecond']
  ] as const) {
    const time = new arrow.Vector<arrow.DataType>([data]);
    const result = prepareArrowTableForGPUAnalytics(new arrow.Table({time}));
    expect(result.sourceRowCount).toBe(3);
    expect(result.timeColumns['time'].unit).toBe(unit);
    expect(Array.from(result.timeColumns['time'].chunks[0])).toEqual(
      encodeExpectedTimeWords([ticks[0], ticks[1], null])
    );
    expect(Array.from(result.timeColumns['time'].validity[0])).toEqual([1, 1, 0]);
  }
  const date = new arrow.Vector([
    arrow.makeData({
      type: new arrow.DateDay(),
      data: Int32Array.of(99, -2, 999, 2),
      nullBitmap: Uint8Array.of(0b1011)
    })
  ]).slice(1);
  const result = prepareArrowTableForGPUAnalytics(new arrow.Table({date}));
  expect(result.timeColumns['date'].unit).toBe('millisecond');
  expect(Array.from(result.timeColumns['date'].chunks[0])).toEqual(
    encodeExpectedTimeWords([-172800000n, null, 172800000n])
  );
});

it('requires opt-in and captures it for per-batch preparation', () => {
  const source = makeExtendedNumericSource();
  expect(() => prepareArrowTableForGPUAnalytics(source, {columns: ['amount']})).toThrow(
    'Category column "amount" requires UTF-8 labels'
  );
  expect(() => prepareArrowTableForGPUAnalytics(source, {columns: ['position']})).toThrow(
    'Unsupported analytics type'
  );
  expect(() =>
    prepareArrowBatchesForGPUAnalytics(source, {extendedNumericTypes: 'true' as never})
  ).toThrow(/^prepareArrowTableForGPUAnalytics.*extendedNumericTypes must be a boolean/);
  const options = {...EXTENDED};
  const prepared = prepareArrowBatchesForGPUAnalytics(source, options);
  options.extendedNumericTypes = false;
  const batches = Array.from(prepared);
  expect(batches.map(batch => batch.sourceBatches[0].sourceRowIndexOffset)).toEqual([0, 4]);
  expect(batches.map(batch => Array.from(batch.table.getChild('amount')!))).toEqual(
    EXPECTED_NUMERIC_ROWS.map(batch => batch.amount)
  );
});

it('applies the same precision budget to decoded values and live vector components', () => {
  const float64 = new arrow.Float64();
  const dictionaryType = new arrow.Dictionary(float64, new arrow.Uint8(), 12);
  const amount = arrow.makeVector(
    arrow.makeData({
      type: dictionaryType,
      data: Uint8Array.of(0, 1),
      dictionary: arrow.vectorFromArray([16777217, null, 1e300], float64)
    })
  );
  const position = arrow.makeVector(
    arrow.makeData({
      type: new arrow.FixedSizeList(2, new arrow.Field('component', float64)),
      child: arrow.makeVector(Float64Array.of(16777217, -2, 1e300, -1e300)).data[0],
      nullBitmap: Uint8Array.of(1)
    })
  );
  const source = new arrow.Table({amount, position});
  for (const name of ['amount', 'position']) {
    expect(() => prepareArrowTableForGPUAnalytics(source, {...EXTENDED, columns: [name]})).toThrow(
      new RegExp(`^prepareArrowTableForGPUAnalytics.*${name}.*explicit precision policy in float64`)
    );
    expect(() =>
      prepareArrowTableForGPUAnalytics(source, {
        ...EXTENDED,
        columns: [name],
        float64: {mode: 'exact'}
      })
    ).toThrow(`Float64 column "${name}" exceeds its precision policy`);
  }
  const rounding = {
    ...EXTENDED,
    float64: {mode: 'round', maximumAbsoluteError: 1, maximumRelativeError: 0} as const
  };
  const result = prepareArrowTableForGPUAnalytics(source, rounding);
  expect(result.conversions.map(conversion => conversion.maximumAbsoluteError)).toEqual([1, 1]);
  expect(result.conversions.map(conversion => conversion.maximumRelativeError)).toEqual([
    1 / 16777217,
    1 / 16777217
  ]);
  const values = prepareArrowMeasureColumnsForGPUAnalytics(source, ['amount'], rounding)['amount'];
  expect(Array.from(values.chunks[0])).toEqual([16777216, NaN]);
  expect(Array.from(values.validity[0])).toEqual([1, 0]);
  expect(Array.from(result.table.getChild('position')!.get(0))).toEqual([16777216, -2]);
  expect(result.table.getChild('position')!.get(1)).toBeNull();
});

it('checks a decoded integer against its original bits before rounding', () => {
  const count = arrow.makeVector(
    arrow.makeData({
      type: new arrow.Dictionary(new arrow.Uint64(), new arrow.Uint8(), 15),
      data: Uint8Array.of(0),
      dictionary: arrow.makeVector(BigUint64Array.of(9007199254740993n))
    })
  );
  const source = new arrow.Table({count});
  expect(() =>
    prepareArrowTableForGPUAnalytics(source, {...EXTENDED, float64: {mode: 'exact'}})
  ).toThrow('Uint64 column "count" exceeds its precision policy');
  const result = prepareArrowTableForGPUAnalytics(source, {
    ...EXTENDED,
    float64: {mode: 'round', maximumAbsoluteError: 1, maximumRelativeError: 0}
  });
  expect(result.table.getChild('count')!.get(0)).toBe(9007199254740992);
  expect(result.conversions[0].maximumAbsoluteError).toBe(1);
});

it('decodes unsigned dictionary children and flags a null value on a valid index', () => {
  const dictionaryType = new arrow.Dictionary(new arrow.Uint32(), new arrow.Uint8(), 13);
  const child = arrow.makeData({
    type: dictionaryType,
    data: Uint8Array.of(0, 1, 0, 2),
    dictionary: arrow.vectorFromArray([4294967295, null, 3], dictionaryType.dictionary)
  });
  const source = new arrow.Table({
    vector: arrow.makeVector(
      arrow.makeData({
        type: new arrow.FixedSizeList(4, new arrow.Field('component', dictionaryType, false)),
        child
      })
    )
  });
  const column = prepareArrowTableForGPUAnalytics(source, EXTENDED).table.getChild('vector')!;
  expect(column.type.children?.[0]).toMatchObject({type: new arrow.Uint32(), nullable: true});
  expect(Array.from(column.get(0))).toEqual([4294967295, null, 4294967295, 3]);
});

it('borrows portable lists and converts both child layouts to the selected row', () => {
  for (const childType of [new arrow.Int32(), new arrow.Int16()]) {
    const [sliced, offset] = makeOffsetNumericLists(childType);
    for (const source of [sliced, offset]) {
      const prepared = prepareArrowTableForGPUAnalytics(source, EXTENDED).table.getChild(
        'position'
      )!;
      if (childType.bitWidth === 32) {
        const original = source.getChild('position')!;
        expect(prepared.data[0]).toBe(original.data[0]);
        expect([...getArrowVectorBufferSource(original)]).toEqual([20, 21]);
      } else {
        expect(Array.from(prepared.get(0))).toEqual([20, 21]);
      }
      expect([...getArrowVectorBufferSource(prepared)]).toEqual([20, 21]);
    }
  }
});

it('uses a stable nullable schema for decoded scalars and list children', () => {
  const dictionaryType = new arrow.Dictionary(new arrow.Int32(), new arrow.Int8(), 16);
  const dictionary = arrow.vectorFromArray([7, null], dictionaryType.dictionary);
  const listType = new arrow.FixedSizeList(2, new arrow.Field('component', dictionaryType, false));
  const schema = new arrow.Schema([
    new arrow.Field('amount', dictionaryType, false),
    new arrow.Field('position', listType, false)
  ]);
  const source = new arrow.Table(
    schema,
    [0, 1].map(index => {
      const amount = arrow.makeData({type: dictionaryType, data: Int8Array.of(index), dictionary});
      const child = arrow.makeData({
        type: dictionaryType,
        data: Int8Array.of(index, 0),
        dictionary
      });
      const position = arrow.makeData({type: listType, child});
      return new arrow.RecordBatch(
        schema,
        arrow.makeData({type: new arrow.Struct(schema.fields), children: [amount, position]})
      );
    })
  );
  const combined = prepareArrowTableForGPUAnalytics(source, EXTENDED).table;
  const batches = Array.from(prepareArrowBatchesForGPUAnalytics(source, EXTENDED));
  for (const {table} of batches) {
    expect(table.schema.fields.map(field => field.nullable)).toEqual([true, false]);
    expect(table.schema.fields[1].type.children?.[0].nullable).toBe(true);
  }
  const reassembled = new arrow.Table(
    combined.schema,
    batches.flatMap(({table}) => table.batches)
  );
  expect(Array.from(reassembled.getChild('amount')!)).toEqual([7, null]);
  expect(Array.from(reassembled.getChild('position')!, row => Array.from(row))).toEqual([
    [7, 7],
    [null, 7]
  ]);
});

it('checks 64-bit dictionary indices before converting them to lookup positions', () => {
  // Arrow's IPC decoder permits 64-bit indices even though the JS type declaration omits them.
  const dictionary = arrow.makeVector(Int32Array.of(42));
  const makeSource = (index: bigint, signed = true) => {
    const indexType = new arrow.Int(signed, 64) as unknown as arrow.Int32;
    const type = new arrow.Dictionary(new arrow.Int32(), indexType, 17);
    const IndexArray = signed ? BigInt64Array : BigUint64Array;
    const data = new Uint8Array(IndexArray.of(index).buffer);
    const amount = arrow.makeVector(arrow.makeData({type, data, dictionary}));
    expect(amount.data[0].values).toBeInstanceOf(IndexArray);
    return new arrow.Table({amount});
  };
  for (const signed of [true, false]) {
    const valid = prepareArrowTableForGPUAnalytics(makeSource(0n, signed), EXTENDED);
    expect(Array.from(valid.table.getChild('amount')!)).toEqual([42]);
  }
  for (const invalid of [-1n, 1n, 9007199254740993n]) {
    const source = makeSource(invalid);
    expect(() => prepareArrowTableForGPUAnalytics(source, EXTENDED)).toThrow(
      `dictionary index at row 0 must be in [0, 1); received ${invalid}`
    );
  }
});

it('rejects combined child offsets that would wrap before touching batch payloads', () => {
  // Synthetic length metadata only. Each referenced batch advertises 2^28 rows and owns no values.
  const rowsPerBatch = 2 ** 28;
  const componentType = new arrow.Int32();
  const type = new arrow.FixedSizeList(4, new arrow.Field('component', componentType));
  const schema = new arrow.Schema([new arrow.Field('position', type)]);
  const position = arrow.makeData({
    type,
    length: rowsPerBatch,
    child: arrow.makeData({type: componentType})
  });
  const batch = new arrow.RecordBatch(
    schema,
    arrow.makeData({type: new arrow.Struct(schema.fields), children: [position]})
  );
  const source = new arrow.Table(schema, [batch, batch, batch, batch]);
  expect(source.numRows).toBe(1073741824);
  expect(() => prepareArrowTableForGPUAnalytics(source, EXTENDED)).toThrow(
    /position.*combined components received 4294967296.*maximum 4294967295.*prepareArrowBatchesForGPUAnalytics/
  );
  expect(() => prepareArrowTableForGPUAnalytics(source, {...EXTENDED, columns: []})).not.toThrow();
});

it('rejects live rows missing logical slots, physical slots or Decimal words', () => {
  for (const child of [
    arrow.makeData({type: new arrow.Int32(), length: 1, data: Int32Array.of(42)}),
    arrow.makeData({type: new arrow.Int32(), length: 2, data: Int32Array.of(42)}),
    arrow.makeData({type: new arrow.Int16(), length: 2, data: Int16Array.of(42)}),
    arrow.makeData({type: new arrow.Decimal(0, 38, 128), length: 2, data: new Uint32Array(7)})
  ]) {
    const type = new arrow.FixedSizeList(2, new arrow.Field('component', child.type));
    const position = arrow.makeVector(arrow.makeData({type, child, length: 1}));
    expect(() =>
      prepareArrowTableForGPUAnalytics(new arrow.Table({position}), {
        ...EXTENDED,
        float64: {mode: 'exact'}
      })
    ).toThrow(
      /^prepareArrowTableForGPUAnalytics.*position.*row 0 requiring 2 components.*1 available/
    );
  }
  const componentType = new arrow.Int16();
  const child = arrow.makeData({type: componentType, length: 4, data: Int16Array.of(10, 11, 20)});
  const type = new arrow.FixedSizeList(2, new arrow.Field('component', componentType));
  const offsetPosition = arrow.makeVector(arrow.makeData({type, child, offset: 1, length: 1}));
  expect(() =>
    prepareArrowTableForGPUAnalytics(new arrow.Table({position: offsetPosition}), EXTENDED)
  ).toThrow(/position.*row 0 requiring 2 components.*1 available/);
});

it('rejects unsupported widths and child types and invalid small indices', () => {
  for (const width of [1, 5]) {
    const position = arrow.vectorFromArray(
      [new Array(width).fill(0)],
      new arrow.FixedSizeList(width, new arrow.Field('component', new arrow.Int16()))
    );
    expect(() => prepareArrowTableForGPUAnalytics(new arrow.Table({position}), EXTENDED)).toThrow(
      new RegExp(
        `^prepareArrowTableForGPUAnalytics.*position.*listSize received ${width}.*2 through 4`
      )
    );
  }
  const position = arrow.vectorFromArray(
    [['north', 'south']],
    new arrow.FixedSizeList(2, new arrow.Field('component', new arrow.Utf8()))
  );
  expect(() => prepareArrowTableForGPUAnalytics(new arrow.Table({position}), EXTENDED)).toThrow(
    /^prepareArrowTableForGPUAnalytics.*position.*components.*numeric type.*Utf8/
  );
  const amount = arrow.makeVector(
    arrow.makeData({
      type: new arrow.Dictionary(new arrow.Int32(), new arrow.Int8(), 14),
      data: Int8Array.of(1),
      dictionary: arrow.makeVector(Int32Array.of(77))
    })
  );
  expect(() => prepareArrowTableForGPUAnalytics(new arrow.Table({amount}), EXTENDED)).toThrow(
    /^prepareArrowTableForGPUAnalytics.*amount.*dictionary index at row 0.*\[0, 1\).*received 1/
  );
});
