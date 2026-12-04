// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as arrow from 'apache-arrow';
import {describe, expect, it} from 'vitest';
import {computeTrajectorySplitOnCPU} from '../../../src/gpu-spatial-analysis/trajectory-cleaning/cpu-trajectory-split-operation';
import {
  prepareTrajectoryObservationsFromArrow,
  type GPUTrajectoryArrowObservationPreparation
} from '../../../src/gpu-spatial-analysis/trajectory-estimation/prepare-arrow-trajectory-observations';
import {
  decodePackedTicks,
  expectedPackedPositions,
  makeArrowTrackTable,
  makeTextTrackTable,
  makeThresholdTrackTable,
  MOVINGPANDAS_DECODED_DICTIONARY_ORDER,
  MOVINGPANDAS_UNICODE_ORDER,
  MOVINGPANDAS_SOURCE_ROWS,
  PACKED_SOURCE_ROWS,
  PACKED_TICKS,
  PACKED_TRACK_OFFSETS,
  TRACK_COLUMNS,
  TRACK_EPOCH
} from './arrow-trajectory-observations-oracle';

const OPERATION = 'prepareTrajectoryObservationsFromArrow';

it.each([
  {maximumGap: 2 ** 53, count: 2, offsets: [0, 2, 4]},
  {maximumGap: 0, count: 1, offsets: [0, 4, 0xffffffff]},
  {maximumGap: Infinity, count: 1, offsets: [0, 4, 0xffffffff]}
])('splits exact CPU word gaps with a packed limit of $maximumGap', ({
  maximumGap,
  count,
  offsets
}) => {
  const prepared = prepareTrajectoryObservationsFromArrow({
    ...TRACK_COLUMNS,
    table: makeThresholdTrackTable(1n << 53n)
  });
  const result = computeTrajectorySplitOnCPU(
    {
      positions: prepared.positions,
      timestamps: prepared.timeWords,
      trackOffsets: prepared.trackOffsets,
      parameters: Float32Array.of(maximumGap, 0, 0, 0)
    },
    {mode: 'gap', segmentCapacity: 2, rowCapacity: 4}
  );
  expect(Array.from(result.count)).toEqual([count]);
  expect(Array.from(result.segmentOffsets)).toEqual(offsets);
  expect(Array.from(result.rowIds)).toEqual([0, 1, 2, 3]);
});

function makeValidationTable(replacement?: readonly [string, arrow.Vector]): arrow.Table {
  const columns: Record<string, arrow.Vector> = {
    vehicle: arrow.vectorFromArray(['vehicle'], new arrow.Utf8()),
    lon: arrow.vectorFromArray([120], new arrow.Float64()),
    lat: arrow.vectorFromArray([0], new arrow.Float64()),
    fix_time: arrow.vectorFromArray([1], new arrow.Float64())
  };
  if (replacement) columns[replacement[0]] = replacement[1];
  const table = new arrow.Table(columns);
  if (replacement) {
    const [name, vector] = replacement;
    expect(table.schema.fields.find(field => field.name === name)?.type).toBe(vector.type);
  }
  return table;
}

describe(OPERATION, () => {
  it('matches MovingPandas chronological order and retains a stable tie across sliced batches', () => {
    const table = makeArrowTrackTable();
    const prepared = prepareTrajectoryObservationsFromArrow({...TRACK_COLUMNS, table});
    const absoluteTicks = decodePackedTicks(prepared.timeWords);
    expect(new Set(absoluteTicks.map(Number)).size).toBe(1);
    expect(prepared.trackIds).toEqual(['alpha', 'beta']);
    expect(Array.from(prepared.trackOffsets)).toEqual(PACKED_TRACK_OFFSETS);
    expect(Array.from(prepared.sourceRows)).toEqual(PACKED_SOURCE_ROWS);
    const firstRowsAtEachTime = PACKED_TRACK_OFFSETS.slice(0, -1).flatMap((first, track) =>
      Array.from(prepared.sourceRows.slice(first, PACKED_TRACK_OFFSETS[track + 1])).filter(
        (_, index) =>
          index === 0 || absoluteTicks[first + index] !== absoluteTicks[first + index - 1]
      )
    );
    expect(firstRowsAtEachTime).toEqual(MOVINGPANDAS_SOURCE_ROWS);
    expect(prepared.sourceRowCount).toBe(11);
    expect(prepared.status).toEqual({invalidCount: 4});
    expect(absoluteTicks).toEqual(PACKED_TICKS);
    const earliest = TRACK_EPOCH + 1n;
    expect(prepared.epoch).toBe(earliest);
    expect(prepared.timesMetadata).toEqual({
      encoding: 'float32-relative',
      unit: 'second',
      epochTicks: earliest,
      epochUnitsPerSecond: 1_000_000_000n
    });
    expect(prepared.timesTemporalContext).toBeUndefined();
    expect(prepared.timeWordsTemporalContext).toEqual({
      encoding: 'int64-words',
      epoch: 'unix',
      unit: 'nanosecond',
      timeZone: 'UTC',
      axis: {kind: 'irregular'}
    });
    expect(Array.from(prepared.times)).toEqual(
      PACKED_TICKS.map(tick => Math.fround(Number(tick - earliest) / 1e9))
    );
    expect(prepared.spatialContext).toMatchObject({coordinateSpace: 'planar', units: 'meters'});
    expectedPackedPositions().forEach((expected, index) => {
      expect(Number.isFinite(prepared.positions[index])).toBe(true);
      expect(Math.abs(prepared.positions[index] - expected)).toBeLessThan(0.00001);
    });
  });

  it('maps decoded CSV text and blank cells without converting nanosecond ticks to Number', () => {
    const prepared = prepareTrajectoryObservationsFromArrow({
      ...TRACK_COLUMNS,
      table: makeTextTrackTable(),
      timestampUnit: 'nanosecond',
      epoch: TRACK_EPOCH + 8n
    });
    expect(prepared.trackIds).toEqual(['alpha', 'beta']);
    expect(Array.from(prepared.sourceRows)).toEqual(PACKED_SOURCE_ROWS);
    expect(prepared.status.invalidCount).toBe(4);
    expect(decodePackedTicks(prepared.timeWords)).toEqual(PACKED_TICKS);
    expect(Array.from(prepared.times)).toEqual(
      PACKED_TICKS.map(tick => Math.fround(Number(tick - (TRACK_EPOCH + 8n)) / 1e9))
    );
  });

  it('accepts typed CSV numeric IDs and safe integer ticks with an explicit unit', () => {
    const table = new arrow.Table({
      vehicle: arrow.vectorFromArray([10, 2, 10], new arrow.Float64()),
      lon: arrow.vectorFromArray([120, 120, 120]),
      lat: arrow.vectorFromArray([0, 0, 0]),
      fix_time: arrow.vectorFromArray([1_000, 2_000, 750], new arrow.Float64())
    });
    const prepared = prepareTrajectoryObservationsFromArrow({
      ...TRACK_COLUMNS,
      table,
      timestampUnit: 'millisecond',
      epoch: 1_000n
    });
    expect(prepared.trackIds).toEqual([2, 10]);
    expect(Array.from(prepared.sourceRows)).toEqual([1, 2, 0]);
    expect(decodePackedTicks(prepared.timeWords)).toEqual([2_000n, 750n, 1_000n]);
    expect(Array.from(prepared.times)).toEqual([1, -0.25, 0]);
  });

  it('matches decoded MovingPandas ID order for reversed dictionary levels and Unicode code points', () => {
    const dictionary = arrow.makeVector(
      arrow.makeData({
        type: new arrow.Dictionary(new arrow.Utf8(), new arrow.Int8()),
        data: Int8Array.of(0, 1, 0, 1),
        dictionary: arrow.vectorFromArray(['beta', 'alpha'], new arrow.Utf8())
      })
    );
    const unicode = arrow.vectorFromArray(
      ['\u{10000}', '\uE000', '\u{10000}', '\uE000'],
      new arrow.Utf8()
    );
    for (const [vehicle, reference] of [
      [dictionary, MOVINGPANDAS_DECODED_DICTIONARY_ORDER],
      [unicode, MOVINGPANDAS_UNICODE_ORDER]
    ] as const) {
      const table = new arrow.Table({
        vehicle,
        lon: arrow.vectorFromArray([120, 120, 120, 120]),
        lat: arrow.vectorFromArray([0, 0, 0, 0]),
        fix_time: arrow.vectorFromArray([4, 2, 3, 1])
      });
      const prepared = prepareTrajectoryObservationsFromArrow({
        ...TRACK_COLUMNS,
        table,
        timestampUnit: 'second'
      });
      expect(prepared.trackIds).toEqual(reference.trackIds);
      expect(Array.from(prepared.sourceRows)).toEqual(reference.sourceRows);
      expect(Array.from(prepared.trackOffsets)).toEqual([0, 2, 4]);
    }
  });

  it('preserves signed Int64 identifiers and times with singleton tracks and a whole-second epoch', () => {
    const firstTrack = 9_007_199_254_740_992n;
    const secondTrack = firstTrack + 1n;
    const table = new arrow.Table({
      vehicle: arrow.vectorFromArray(BigInt64Array.of(secondTrack, firstTrack, firstTrack)),
      lon: arrow.vectorFromArray([120, 120, 120]),
      lat: arrow.vectorFromArray([0, 0, 0]),
      fix_time: arrow.vectorFromArray(BigInt64Array.of(-2n, 0n, -1n))
    });
    const prepared = prepareTrajectoryObservationsFromArrow({
      ...TRACK_COLUMNS,
      table,
      timestampUnit: 'second'
    });
    expect(prepared.trackIds).toEqual([firstTrack, secondTrack]);
    expect(Array.from(prepared.trackOffsets)).toEqual([0, 2, 3]);
    expect(Array.from(prepared.sourceRows)).toEqual([2, 1, 0]);
    expect(decodePackedTicks(prepared.timeWords)).toEqual([-1n, 0n, -2n]);
    expect(Array.from(prepared.times)).toEqual([1, 2, 0]);
    expect(prepared.timesTemporalContext).toMatchObject({encoding: 'float32-relative', epoch: -2n});
  });

  it('uses Arrow DateDay normalization for pre-Unix dates and accepts an empty table', () => {
    const dates = arrow.makeVector(
      arrow.makeData({type: new arrow.DateDay(), data: Int32Array.of(-1)})
    );
    const table = makeValidationTable(['fix_time', dates]);
    const dated = prepareTrajectoryObservationsFromArrow({...TRACK_COLUMNS, table});
    expect(decodePackedTicks(dated.timeWords)).toEqual([-86_400_000n]);
    expect(dated.timeWordsTemporalContext.unit).toBe('millisecond');
    const empty = prepareTrajectoryObservationsFromArrow({
      ...TRACK_COLUMNS,
      table: new arrow.Table(table.schema, [])
    });
    expect(empty.epoch).toBe(0n);
    expect(empty.trackIds).toEqual([]);
    expect(Array.from(empty.trackOffsets)).toEqual([0]);
    expect(empty.sourceRows.length).toBe(0);
    expect(empty.positions.length).toBe(0);
    expect(empty.timeWords.length).toBe(0);
    expect(empty.status.invalidCount).toBe(0);
  });

  it('requires known UTC wall time or an explicitly localized Arrow timestamp', () => {
    const naiveTable = makeValidationTable([
      'fix_time',
      arrow.makeVector(
        arrow.makeData({
          type: new arrow.TimestampSecond(),
          data: BigInt64Array.of(0n)
        })
      )
    ]);
    expect(() =>
      prepareTrajectoryObservationsFromArrow({...TRACK_COLUMNS, table: naiveTable})
    ).toThrow(
      `${OPERATION} timestampColumn requires an Arrow timezone or assumeNaiveTimestampsAreUTC: true`
    );
    const assumedUTC = prepareTrajectoryObservationsFromArrow({
      ...TRACK_COLUMNS,
      table: naiveTable,
      assumeNaiveTimestampsAreUTC: true
    });
    expect(decodePackedTicks(assumedUTC.timeWords)).toEqual([0n]);
    expect(assumedUTC.timeWordsTemporalContext).toMatchObject({epoch: 'unix', timeZone: 'UTC'});

    // Midnight New York local time on 1970-01-01 is 05:00 UTC. The upstream localized
    // column already stores the resulting Unix instant; the zone label is for display.
    const localizedTable = makeValidationTable([
      'fix_time',
      arrow.makeVector(
        arrow.makeData({
          type: new arrow.TimestampSecond('America/New_York'),
          data: BigInt64Array.of(18_000n)
        })
      )
    ]);
    const localized = prepareTrajectoryObservationsFromArrow({
      ...TRACK_COLUMNS,
      table: localizedTable
    });
    expect(decodePackedTicks(localized.timeWords)).toEqual([18_000n]);
    expect(localized.timeWordsTemporalContext).toMatchObject({
      epoch: 'unix',
      timeZone: 'America/New_York'
    });
  });

  it('decodes signed decimal coordinates in binary64 before local projection', () => {
    const type = new arrow.Decimal(6, 9, 128);
    const table = new arrow.Table({
      vehicle: arrow.vectorFromArray(['same', 'same']),
      // DECIMAL(9,6): -120.000001 and -119.999999 around the origin -120 degrees.
      lon: arrow.makeVector(
        arrow.makeData({
          type,
          data: Uint32Array.of(
            2 ** 32 - 120_000_001,
            0xffffffff,
            0xffffffff,
            0xffffffff,
            2 ** 32 - 119_999_999,
            0xffffffff,
            0xffffffff,
            0xffffffff
          )
        })
      ),
      lat: arrow.vectorFromArray([0, 0]),
      fix_time: arrow.vectorFromArray([1, 2])
    });
    expect(arrow.DataType.isDecimal(table.schema.fields[1].type)).toBe(true);
    const prepared = prepareTrajectoryObservationsFromArrow({
      ...TRACK_COLUMNS,
      table,
      origin: [-120, 0],
      timestampUnit: 'second'
    });
    const east = Math.fround(6378137 * Math.sin(Math.PI / 180_000_000));
    expect(Array.from(prepared.sourceRows)).toEqual([0, 1]);
    expect(prepared.positions[0]).toBeCloseTo(-east, 6);
    expect(prepared.positions[2]).toBeCloseTo(east, 6);
  });

  it.each([
    'vehicle',
    'lon',
    'lat',
    'fix_time'
  ])('counts physical Arrow Null in %s as missing', column => {
    const table = new arrow.Table({
      vehicle: arrow.vectorFromArray(['vehicle', 'vehicle']),
      lon: arrow.vectorFromArray([120, 120]),
      lat: arrow.vectorFromArray([0, 0]),
      fix_time: arrow.vectorFromArray([1, 2]),
      [column]: arrow.vectorFromArray([null, null], new arrow.Null())
    });
    expect(
      arrow.DataType.isNull(table.schema.fields.find(field => field.name === column)!.type)
    ).toBe(true);
    const prepared = prepareTrajectoryObservationsFromArrow({
      ...TRACK_COLUMNS,
      table,
      timestampUnit: column === 'fix_time' ? undefined : 'second'
    });
    expect(Array.from(prepared.trackOffsets)).toEqual([0]);
    expect(prepared.status.invalidCount).toBe(2);
    expect(prepared.sourceRows.length).toBe(0);
    if (column === 'fix_time') expect(prepared.timeWordsTemporalContext.unit).toBe('millisecond');
  });

  it('rejects malformed dictionary indices only where the index is valid in the Arrow bitmap', () => {
    const makeTable = (validity: number) =>
      makeValidationTable([
        'vehicle',
        arrow.makeVector(
          arrow.makeData({
            type: new arrow.Dictionary(new arrow.Utf8(), new arrow.Int8()),
            data: Int8Array.of(127),
            dictionary: arrow.vectorFromArray(['alpha'], new arrow.Utf8()),
            nullBitmap: Uint8Array.of(validity)
          })
        )
      ]);
    expect(() =>
      prepareTrajectoryObservationsFromArrow({
        ...TRACK_COLUMNS,
        table: makeTable(1),
        timestampUnit: 'second'
      })
    ).toThrow(`${OPERATION} trackIdColumn dictionary index at source row 0 must be in [0, 1)`);
    const missing = prepareTrajectoryObservationsFromArrow({
      ...TRACK_COLUMNS,
      table: makeTable(0),
      timestampUnit: 'second'
    });
    expect(missing.status.invalidCount).toBe(1);
  });

  it('rejects an out-of-range physical validity offset before normalizing native timestamps', () => {
    // A small stand-in bitmap suffices to exercise the offset preflight without a 256 MiB allocation.
    const timestamps = arrow.makeVector(
      arrow.makeData({
        type: new arrow.TimestampSecond('UTC'),
        data: BigInt64Array.of(7n),
        length: 1,
        offset: 0x80000000,
        nullCount: 1,
        nullBitmap: Uint8Array.of(1)
      })
    );
    const table = makeValidationTable(['fix_time', timestamps]);
    expect(table.numRows).toBe(1);
    expect(table.batches[0].getChild('fix_time')!.data[0].offset).toBe(0x80000000);
    expect(() => prepareTrajectoryObservationsFromArrow({...TRACK_COLUMNS, table})).toThrow(
      `${OPERATION} timestampColumn batch 0 validity bitmap exclusive end (offset + row count) must be at most 2147483647`
    );
  });

  it('refuses missing and ambiguous named fields with the role in the error', () => {
    const table = makeValidationTable();
    for (const prop of [
      'trackIdColumn',
      'longitudeColumn',
      'latitudeColumn',
      'timestampColumn'
    ] as const) {
      expect(() =>
        prepareTrajectoryObservationsFromArrow({
          ...TRACK_COLUMNS,
          table,
          [prop]: 'missing',
          timestampUnit: 'second'
        })
      ).toThrow(`${OPERATION} ${prop} ("missing") must name exactly one Arrow field`);
    }
    expect(() =>
      prepareTrajectoryObservationsFromArrow({
        ...TRACK_COLUMNS,
        table: table.selectAt([0, 1, 2, 3, 3]),
        timestampUnit: 'second'
      })
    ).toThrow(`${OPERATION} timestampColumn ("fix_time") must name exactly one Arrow field`);
  });

  it('refuses source metadata outside the named limits', () => {
    const table = makeValidationTable();
    const prepare = (props: Partial<GPUTrajectoryArrowObservationPreparation> = {}) =>
      prepareTrajectoryObservationsFromArrow({...TRACK_COLUMNS, table, ...props});
    expect(() => prepare()).toThrow(`${OPERATION} timestampUnit is required`);
    expect(() => prepare({timestampUnit: 'day' as never})).toThrow(
      `${OPERATION} timestampUnit must be second, millisecond, microsecond or nanosecond`
    );
    expect(() => prepare({origin: [180.000001, 0]})).toThrow(
      `${OPERATION} origin must contain finite longitude in [-180, 180] and latitude in [-90, 90]`
    );
    expect(() => prepare({epoch: 1n << 63n})).toThrow(
      `${OPERATION} epoch must be a signed Int64 bigint in source ticks`
    );
    expect(() => prepare({table: makeArrowTrackTable(), timestampUnit: 'second'})).toThrow(
      `${OPERATION} timestampUnit must match timestampColumn's Arrow unit (nanosecond)`
    );
    Object.defineProperty(table, 'numRows', {value: 0x80000000});
    expect(() => prepare()).toThrow(`${OPERATION} table.numRows must be at most 2147483647`);
  });

  it('refuses unsupported column types and malformed non-null cells', () => {
    const prepare = (source: arrow.Table) =>
      prepareTrajectoryObservationsFromArrow({
        ...TRACK_COLUMNS,
        table: source,
        timestampUnit: 'second'
      });
    const boolean = arrow.vectorFromArray([true]);
    for (const [column, prop] of [
      ['vehicle', 'trackIdColumn'],
      ['lon', 'longitudeColumn'],
      ['lat', 'latitudeColumn']
    ] as const) {
      expect(() => prepare(makeValidationTable([column, boolean]))).toThrow(
        `${OPERATION} ${prop} must name a numeric, UTF-8 or Null Arrow column`
      );
    }
    expect(() => prepare(makeValidationTable(['fix_time', boolean]))).toThrow(
      `${OPERATION} timestampColumn must contain Arrow Timestamp, Date or signed Int64-range Unix ticks`
    );
    expect(() => prepare(makeValidationTable(['vehicle', arrow.vectorFromArray([1.5])]))).toThrow(
      `${OPERATION} trackIdColumn at source row 0 must be text, an Arrow integer or a safe integer number`
    );
    expect(() => prepare(makeValidationTable(['lon', arrow.vectorFromArray(['0x10'])]))).toThrow(
      `${OPERATION} longitudeColumn at source row 0 must be finite degrees in [-180, 180]`
    );
    expect(() => prepare(makeValidationTable(['lat', arrow.vectorFromArray([91])]))).toThrow(
      `${OPERATION} latitudeColumn at source row 0 must be finite degrees in [-90, 90]`
    );
    expect(() =>
      prepare(makeValidationTable(['fix_time', arrow.vectorFromArray([2 ** 53])]))
    ).toThrow(`${OPERATION} timestampColumn at source row 0 must hold exact integer ticks`);
    expect(() =>
      prepare(makeValidationTable(['fix_time', arrow.vectorFromArray(['9223372036854775808'])]))
    ).toThrow(`${OPERATION} timestampColumn at source row 0 must fit signed Int64`);
  });
});
