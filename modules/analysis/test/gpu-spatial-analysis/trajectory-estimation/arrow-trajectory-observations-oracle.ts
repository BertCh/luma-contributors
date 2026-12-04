// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as arrow from 'apache-arrow';

// All fixture timestamps round to the same Number. The valid rows straddle a low-word carry.
export const TRACK_EPOCH = (395_812_094n << 32n) - 4n;
export const TRACK_ORIGIN = [120, 0] as const;
export const TRACK_COLUMNS = {
  trackIdColumn: 'vehicle',
  longitudeColumn: 'lon',
  latitudeColumn: 'lat',
  timestampColumn: 'fix_time',
  origin: TRACK_ORIGIN
} as const;

type SourceObservation = readonly [string | null, number | null, number | null, bigint | null];
// Position inputs are degrees east/north of the fixture origin. The null-time row has valid geometry.
const SOURCE_OBSERVATIONS: readonly SourceObservation[] = [
  ['beta', 0.00004, 0.00018, 9n],
  ['alpha', 0.00001, 0, 2n],
  ['alpha', 0.00009, 0, null],
  ['alpha', 0.00005, 0, 14n],
  ['beta', 0.00001, 0.00018, 1n],
  ['alpha', 0.00002, 0, 2n],
  [null, 0.00002, 0, 8n],
  ['alpha', 0.00007, 0, 15n],
  ['beta', 0.00002, 0.00018, 3n],
  ['alpha', null, 0, 0n],
  ['beta', 0.00004, null, 5n]
];

// The reference decodes dictionary IDs to plain strings before making the collection.
// Expectations are hand-derived from TrajectoryCollection's grouped ID order and Trajectory's
// sorted time index after dropping missing inputs and taking the first source row per (ID, time).
// https://github.com/movingpandas/movingpandas/blob/main/movingpandas/trajectory_collection.py
// https://github.com/movingpandas/movingpandas/blob/main/movingpandas/trajectory.py
export const MOVINGPANDAS_SOURCE_ROWS = [1, 3, 7, 4, 8, 0];
// pandas object IDs order alpha before beta even when the Arrow dictionary lists beta first.
export const MOVINGPANDAS_DECODED_DICTIONARY_ORDER = {
  trackIds: ['alpha', 'beta'],
  sourceRows: [3, 1, 2, 0]
};
// Python compares numerical code points. U+E000 comes before U+10000.
export const MOVINGPANDAS_UNICODE_ORDER = {
  trackIds: ['\uE000', '\u{10000}'],
  sourceRows: [3, 1, 2, 0]
};
// The adapter retains source row 5 at the same time as row 1 for later cleaning.
export const PACKED_SOURCE_ROWS = [1, 5, 3, 7, 4, 8, 0];
export const PACKED_TRACK_OFFSETS = [0, 4, 7];
export const PACKED_TICKS = PACKED_SOURCE_ROWS.map(
  row => TRACK_EPOCH + SOURCE_OBSERVATIONS[row][3]!
);

/** Parquet-style result with batch-local dictionary codes and sliced native nanosecond words. */
export function makeArrowTrackTable(): arrow.Table {
  const trackType = new arrow.Dictionary(new arrow.Utf8(), new arrow.Int8(), 0);
  const timestampType = new arrow.TimestampNanosecond('UTC');
  const padding = ['padding', 99, 99, 99n] as const;
  const makeBatch = (rows: readonly SourceObservation[]) => {
    const timestampValidity = Uint8Array.of(
      rows.reduce((bits, row, index) => (row[3] === null ? bits : bits | (1 << index)), 0)
    );
    return new arrow.RecordBatch({
      vehicle: arrow.vectorFromArray(
        rows.map(row => row[0]),
        trackType
      ).data[0],
      lon: arrow.vectorFromArray(
        rows.map(row => (row[1] === null ? null : TRACK_ORIGIN[0] + row[1])),
        new arrow.Float64()
      ).data[0],
      lat: arrow.vectorFromArray(
        rows.map(row => row[2]),
        new arrow.Float64()
      ).data[0],
      fix_time: arrow.makeData({
        type: timestampType,
        data: BigInt64Array.from(rows, row => TRACK_EPOCH + (row[3] ?? 20n)),
        nullBitmap: timestampValidity
      })
    });
  };
  const first = makeBatch([padding, ...SOURCE_OBSERVATIONS.slice(0, 5), padding]).slice(1, 6);
  const second = makeBatch([padding, padding, ...SOURCE_OBSERVATIONS.slice(5)]).slice(2);
  return new arrow.Table(first.schema, [first, second]);
}

/** Raw CSV-style result, with exact decimal ticks and blank fields in decoded UTF-8 columns. */
export function makeTextTrackTable(): arrow.Table {
  const text = new arrow.Utf8();
  return new arrow.Table({
    vehicle: arrow.vectorFromArray(
      SOURCE_OBSERVATIONS.map(row => row[0] ?? ' '),
      text
    ),
    lon: arrow.vectorFromArray(
      SOURCE_OBSERVATIONS.map(row => (row[1] === null ? '' : String(TRACK_ORIGIN[0] + row[1]))),
      text
    ),
    lat: arrow.vectorFromArray(
      SOURCE_OBSERVATIONS.map(row => String(row[2] ?? '')),
      text
    ),
    fix_time: arrow.vectorFromArray(
      SOURCE_OBSERVATIONS.map(row => (row[3] === null ? '' : String(TRACK_EPOCH + row[3]))),
      text
    )
  });
}

/** Analytic WGS84 east/north projection at an equatorial origin, rounded only at output. */
export function expectedPackedPositions(): number[] {
  return PACKED_SOURCE_ROWS.flatMap(row => {
    const [, deltaLongitude, latitude] = SOURCE_OBSERVATIONS[row];
    const latitudeRadians = (latitude! * Math.PI) / 180;
    const longitudeRadians = (deltaLongitude! * Math.PI) / 180;
    const eccentricitySquared = 6.6943799901413165e-3;
    const radius = 6378137 / Math.sqrt(1 - eccentricitySquared * Math.sin(latitudeRadians) ** 2);
    return [
      Math.fround(radius * Math.cos(latitudeRadians) * Math.sin(longitudeRadians)),
      Math.fround(radius * (1 - eccentricitySquared) * Math.sin(latitudeRadians))
    ];
  });
}

/** Independent signed Int64 word decoding, using DataView's explicit little-endian layout. */
export function decodePackedTicks(words: ArrayLike<number>): bigint[] {
  const bytes = new DataView(new ArrayBuffer(8));
  return Array.from({length: words.length / 2}, (_, row) => {
    bytes.setUint32(0, words[row * 2], true);
    bytes.setUint32(4, words[row * 2 + 1], true);
    return bytes.getBigInt64(0, true);
  });
}

/** First differences are formed as bigint within each known track before float conversion. */
export function expectedTrackRelativeTicks(): number[] {
  return PACKED_TRACK_OFFSETS.slice(0, -1).flatMap((first, track) =>
    PACKED_TICKS.slice(first, PACKED_TRACK_OFFSETS[track + 1]).map(tick =>
      Number(tick - PACKED_TICKS[first])
    )
  );
}

/** The 12-tick alpha gap splits, while beta's exactly 6-tick gap stays in the segment. */
export const GAP_SEGMENTS = [
  [1, 5],
  [3, 7],
  [4, 8, 0]
];

/** Four chronologically ordered rows with a middle gap exactly one tick beyond the threshold. */
export function makeThresholdTrackTable(maximumGap: bigint): arrow.Table {
  return new arrow.Table({
    vehicle: arrow.vectorFromArray(['alpha', 'alpha', 'alpha', 'alpha']),
    lon: arrow.vectorFromArray([120, 120, 120, 120]),
    lat: arrow.vectorFromArray([0, 0, 0, 0]),
    fix_time: arrow.makeVector(
      arrow.makeData({
        type: new arrow.TimestampNanosecond('UTC'),
        data: BigInt64Array.of(0n, 1n, maximumGap + 2n, maximumGap + 3n)
      })
    )
  });
}
