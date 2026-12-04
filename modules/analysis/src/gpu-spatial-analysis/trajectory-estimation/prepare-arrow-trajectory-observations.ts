// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {DataType, type Data, type Table, type Vector} from 'apache-arrow';
import {GPU_IRREGULAR_TEMPORAL_AXIS} from '../../analysis-core/contracts/temporal-context';
import {
  prepareArrowTableForGPUAnalytics,
  type ArrowAnalyticsTimeUnit
} from '../../analysis-core/graph-support/arrow-analytics-normalization';
import {isArrowAnalyticsTimeUnit} from '../../analysis-core/graph-support/arrow-analytics-time-spans';
import {getGPUTemporalContextFromPreparedArrowColumn} from '../../analysis-core/graph-support/arrow-analytics-time-upload';
import {convertWideNumericValue} from '../../analysis-core/graph-support/arrow-analytics-wide-numeric';
import {
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {joinTimeWords} from '../../dataframe-analysis/time-window-filter/time-words';
import {prepareGPUTrajectoryObservations} from './prepare-trajectory-observations';

const OPERATION = 'prepareTrajectoryObservationsFromArrow';
// Arrow validity bitmap indexing uses signed 32-bit shifts.
const MAXIMUM_ARROW_BITMAP_END = 0x7fffffff;
const MAXIMUM_SOURCE_ROW_COUNT = MAXIMUM_ARROW_BITMAP_END;
const TICKS_PER_SECOND: Readonly<Record<ArrowAnalyticsTimeUnit, bigint>> = {
  second: 1n,
  millisecond: 1_000n,
  microsecond: 1_000_000n,
  nanosecond: 1_000_000_000n
};

/** Identities are kept in their decoded Arrow type, including 64-bit integer values. */
export type ArrowTrajectoryTrackId = string | number | bigint;

export type GPUTrajectoryArrowObservationPreparation = {
  /** Decoded Apache Arrow table, for example the `data` of a loaders.gl Arrow-table wrapper. */
  table: Table;
  /** UTF-8 or integer IDs (including dictionaries); floating-point IDs must be safe integers. */
  trackIdColumn: string;
  /** Numeric (including Arrow Decimal) or decimal UTF-8 WGS84 longitude in degrees. */
  longitudeColumn: string;
  /** Numeric (including Arrow Decimal) or decimal UTF-8 WGS84 latitude in degrees. */
  latitudeColumn: string;
  /** Arrow Timestamp or Date, or a column of exact signed integer Unix ticks. */
  timestampColumn: string;
  /** Required for untyped ticks, optional agreement check for Timestamp or Date. Null defaults to ms. */
  timestampUnit?: ArrowAnalyticsTimeUnit;
  /** Set only when the timezone-free Arrow timestamps are known to be UTC wall-clock values. */
  assumeNaiveTimestampsAreUTC?: true;
  /** Local east/north origin [longitude, latitude], in WGS84 degrees. */
  origin: readonly [number, number];
  /** Elapsed-time origin in source ticks. Defaults to the earliest retained tick, or zero if empty. */
  epoch?: bigint;
};

type TrajectoryRow = {
  sourceRow: number;
  longitude: number;
  latitude: number;
  timestamp: bigint;
};

/**
 * Packs decoded Arrow tracks in ascending ID order (Unicode code point order for text), then in
 * exact signed timestamp order, preserving source row order at ties. Track IDs and `trackOffsets` are parallel,
 * with one terminal offset. `sourceRows` maps packed rows back to zero-based table row indices
 * across record batches. Single-observation tracks are retained. Rows with a null or blank required
 * cell are omitted and counted once in `status.invalidCount`. Other malformed values are refused.
 * Text timestamps are decimal integer Unix ticks. Decode calendar text to Arrow timestamps upstream.
 * This is one-time host preparation, with linear scratch and O(n log n) worst-case sorting.
 * Callers own the returned arrays and any subsequent uploads. Word times keep the source unit and
 * timezone; `times` is the separate approximate float32 elapsed-seconds representation.
 */
export function prepareTrajectoryObservationsFromArrow(
  props: GPUTrajectoryArrowObservationPreparation
) {
  const {
    table,
    trackIdColumn,
    longitudeColumn,
    latitudeColumn,
    timestampColumn,
    timestampUnit,
    assumeNaiveTimestampsAreUTC,
    origin,
    epoch
  } = props;
  const sourceRowCount = table.numRows;
  validateMaximumCount(OPERATION, 'table.numRows', sourceRowCount, MAXIMUM_SOURCE_ROW_COUNT);
  validateRequirement(
    OPERATION,
    Number.isFinite(origin[0]) &&
      Math.abs(origin[0]) <= 180 &&
      Number.isFinite(origin[1]) &&
      Math.abs(origin[1]) <= 90,
    'origin must contain finite longitude in [-180, 180] and latitude in [-90, 90]'
  );
  validateRequirement(
    OPERATION,
    epoch === undefined || (typeof epoch === 'bigint' && BigInt.asIntN(64, epoch) === epoch),
    'epoch must be a signed Int64 bigint in source ticks'
  );
  validateRequirement(
    OPERATION,
    timestampUnit === undefined || isArrowAnalyticsTimeUnit(timestampUnit),
    'timestampUnit must be second, millisecond, microsecond or nanosecond'
  );

  const columnIndices = {
    trackIdColumn: getColumnIndex(table, 'trackIdColumn', trackIdColumn),
    longitudeColumn: getColumnIndex(table, 'longitudeColumn', longitudeColumn),
    latitudeColumn: getColumnIndex(table, 'latitudeColumn', latitudeColumn),
    timestampColumn: getColumnIndex(table, 'timestampColumn', timestampColumn)
  };
  const {
    trackIdColumn: trackColumnIndex,
    longitudeColumn: longitudeColumnIndex,
    latitudeColumn: latitudeColumnIndex,
    timestampColumn: timestampColumnIndex
  } = columnIndices;
  const timeType = table.schema.fields[timestampColumnIndex].type;
  const scalarTimeType = getScalarType(timeType);
  const hasNativeTimeUnit = DataType.isTimestamp(timeType) || DataType.isDate(timeType);
  const hasNaiveTimestamps = DataType.isTimestamp(timeType) && !timeType.timezone?.trim();
  validateRequirement(
    OPERATION,
    !hasNaiveTimestamps || assumeNaiveTimestampsAreUTC === true,
    'timestampColumn requires an Arrow timezone or assumeNaiveTimestampsAreUTC: true'
  );
  validateRequirement(
    OPERATION,
    hasNativeTimeUnit || isTrackScalarType(scalarTimeType),
    'timestampColumn must contain Arrow Timestamp, Date or signed Int64-range Unix ticks'
  );
  validateRequirement(
    OPERATION,
    hasNativeTimeUnit || DataType.isNull(scalarTimeType) || timestampUnit !== undefined,
    'timestampUnit is required for a timestampColumn of integer Unix ticks'
  );
  validateRequirement(
    OPERATION,
    isTrackScalarType(getScalarType(table.schema.fields[trackColumnIndex].type)),
    'trackIdColumn must name a numeric, UTF-8 or Null Arrow column'
  );
  for (const [prop, columnIndex] of [
    ['longitudeColumn', longitudeColumnIndex],
    ['latitudeColumn', latitudeColumnIndex]
  ] as const) {
    const type = getScalarType(table.schema.fields[columnIndex].type);
    validateRequirement(
      OPERATION,
      isTrackScalarType(type) || DataType.isDecimal(type),
      `${prop} must name a numeric, UTF-8 or Null Arrow column`
    );
  }
  // Validate before preparing native timestamps, whose reader also uses Arrow's bitmap indexing.
  for (const [batchIndex, batch] of table.batches.entries()) {
    validateValidityBitmap(batch.data, `table batch ${batchIndex}`);
    for (const [prop, index] of Object.entries(columnIndices)) {
      const data = batch.data.children[index];
      const path = `${prop} batch ${batchIndex}`;
      validateValidityBitmap(data, path);
      for (const chunk of data.dictionary?.data ?? []) {
        validateValidityBitmap(chunk, `${path} dictionary`);
      }
    }
  }
  const isSignedInt64 = DataType.isInt(timeType) && timeType.isSigned && timeType.bitWidth === 64;
  const preparedTime =
    hasNativeTimeUnit || isSignedInt64
      ? prepareArrowTableForGPUAnalytics(table.selectAt([timestampColumnIndex]), {
          timeColumns:
            isSignedInt64 && timestampUnit ? {[timestampColumn]: timestampUnit} : undefined
        }).timeColumns[timestampColumn]
      : undefined;
  validateRequirement(
    OPERATION,
    !preparedTime || timestampUnit === undefined || preparedTime.unit === timestampUnit,
    `timestampUnit must match timestampColumn's Arrow unit (${preparedTime?.unit})`
  );
  const unit = preparedTime?.unit ?? timestampUnit ?? 'millisecond';

  const tracks = new Map<ArrowTrajectoryTrackId, TrajectoryRow[]>();
  let sourceRow = 0;
  let count = 0;
  let earliest: bigint | undefined;
  for (const [batchIndex, batch] of table.batches.entries()) {
    const readTrack = getColumnReader(batch.getChildAt(trackColumnIndex)!, 'trackIdColumn');
    const longitude = batch.getChildAt(longitudeColumnIndex)!;
    const latitude = batch.getChildAt(latitudeColumnIndex)!;
    const readLongitude = getColumnReader(longitude, 'longitudeColumn');
    const readLatitude = getColumnReader(latitude, 'latitudeColumn');
    const readTime = getColumnReader(batch.getChildAt(timestampColumnIndex)!, 'timestampColumn');
    const longitudeType = getScalarType(longitude.type);
    const latitudeType = getScalarType(latitude.type);
    const words = preparedTime?.chunks[batchIndex];
    const validity = preparedTime?.validity[batchIndex];
    for (let row = 0; row < batch.numRows; row++, sourceRow++) {
      if (!batch.isValid(row) || (validity && !validity[row])) continue;
      const trackId = readTrack(row, sourceRow);
      const longitudeValue = readLongitude(row, sourceRow);
      const latitudeValue = readLatitude(row, sourceRow);
      const timeValue: unknown = words
        ? joinTimeWords(words[row * 2], words[row * 2 + 1])
        : readTime(row, sourceRow);
      if (
        isMissingCell(trackId) ||
        isMissingCell(longitudeValue) ||
        isMissingCell(latitudeValue) ||
        isMissingCell(timeValue)
      ) {
        continue;
      }
      validateRequirement(
        OPERATION,
        typeof trackId === 'string' ||
          typeof trackId === 'bigint' ||
          (typeof trackId === 'number' && Number.isSafeInteger(trackId)),
        `trackIdColumn at source row ${sourceRow} must be text, an Arrow integer or a safe integer number`
      );
      const timestamp = readTimestamp(timeValue, sourceRow);
      const observation = {
        sourceRow,
        longitude: readCoordinate(longitudeType, longitudeValue, 'longitudeColumn', sourceRow, 180),
        latitude: readCoordinate(latitudeType, latitudeValue, 'latitudeColumn', sourceRow, 90),
        timestamp
      };
      const trackRows = tracks.get(trackId);
      if (trackRows) trackRows.push(observation);
      else tracks.set(trackId, [observation]);
      if (earliest === undefined || timestamp < earliest) earliest = timestamp;
      count++;
    }
  }

  const trackIds = [...tracks.keys()].sort(compareTrackValues);
  const trackOffsets = new Uint32Array(trackIds.length + 1);
  const sourceRows = new Uint32Array(count);
  const longitudeLatitude = new Float64Array(count * 2);
  const timestamps = new BigInt64Array(count);
  let packedRow = 0;
  for (const [trackIndex, trackId] of trackIds.entries()) {
    const rows = tracks.get(trackId)!;
    // Insertion order is source order, so stable sort retains both observations at a tie.
    rows.sort((left, right) => compareTrackValues(left.timestamp, right.timestamp));
    for (const observation of rows) {
      sourceRows[packedRow] = observation.sourceRow;
      longitudeLatitude[packedRow * 2] = observation.longitude;
      longitudeLatitude[packedRow * 2 + 1] = observation.latitude;
      timestamps[packedRow] = observation.timestamp;
      packedRow++;
    }
    trackOffsets[trackIndex + 1] = packedRow;
  }

  const prepared = prepareGPUTrajectoryObservations({
    longitudeLatitude,
    timestamps,
    origin,
    epoch: epoch ?? earliest ?? 0n,
    unitsPerSecond: TICKS_PER_SECOND[unit]
  });
  return {
    ...prepared,
    timeWordsTemporalContext: preparedTime
      ? getGPUTemporalContextFromPreparedArrowColumn(
          hasNaiveTimestamps ? {...preparedTime, timeZone: 'UTC'} : preparedTime
        )
      : Object.freeze({
          encoding: 'int64-words',
          epoch: 'unix',
          unit,
          axis: GPU_IRREGULAR_TEMPORAL_AXIS
        } as const),
    trackIds,
    trackOffsets,
    sourceRows,
    sourceRowCount,
    status: {invalidCount: sourceRowCount - count}
  };
}

function getColumnIndex(table: Table, prop: string, name: string): number {
  const fields = table.schema.fields;
  const index = fields.findIndex(field => field.name === name);
  validateRequirement(
    OPERATION,
    index !== -1 && !fields.some((field, otherIndex) => otherIndex > index && field.name === name),
    `${prop} (${JSON.stringify(name)}) must name exactly one Arrow field`
  );
  return index;
}

function compareTrackValues(left: ArrowTrajectoryTrackId, right: ArrowTrajectoryTrackId): number {
  if (left === right) return 0;
  if (typeof left === 'string' && typeof right === 'string') {
    let offset = 0;
    for (const character of left) {
      const rightCodePoint = right.codePointAt(offset);
      if (rightCodePoint === undefined) return 1;
      const difference = character.codePointAt(0)! - rightCodePoint;
      if (difference !== 0) return difference;
      offset += character.length;
    }
    return offset - right.length;
  }
  return left < right ? -1 : 1;
}

function getScalarType(type: DataType): DataType {
  return DataType.isDictionary(type) ? type.dictionary : type;
}

function isTrackScalarType(type: DataType): boolean {
  return (
    DataType.isNull(type) ||
    DataType.isInt(type) ||
    DataType.isFloat(type) ||
    DataType.isUtf8(type) ||
    DataType.isLargeUtf8(type)
  );
}

function validateValidityBitmap(data: Data, path: string): void {
  if (data.length > 0 && data.nullBitmap?.length) {
    validateMaximumCount(
      OPERATION,
      `${path} validity bitmap exclusive end (offset + row count)`,
      data.offset + data.length,
      MAXIMUM_ARROW_BITMAP_END
    );
  }
}

/** Batch children have one physical chunk. Slicing shifts values and keeps the bitmap offset. */
function getColumnReader(
  vector: Vector,
  prop: string
): (row: number, sourceRow: number) => unknown {
  if (!DataType.isDictionary(vector.type)) return row => vector.get(row);
  const {values, dictionary} = vector.data[0];
  const dictionaryLength = dictionary?.length ?? 0;
  return (row, sourceRow) => {
    if (!vector.isValid(row)) return null;
    const index = values?.[row];
    // An out-of-range bigint cannot round into this range because Arrow vector lengths are safe.
    const numericIndex = typeof index === 'bigint' ? Number(index) : index;
    validateRequirement(
      OPERATION,
      typeof numericIndex === 'number' &&
        Number.isInteger(numericIndex) &&
        numericIndex >= 0 &&
        numericIndex < dictionaryLength,
      `${prop} dictionary index at source row ${sourceRow} must be in [0, ${dictionaryLength})`
    );
    return dictionary!.get(numericIndex);
  };
}

function isMissingCell(value: unknown): boolean {
  return (
    value === null || value === undefined || (typeof value === 'string' && value.trim() === '')
  );
}

function readCoordinate(
  type: DataType,
  value: unknown,
  prop: string,
  sourceRow: number,
  limit: number
): number {
  const decimalText =
    typeof value === 'string' && /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(value.trim());
  const coordinate = DataType.isDecimal(type)
    ? (convertWideNumericValue(type, value) ?? NaN)
    : typeof value === 'number' || typeof value === 'bigint' || decimalText
      ? Number(value)
      : NaN;
  validateRequirement(
    OPERATION,
    Number.isFinite(coordinate) && Math.abs(coordinate) <= limit,
    `${prop} at source row ${sourceRow} must be finite degrees in [-${limit}, ${limit}]`
  );
  return coordinate;
}

function readTimestamp(value: unknown, sourceRow: number): bigint {
  let timestamp: bigint | undefined;
  if (typeof value === 'bigint') {
    timestamp = value;
  } else if (typeof value === 'number' && Number.isSafeInteger(value)) {
    timestamp = BigInt(value);
  } else if (typeof value === 'string' && /^[+-]?\d+$/.test(value.trim())) {
    timestamp = BigInt(value);
  }
  validateRequirement(
    OPERATION,
    timestamp !== undefined,
    `timestampColumn at source row ${sourceRow} must hold exact integer ticks (use Int64 or decimal text beyond safe Number precision)`
  );
  validateRequirement(
    OPERATION,
    BigInt.asIntN(64, timestamp) === timestamp,
    `timestampColumn at source row ${sourceRow} must fit signed Int64`
  );
  return timestamp;
}
