// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type PartitionWindowRow = {
  partitionId: number | null;
  timestamp: number | bigint | null;
  /** Resident words underneath a null Int64 timestamp. */
  nullTimestampPayload?: bigint;
  value: number | null;
  observationValidity?: number;
};

export type PartitionWindowResult = [
  rank: number,
  lag: number | null,
  lead: number | null,
  sum: number | null
];

export const MINIMUM_FLOAT32 = 2 ** -149;
export const MAXIMUM_FLOAT32 = 2 ** 128 - 2 ** 104;
export const MAXIMUM_INT64 = 2n ** 63n - 1n;
export const MISSING_PARTITION_ID = 0xffffffff;
const MINIMUM_INT64 = -(2n ** 63n);
const WIDE_TIMESTAMP = 2n ** 60n;

function getFiniteFloat32(value: number | null): number | null {
  if (value === null) return null;
  const rounded = Math.fround(value);
  return Number.isFinite(rounded) ? rounded : null;
}

export function normalizePartitionId(
  partitionId: PartitionWindowRow['partitionId']
): number | null {
  return partitionId === MISSING_PARTITION_ID ? null : partitionId;
}

export function getWindowObservation(row: PartitionWindowRow): number | null {
  return row.observationValidity === 0 ? null : getFiniteFloat32(row.value);
}

export function getOrderedTimestamp(timestamp: PartitionWindowRow['timestamp']) {
  return typeof timestamp === 'number' ? getFiniteFloat32(timestamp) : timestamp;
}

function compareTimestamps(
  left: PartitionWindowRow['timestamp'],
  right: PartitionWindowRow['timestamp']
): number {
  if (left === right) return 0;
  if (left === null) return 1;
  if (right === null) return -1;
  return left < right ? -1 : 1;
}

// Divide exact integer units by the output spacing. The quotient is at most 24 bits,
// so the final conversion to JS number does not introduce double rounding.
function roundTotal(units: bigint): number {
  const negative = units < 0n;
  const magnitude = negative ? -units : units;
  const spacing = 1n << BigInt(Math.max(0, magnitude.toString(2).length - 24));
  const quotient = magnitude / spacing;
  const twiceRemainder = 2n * (magnitude % spacing);
  const roundsUp = twiceRemainder > spacing || (twiceRemainder === spacing && quotient % 2n === 1n);
  const rounded = Math.fround(
    Number(quotient + BigInt(roundsUp)) * Number(spacing) * MINIMUM_FLOAT32
  );
  return negative ? -rounded : rounded;
}

/** Serial partition oracle. Input rows stay in place and only temporary row lists are sorted. */
export function evaluatePartitionWindows(
  rows: readonly PartitionWindowRow[],
  lagOffset = 1,
  leadOffset = 1
): PartitionWindowResult[] {
  const partitions = new Map<
    number | null,
    {
      sourceRow: number;
      timestamp: PartitionWindowRow['timestamp'];
      value: number | null;
    }[]
  >();
  for (const [sourceRow, row] of rows.entries()) {
    const partitionId = normalizePartitionId(row.partitionId);
    const partition = partitions.get(partitionId) ?? [];
    partition.push({
      sourceRow,
      timestamp: getOrderedTimestamp(row.timestamp),
      value: getWindowObservation(row)
    });
    partitions.set(partitionId, partition);
  }

  const result = new Array<PartitionWindowResult>(rows.length);
  for (const partition of partitions.values()) {
    partition.sort(
      (left, right) =>
        compareTimestamps(left.timestamp, right.timestamp) || left.sourceRow - right.sourceRow
    );
    let rank = 0;
    let seenValue = false;
    let total = 0n;
    for (const [position, row] of partition.entries()) {
      if (position === 0 || partition[position - 1].timestamp !== row.timestamp)
        rank = position + 1;
      if (row.value !== null) {
        // Scaling a finite binary32 by a power of two gives an exactly represented integer.
        total += BigInt(row.value / MINIMUM_FLOAT32);
        seenValue = true;
      }
      result[row.sourceRow] = [
        rank,
        partition[position - lagOffset]?.value ?? null,
        partition[position + leadOffset]?.value ?? null,
        seenValue ? roundTotal(total) : null
      ];
    }
  }
  return result;
}

export const FLOAT_ROWS: PartitionWindowRow[] = [
  {partitionId: 7, timestamp: 2, value: 5},
  {partitionId: 2, timestamp: null, value: 8},
  {partitionId: 7, timestamp: -0, value: null},
  {partitionId: 3, timestamp: 4, value: null},
  {partitionId: 7, timestamp: +0, value: 2},
  {partitionId: 7, timestamp: 2, value: -1},
  {partitionId: 2, timestamp: 1, value: 3},
  {partitionId: 7, timestamp: NaN, value: 4},
  {partitionId: 7, timestamp: Infinity, value: null},
  {partitionId: null, timestamp: 5, value: 11},
  {partitionId: null, timestamp: 2, value: -3},
  {partitionId: 7, timestamp: -Infinity, value: 6}
];

export const FLOAT_RESULTS: PartitionWindowResult[] = [
  [3, 2, -1, 7],
  [2, 3, null, 11],
  [1, null, 2, null],
  [1, null, null, null],
  [1, null, 5, 2],
  [3, 5, 4, 6],
  [1, null, 8, 3],
  [5, -1, null, 10],
  [5, 4, 6, 10],
  [2, -3, null, 8],
  [1, null, 11, -3],
  [5, null, null, 16]
];

export const WORD_ROWS: PartitionWindowRow[] = [
  {partitionId: 1, timestamp: MAXIMUM_INT64, value: 4},
  {partitionId: 1, timestamp: WIDE_TIMESTAMP + 1n, value: 2},
  {partitionId: 1, timestamp: MINIMUM_INT64, value: 1},
  {partitionId: 1, timestamp: null, nullTimestampPayload: MAXIMUM_INT64, value: 9},
  {partitionId: 1, timestamp: WIDE_TIMESTAMP, value: 3},
  {partitionId: 1, timestamp: WIDE_TIMESTAMP + 1n, value: null},
  {partitionId: 1, timestamp: -1n, value: -4},
  {partitionId: 1, timestamp: 0n, value: 8},
  {partitionId: 2, timestamp: null, value: 7},
  {partitionId: 1, timestamp: null, nullTimestampPayload: -2n, value: 12}
];

export const WORD_RESULTS: PartitionWindowResult[] = [
  [7, null, 9, 14],
  [5, 3, null, 10],
  [1, null, -4, 1],
  [8, 4, 12, 23],
  [4, 8, 2, 8],
  [5, 2, 4, 10],
  [2, 1, 8, -3],
  [3, -4, 3, 5],
  [1, null, null, 7],
  [8, 9, null, 35]
];

export const MASKED_OBSERVATION_ROWS: PartitionWindowRow[] = [
  {partitionId: 1, timestamp: 1, value: 99, observationValidity: 0},
  {partitionId: 1, timestamp: 2, value: 2, observationValidity: 7}
];

export const MASKED_OBSERVATION_RESULTS: PartitionWindowResult[] = [
  [1, null, 2, null],
  [2, null, null, 2]
];

export const NULL_PARTITION_ROWS: PartitionWindowRow[] = [
  {partitionId: null, timestamp: 1, value: 2},
  {partitionId: MISSING_PARTITION_ID, timestamp: 2, value: 3}
];

export const NULL_PARTITION_RESULTS: PartitionWindowResult[] = [
  [1, null, 3, 2],
  [2, 2, null, 5]
];

const CANCELLATION_VALUES = [
  MAXIMUM_FLOAT32,
  MAXIMUM_FLOAT32,
  -MAXIMUM_FLOAT32,
  -MAXIMUM_FLOAT32,
  -MAXIMUM_FLOAT32,
  -MAXIMUM_FLOAT32,
  MAXIMUM_FLOAT32,
  MAXIMUM_FLOAT32,
  MINIMUM_FLOAT32,
  -MINIMUM_FLOAT32,
  1,
  2 ** -24,
  MINIMUM_FLOAT32
];

export const EXACT_TOTAL_ROWS: PartitionWindowRow[] = [
  ...CANCELLATION_VALUES.map((value, timestamp) => ({partitionId: 1, timestamp, value})),
  ...[MAXIMUM_FLOAT32, 2 ** 103, -(2 ** 103)].map((value, timestamp) => ({
    partitionId: 2,
    timestamp,
    value
  }))
];

export const EXACT_TOTALS = [
  MAXIMUM_FLOAT32,
  Infinity,
  MAXIMUM_FLOAT32,
  0,
  -MAXIMUM_FLOAT32,
  -Infinity,
  -MAXIMUM_FLOAT32,
  0,
  MINIMUM_FLOAT32,
  0,
  1,
  1,
  1 + 2 ** -23,
  MAXIMUM_FLOAT32,
  Infinity,
  MAXIMUM_FLOAT32
];
