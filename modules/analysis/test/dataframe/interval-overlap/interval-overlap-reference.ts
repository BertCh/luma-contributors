// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** The CPU fixture represents null endpoints independently of their eventual GPU mask. */
export type Interval = {
  start: bigint | null;
  end: bigint | null;
  sourceId: number;
  mask?: number;
};

export type Pair = readonly [leftRow: number, rightRow: number];

const EPOCH = 1n << 53n;
const MINIMUM_TIME = -(1n << 63n);
const MAXIMUM_TIME = (1n << 63n) - 1n;
const WORD_BOUNDARY = 1n << 32n;

export const LEFT_INTERVALS: readonly Interval[] = [
  {start: EPOCH + 1n, end: EPOCH + 3n, sourceId: 100},
  {start: -2n, end: 2n, sourceId: 101},
  {start: EPOCH, end: EPOCH + 1n, sourceId: 102, mask: 3},
  {start: EPOCH + 1n, end: EPOCH + 1n, sourceId: 103},
  {start: EPOCH + 2n, end: null, sourceId: 104},
  {start: EPOCH + 5n, end: EPOCH + 4n, sourceId: 105},
  {start: MINIMUM_TIME, end: MINIMUM_TIME + 2n, sourceId: 106},
  {start: MAXIMUM_TIME - 2n, end: MAXIMUM_TIME, sourceId: 107},
  {start: WORD_BOUNDARY - 1n, end: WORD_BOUNDARY + 1n, sourceId: 108}
];

export const RIGHT_INTERVALS: readonly Interval[] = [
  {start: EPOCH + 1n, end: EPOCH + 2n, sourceId: 200},
  {start: EPOCH + 3n, end: EPOCH + 4n, sourceId: 201},
  {start: EPOCH - 1n, end: EPOCH + 2n, sourceId: 202},
  {start: 0n, end: 3n, sourceId: 203},
  {start: EPOCH + 2n, end: EPOCH + 6n, sourceId: 204},
  {start: EPOCH + 2n, end: EPOCH + 2n, sourceId: 205},
  {start: null, end: 2n, sourceId: 206},
  {start: MINIMUM_TIME + 1n, end: MINIMUM_TIME + 3n, sourceId: 207},
  {start: MAXIMUM_TIME - 1n, end: MAXIMUM_TIME, sourceId: 208},
  {start: MAXIMUM_TIME, end: MAXIMUM_TIME, sourceId: 209},
  {start: WORD_BOUNDARY, end: WORD_BOUNDARY + 2n, sourceId: 210},
  {start: EPOCH + 1n, end: EPOCH + 4n, sourceId: 0xffffffff},
  {start: EPOCH + 2n, end: EPOCH + 1n, sourceId: 212},
  {start: -3n, end: 0n, sourceId: 213},
  {start: -1n, end: 1n, sourceId: 214}
];

export const EXPECTED_PAIRS: readonly Pair[] = [
  [0, 0],
  [0, 11],
  [0, 4],
  [1, 14],
  [1, 3],
  [6, 7],
  [7, 8],
  [8, 10],
  [2, 2],
  [0, 2],
  [1, 13]
];

/** Cartesian bigint oracle. Intersect each pair directly, then sort by the public output order. */
export function intersectIntervals(
  left: readonly Interval[],
  right: readonly Interval[],
  capacity: number
) {
  let maskedCount = 0;
  let emptyCount = 0;
  let invalidCount = 0;
  const usableRows = (intervals: readonly Interval[]) =>
    intervals.flatMap(({start, end, mask}, row) => {
      if (mask === 0 || start === null || end === null) maskedCount++;
      else if (start === end) emptyCount++;
      else if (start > end) invalidCount++;
      else return [{start, end, row}];
      return [];
    });
  const leftRows = usableRows(left);
  const rightRows = usableRows(right);
  const matches: {pair: Pair; ownerOrder: number; oppositeStart: bigint; oppositeRow: number}[] =
    [];
  for (const leftInterval of leftRows) {
    for (const rightInterval of rightRows) {
      const laterStart =
        leftInterval.start > rightInterval.start ? leftInterval.start : rightInterval.start;
      const earlierEnd =
        leftInterval.end < rightInterval.end ? leftInterval.end : rightInterval.end;
      if (laterStart >= earlierEnd) continue;
      const leftOwns = leftInterval.start <= rightInterval.start;
      const opposite = leftOwns ? rightInterval : leftInterval;
      matches.push({
        pair: [leftInterval.row, rightInterval.row],
        ownerOrder: leftOwns ? leftInterval.row : left.length + rightInterval.row,
        oppositeStart: opposite.start,
        oppositeRow: opposite.row
      });
    }
  }
  matches.sort(
    (first, second) =>
      first.ownerOrder - second.ownerOrder ||
      compareTime(first.oppositeStart, second.oppositeStart) ||
      first.oppositeRow - second.oppositeRow
  );
  const pairs = matches.slice(0, capacity).map(match => match.pair);
  return {
    pairs,
    status: {
      count: pairs.length,
      requiredCount: matches.length,
      overflow: Number(matches.length > capacity),
      complete: Number(matches.length <= capacity),
      maskedCount,
      emptyCount,
      invalidCount
    }
  };
}

function compareTime(first: bigint, second: bigint): number {
  if (first < second) return -1;
  return Number(first > second);
}
