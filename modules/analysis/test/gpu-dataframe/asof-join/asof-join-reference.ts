// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const MISSING_ROW = 0xffffffff;
export const MINIMUM_TIME = -(1n << 63n);
export const MAXIMUM_TIME = (1n << 63n) - 1n;

const LARGE_TIME = 1n << 55n;

export type AsOfJoinSide<Time extends number | bigint> = {
  timestamps: readonly Time[];
  groupIds?: readonly number[];
  mask?: readonly number[];
  sourceIds?: readonly number[];
};

/** Independent time-ordered merge with one forward cursor and a map of each group's last row. */
export function mergeAsOf<Time extends number | bigint>(
  left: AsOfJoinSide<Time>,
  right: AsOfJoinSide<Time>,
  tolerance?: Time
) {
  const leftRows = getEligibleRows(left).sort(compareRowsByTime);
  const rightRows = getEligibleRows(right).sort(compareRowsByTime);
  const lastByGroup = new Map<number, (typeof rightRows)[number]>();
  const matches = left.timestamps.map(() => MISSING_ROW);
  let nextRight = 0;
  for (const query of leftRows) {
    while (nextRight < rightRows.length && rightRows[nextRight].time <= query.time) {
      const row = rightRows[nextRight];
      lastByGroup.set(row.groupId, row);
      nextRight++;
    }
    const candidate = lastByGroup.get(query.groupId);
    if (candidate && isWithinTolerance(query.time, candidate.time, tolerance)) {
      matches[query.index] = candidate.index;
    }
  }
  return {
    rightRows: matches,
    validity: matches.map(row => Number(row !== MISSING_ROW)),
    leftIds: left.sourceIds ? [...left.sourceIds] : undefined,
    rightIds: right.sourceIds
      ? matches.map(row => (row === MISSING_ROW ? MISSING_ROW : right.sourceIds![row]))
      : undefined,
    count: left.timestamps.length
  };
}

function getEligibleRows<Time extends number | bigint>(side: AsOfJoinSide<Time>) {
  return side.timestamps
    .map((time, index) => ({
      index,
      time: typeof time === 'number' ? Math.fround(time) : time,
      groupId: side.groupIds?.[index] ?? 0
    }))
    .filter(
      ({index, time, groupId}) =>
        (side.mask?.[index] ?? 1) !== 0 &&
        groupId !== MISSING_ROW &&
        (typeof time === 'bigint' || Number.isFinite(time))
    );
}

function compareRowsByTime(
  first: {time: number | bigint; index: number},
  second: {time: number | bigint; index: number}
): number {
  return first.time < second.time ? -1 : first.time > second.time ? 1 : first.index - second.index;
}

function isWithinTolerance(
  left: number | bigint,
  right: number | bigint,
  tolerance: number | bigint | undefined
): boolean {
  if (tolerance === undefined) return true;
  if (typeof left === 'bigint' && typeof right === 'bigint' && typeof tolerance === 'bigint') {
    return left - right <= tolerance;
  }
  const limit = Math.fround(Number(tolerance));
  if (!Number.isFinite(limit) || limit < 0) return false;
  return (
    getBinary32Units(Number(left)) - getBinary32Units(Number(right)) <= getBinary32Units(limit)
  );
}

/** Every finite binary32 value is a signed integer multiple of the minimum positive subnormal. */
function getBinary32Units(value: number): bigint {
  const buffer = new ArrayBuffer(4);
  const view = new DataView(buffer);
  view.setFloat32(0, value);
  const bits = view.getUint32(0);
  const exponent = (bits >>> 23) & 0xff;
  const significand = (bits & 0x7fffff) + (exponent === 0 ? 0 : 0x800000);
  const magnitude = BigInt(significand) << BigInt(Math.max(0, exponent - 1));
  return bits >>> 31 === 0 ? magnitude : -magnitude;
}

export const MAXIMUM_FLOAT_TIME = (2 - 2 ** -23) * 2 ** 127;
export const MINIMUM_FLOAT_TICK = 2 ** -149;

export const FLOAT_BOUNDARY_LEFT: AsOfJoinSide<number> = {
  timestamps: [1, 1, MAXIMUM_FLOAT_TIME, 1, MINIMUM_FLOAT_TICK, 2 * MINIMUM_FLOAT_TICK, 2, -1],
  groupIds: [0, 1, 2, 3, 4, 4, 5, 6]
};
export const FLOAT_BOUNDARY_RIGHT: AsOfJoinSide<number> = {
  timestamps: [-MAXIMUM_FLOAT_TIME, -2, -(2 ** -25), -MINIMUM_FLOAT_TICK, 0, 0, 1],
  groupIds: [2, 6, 0, 3, 1, 4, 5]
};

export const FLOAT_LEFT: AsOfJoinSide<number> = {
  timestamps: [7, -0, 3, 5, 4, 100, 9, 0, 0.5, 2.25, NaN, 20, 5, 8, -1],
  groupIds: [6, 4, 4, 4, 5, 8, 6, 4, 6, 4, 4, MISSING_ROW, 4, 6, 4],
  mask: [1, 1, 1, 0, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1],
  sourceIds: [91, 82, 73, 64, 55, 46, 37, 28, 19, 10, 11, 22, 33, 44, 55]
};

export const FLOAT_RIGHT: AsOfJoinSide<number> = {
  timestamps: [NaN, -0, 0, 2.25, 2.25, 5, 1, 7, Infinity, 4, 99],
  groupIds: [4, 4, 4, 4, 4, 4, 6, 6, 6, MISSING_ROW, 8],
  mask: [1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0],
  sourceIds: [41, 77, MISSING_ROW, 90, 4, 56, 6, 34, 3, 8, 12]
};

export const FLOAT_MATCHES = [
  7,
  2,
  3,
  MISSING_ROW,
  MISSING_ROW,
  MISSING_ROW,
  MISSING_ROW,
  2,
  MISSING_ROW,
  3,
  MISSING_ROW,
  MISSING_ROW,
  5,
  MISSING_ROW,
  MISSING_ROW
];

export const WORD_LEFT: AsOfJoinSide<bigint> = {
  timestamps: [
    LARGE_TIME + 1n,
    LARGE_TIME,
    LARGE_TIME - 1n,
    -4294967296n,
    -2n,
    -1n,
    0n,
    MINIMUM_TIME,
    MAXIMUM_TIME,
    1n,
    LARGE_TIME + 3n,
    LARGE_TIME - 2n,
    MINIMUM_TIME + 1n,
    MAXIMUM_TIME - 1n,
    8589934592n
  ]
};

export const WORD_RIGHT: AsOfJoinSide<bigint> = {
  timestamps: [
    MINIMUM_TIME,
    -4294967297n,
    -1n,
    -1n,
    0n,
    8589934591n,
    LARGE_TIME - 1n,
    LARGE_TIME,
    LARGE_TIME,
    LARGE_TIME + 2n,
    MAXIMUM_TIME
  ],
  mask: [1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1]
};

export const WORD_MATCHES = [
  8,
  8,
  6,
  1,
  MISSING_ROW,
  2,
  4,
  0,
  10,
  4,
  9,
  MISSING_ROW,
  0,
  MISSING_ROW,
  5
];
