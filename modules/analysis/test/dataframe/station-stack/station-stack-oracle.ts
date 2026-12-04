// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Original synthetic thermometer readings; order is the source table's arrival order. */
export const STATION_COUNT = 3;
export const PERIOD_COUNT = 5;
export const PERIOD_ORIGIN = (1n << 55n) - 8n;
export const PERIOD_WIDTH = 8n;
export const MISSING_SLOT = 0xffffffff;
const FLOAT32_MAXIMUM = 2 ** 128 - 2 ** 104;

export type Observation = {
  station: number;
  timestamp: bigint;
  value: number;
  mask: number;
};
export type DuplicatePolicy = 'mean' | 'first' | 'last';

export const OBSERVATIONS: readonly Observation[] = [
  [1, 19, 30, 1],
  [0, 9, 6, 1],
  [0, 0, 2, 1],
  [1, 8, 10, 1],
  [0, 8, 4, 1],
  [0, 11, 8, 1],
  [1, 24, 40, 1],
  [0, 24, 12, 1],
  [0, 35, 16, 1],
  [0, -1, 100, 1],
  [1, 40, 100, 1],
  [1, 2, 99, 0],
  [0, 17, NaN, 1],
  [1, 17, Infinity, 1],
  [3, 0, 88, 1],
  [0, 11, 10, 1],
  [MISSING_SLOT, 40, NaN, 1],
  [1, 32, 0, 2],
  [1, 12, -Infinity, 1],
  [0, 12, -200, 0]
].map(([station, offset, value, mask]) => ({
  station,
  timestamp: PERIOD_ORIGIN + BigInt(offset),
  value,
  mask
}));

/**
 * Independent table pivot. Materialize declared station/interval pairs, then filter the original
 * table per interval using direct bigint endpoint comparisons. Melt by joining each original row
 * with the pivoted cell containing its original row number.
 */
export function pivotAndMeltStations(
  observations: readonly Observation[],
  duplicates: DuplicatePolicy,
  windowLength: number,
  lag: number
) {
  const table = Array.from({length: STATION_COUNT}, (_, station) =>
    Array.from({length: PERIOD_COUNT}, (_, period) => {
      const lower = PERIOD_ORIGIN + BigInt(period) * PERIOD_WIDTH;
      const upper = lower + PERIOD_WIDTH;
      const members = observations
        .map((observation, row) => ({...observation, row}))
        .filter(
          observation =>
            observation.station === station &&
            observation.timestamp >= lower &&
            observation.timestamp < upper &&
            observation.mask !== 0 &&
            Number.isFinite(observation.value)
        );
      let value = NaN;
      if (members.length && duplicates === 'mean') {
        value = Math.fround(
          members.reduce((sum, observation) => sum + observation.value, 0) / members.length
        );
      } else if (members.length) {
        // Stable sort preserves arrival order among equal exact times in either direction.
        members.sort((left, right) => {
          const order =
            left.timestamp < right.timestamp ? -1 : Number(left.timestamp > right.timestamp);
          return duplicates === 'first' ? order : -order;
        });
        value = members[0].value;
      }
      return {value, rows: members.map(observation => observation.row)};
    })
  );
  const cells = table.flat();
  const rowSlots = observations.map((_, row) => {
    const slot = cells.findIndex(cell => cell.rows.includes(row));
    return slot < 0 ? MISSING_SLOT : slot;
  });
  const rolling = table.flatMap(station =>
    station.map((_, period) => {
      if (period + 1 < windowLength) return NaN;
      const window = station.slice(period + 1 - windowLength, period + 1);
      return Math.fround(window.reduce((sum, cell) => sum + cell.value, 0) / windowLength);
    })
  );
  const lagValues = table.flatMap(station =>
    station.map((_, period) => station[period - lag]?.value ?? NaN)
  );
  const differences = cells.map((cell, slot) => {
    const earlier = lagValues[slot];
    const difference = Math.fround(cell.value - earlier);
    if (Math.sign(cell.value) !== Math.sign(earlier)) {
      const larger = Math.max(Math.abs(cell.value), Math.abs(earlier));
      const smaller = Math.min(Math.abs(cell.value), Math.abs(earlier));
      if (larger > FLOAT32_MAXIMUM / 2 && smaller > FLOAT32_MAXIMUM - larger) return NaN;
    }
    return Number.isFinite(difference) ? difference : NaN;
  });
  return {
    values: cells.map(cell => cell.value),
    validCount: cells.map(cell => cell.rows.length),
    validity: cells.map(cell => Number(cell.rows.length > 0)),
    rowSlots,
    invalidCount: observations.filter(
      (observation, row) => observation.mask !== 0 && rowSlots[row] === MISSING_SLOT
    ).length,
    rolling,
    rowRolling: rowSlots.map(slot => rolling[slot] ?? NaN),
    lagValues,
    differences
  };
}

export function packObservationTimestamps(observations: readonly Observation[]): Uint32Array {
  return Uint32Array.from(
    observations.flatMap(({timestamp}) => [
      Number(BigInt.asUintN(32, timestamp)),
      Number(BigInt.asUintN(32, timestamp >> 32n))
    ])
  );
}
