// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {KeplerGroupByOperation} from '../src/aggregation/kepler-group-by';

export type GroupByFixture = {
  key: readonly number[];
  keyValidity: readonly number[];
  values: readonly number[];
  validity?: readonly number[];
  dictionaryCount: number;
  keyWindow?: {start: number; capacity: number};
  chunkLengths: readonly number[];
  valueChunkLengths?: readonly number[];
  secondaryMeasure?: {values: readonly number[]; validity: readonly number[]};
};

export const groupByFixtures = {
  mixed: {
    key: [2, 99, 0, 2, 1, 0, 97],
    keyValidity: [1, 0, 1, 3, 1, 1, 0],
    values: [4, 8, NaN, 6, NaN, 3, 12],
    validity: [1, 2, 0, 1, 0, 1, 1],
    dictionaryCount: 4,
    chunkLengths: [2, 0, 5]
  },
  allNull: {
    key: [13, 99, 12, 0],
    keyValidity: [0, 0, 0, 0],
    values: [7, NaN, Infinity, 3],
    validity: [1, 0, 0, 1],
    dictionaryCount: 0,
    chunkLengths: [1, 3]
  },
  nonfiniteWindow: {
    key: [4, 0, 2, 2, 0, 4, 1],
    keyValidity: [1, 1, 1, 1, 1, 0, 1],
    values: [NaN, Infinity, 3, 7, NaN, 5, -Infinity],
    validity: [1, 1, 1, 1, 0, 1, 1],
    dictionaryCount: 4,
    keyWindow: {start: 2, capacity: 3},
    chunkLengths: [3, 4]
  },
  signedZeros: {
    key: [1, 0, 0],
    keyValidity: [1, 1, 1],
    values: [-0, 0, -0],
    validity: [1, 1, 1],
    dictionaryCount: 3,
    chunkLengths: [3]
  },
  largestWindowSlot: {
    key: [0, 0xfffffffe, 0],
    keyValidity: [0, 1, 0],
    values: [6, 3, 2],
    dictionaryCount: 0xffffffff,
    keyWindow: {start: 0xfffffffe, capacity: 2},
    chunkLengths: [3]
  },
  empty: {
    key: [],
    keyValidity: [],
    values: [],
    validity: [],
    dictionaryCount: 2,
    chunkLengths: [0]
  }
} satisfies Record<string, GroupByFixture>;

export const admittedNonfiniteGroup = {
  key: [1, 88, 1, 0, 9],
  keyValidity: [0, 0, 0, 0, 0],
  values: [5, -100, 100, NaN, Infinity],
  validity: [1, 0, 0, 1, 1],
  secondaryMeasure: {values: [-10, -3, -40, 9, 120], validity: [0, 1, 1, 0, 0]},
  dictionaryCount: 2,
  chunkLengths: [2, 3]
} satisfies GroupByFixture;

/** First-insertion Map order and scalar reductions are independent of the GPU's dense sort. */
export function referenceGroupBy(
  fixture: GroupByFixture,
  operations: readonly KeplerGroupByOperation[]
) {
  const {key, keyValidity, validity, dictionaryCount} = fixture;
  const isPresent = (row: number) => validity === undefined || validity[row] !== 0;
  const values = Float32Array.from(fixture.values);
  const {start, capacity} = fixture.keyWindow ?? {start: 0, capacity: dictionaryCount + 1};
  const groups = new Map<number, {firstRow: number; count: number; finiteValues: number[]}>();
  let invalidKeyCount = 0;
  for (const [row, storedKey] of key.entries()) {
    const slot = keyValidity[row] ? storedKey : dictionaryCount;
    if (keyValidity[row] && slot >= dictionaryCount) {
      invalidKeyCount++;
      continue;
    }
    if (slot < start || slot >= start + capacity) continue;
    let group = groups.get(slot);
    if (!group) {
      group = {firstRow: row, count: 0, finiteValues: []};
      groups.set(slot, group);
    }
    group.count++;
    if (isPresent(row) && Number.isFinite(values[row])) group.finiteValues.push(values[row]);
  }
  // Nonfinite input diagnostics cover the source even across excluded rows and count a field once.
  const nonfiniteInputCount = operations.some(operation => operation !== 'count')
    ? values.reduce(
        (count, value, row) => count + Number(isPresent(row) && !Number.isFinite(value)),
        0
      )
    : 0;
  let nonfiniteOutputCount = 0;
  const measures = operations.map(operation => {
    const output = Array.from(groups.values(), ({count, finiteValues}) => {
      if (operation === 'count') return count;
      if (!finiteValues.length) return NaN;
      if (operation === 'min') return Math.min(...finiteValues);
      if (operation === 'max') return Math.max(...finiteValues);
      // The portable parity fixtures use exact sums. The GPU's overflowing reductions are
      // compared with the direct route separately because a shader may return a finite word.
      const sum = finiteValues.reduce((total, value) => Math.fround(total + value), 0);
      const result = operation === 'sum' ? sum : Math.fround(sum / finiteValues.length);
      if (Number.isFinite(result)) return result;
      nonfiniteOutputCount++;
      return NaN;
    });
    return {values: output, validity: output.map(value => Number(Number.isFinite(value)))};
  });
  return {
    keys: Array.from(groups.keys(), slot => slot - start),
    keyValidity: Array.from(groups.keys(), slot => Number(slot !== dictionaryCount)),
    firstRows: Array.from(groups.values(), group => group.firstRow),
    measures,
    status: [groups.size, invalidKeyCount, nonfiniteInputCount, nonfiniteOutputCount]
  };
}

export function floatWords(values: readonly number[]): number[] {
  return Array.from(new Uint32Array(Float32Array.from(values).buffer));
}
