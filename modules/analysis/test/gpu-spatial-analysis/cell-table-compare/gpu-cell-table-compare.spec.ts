// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUCellAggregation} from '../../../src/gpu-spatial-analysis/cell-aggregation/index';
import type {GPUCellTable} from '../../../src/gpu-spatial-analysis/cell-aggregation/cell-table';
import {GPUCellTableCompare} from '../../../src/gpu-spatial-analysis/cell-table-compare/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {
  aggregateCellsOnCPU,
  getQuadbinPointKeys,
  joinCellKey,
  splitCellKey
} from '../cell-aggregation/cell-aggregation-oracle';
import {createPointPositions, createRandom} from '../cell-aggregation/cell-aggregation-points';
import {
  compareCellTablesOnCPU,
  type CompareInputCell,
  type CompareResult
} from './cell-table-compare-oracle';
import {requireTestDevice} from '../../utils/require-test-device';

const SUM_SCALE = 65536;
const EMPTY_KEY = 0xffffffff;

/**
 * Tolerances. `delta`, keys, presence, before and after are bit exact. Ratio, percent change and
 * the Poisson z-score divide in f32 (WGSL allows a few ULP of error), so they use 1e-5 relative.
 * The standardized z-score also depends on an f32 reduction whose multiply-adds a compiler may
 * fuse, so it uses 1e-3 relative.
 */
const DIVISION_TOLERANCE = 1e-5;
const STANDARDIZED_TOLERANCE = 1e-3;

type Measure = 'count' | 'sum';
type ZScore = 'poisson' | 'standardized';

class Fixture {
  readonly buffers: Buffer[] = [];
  constructor(readonly device: Device) {}

  input(values: Float32Array | Uint32Array): Buffer {
    const buffer = createInputBuffer(this.device, values);
    this.buffers.push(buffer);
    return buffer;
  }

  output(length: number): Buffer {
    const buffer = createOutputBuffer(this.device, length);
    this.buffers.push(buffer);
    return buffer;
  }

  destroy(): void {
    for (const buffer of this.buffers) {
      buffer.destroy();
    }
  }
}

/** Input table buffers of a fixed capacity; tail rows hold garbage that `count` must hide. */
type InputTable = {
  capacity: number;
  cells: Buffer;
  rowCount: Buffer;
  fixedPointSum: Buffer;
  count: Buffer;
  overflow: Buffer;
  candidateOverflow: Buffer;
  sumOverflow: Buffer;
};

function createInputTable(fixture: Fixture, capacity: number): InputTable {
  return {
    capacity,
    cells: fixture.input(new Uint32Array(2 * capacity)),
    rowCount: fixture.input(new Uint32Array(capacity)),
    fixedPointSum: fixture.input(new Uint32Array(2 * capacity)),
    count: fixture.input(new Uint32Array(1)),
    overflow: fixture.input(new Uint32Array(1)),
    candidateOverflow: fixture.input(new Uint32Array(1)),
    sumOverflow: fixture.input(new Uint32Array(1))
  };
}

function writeInputTable(
  table: InputTable,
  rows: readonly CompareInputCell[],
  overflow = 0,
  candidateOverflow = 0
): void {
  const cells = new Uint32Array(2 * table.capacity);
  const counts = new Uint32Array(table.capacity);
  const sums = new Uint32Array(2 * table.capacity);
  for (let row = 0; row < table.capacity; row++) {
    const entry = rows[row];
    // Past `count`, a decoy key and values that must never be read.
    const key = entry ? entry.key : BigInt(row + 1);
    const [low, high] = splitCellKey(key);
    cells[2 * row] = low;
    cells[2 * row + 1] = high;
    counts[row] = entry ? entry.count : 777;
    const [sumLow, sumHigh] = splitCellKey(BigInt.asUintN(64, entry ? entry.sum : 99n));
    sums[2 * row] = sumLow;
    sums[2 * row + 1] = sumHigh;
  }
  table.cells.write(cells);
  table.rowCount.write(counts);
  table.fixedPointSum.write(sums);
  table.count.write(new Uint32Array([rows.length]));
  table.overflow.write(new Uint32Array([overflow]));
  table.candidateOverflow.write(new Uint32Array([candidateOverflow]));
}

function importInputTable(graph: GPUCommandGraph, name: string, table: InputTable): GPUCellTable {
  const {capacity} = table;
  return {
    cells: importGraphBuffer(graph, `${name}-cells`, table.cells, 'uint32x2', capacity),
    rowCount: importGraphBuffer(graph, `${name}-counts`, table.rowCount, 'uint32', capacity),
    fixedPointSum: importGraphBuffer(
      graph,
      `${name}-sums`,
      table.fixedPointSum,
      'uint32x2',
      capacity
    ),
    status: {
      count: importGraphBuffer(graph, `${name}-count`, table.count, 'uint32', 1),
      sumOverflow: importGraphBuffer(graph, `${name}-sum-overflow`, table.sumOverflow, 'uint32', 1),
      overflow: importGraphBuffer(graph, `${name}-overflow`, table.overflow, 'uint32', 1),
      candidateOverflow: importGraphBuffer(
        graph,
        `${name}-candidate-overflow`,
        table.candidateOverflow,
        'uint32',
        1
      )
    }
  };
}

type CompareBuffers = Record<
  | 'cells'
  | 'presence'
  | 'mask'
  | 'before'
  | 'after'
  | 'delta'
  | 'ratio'
  | 'percentChange'
  | 'zScore'
  | 'count'
  | 'overflow'
  | 'candidateOverflow'
  | 'sumOverflow'
  | 'total',
  Buffer
>;

function createCompareBuffers(
  fixture: Fixture,
  capacity: number,
  adjacentLossFlags = false
): CompareBuffers {
  const flags = adjacentLossFlags ? fixture.output(2) : undefined;
  return {
    cells: fixture.output(2 * capacity),
    presence: fixture.output(capacity),
    mask: fixture.output(capacity),
    before: fixture.output(capacity),
    after: fixture.output(capacity),
    delta: fixture.output(capacity),
    ratio: fixture.output(capacity),
    percentChange: fixture.output(capacity),
    zScore: fixture.output(capacity),
    count: fixture.output(1),
    overflow: flags ?? fixture.output(1),
    candidateOverflow: flags ?? fixture.output(1),
    sumOverflow: fixture.output(1),
    total: fixture.output(1)
  };
}

function importCompareOutput(
  graph: GPUCommandGraph,
  buffers: CompareBuffers,
  capacity: number,
  prefix = 'out'
) {
  const view = <Format extends 'uint32' | 'float32'>(
    name: keyof CompareBuffers,
    format: Format,
    length = capacity
  ) => importGraphBuffer(graph, `${prefix}-${name}`, buffers[name], format, length);
  const overflow = view('overflow', 'uint32', 1);
  return {
    cells: importGraphBuffer(graph, `${prefix}-cells`, buffers.cells, 'uint32x2', capacity),
    presence: view('presence', 'uint32'),
    mask: view('mask', 'uint32'),
    before: view('before', 'float32'),
    after: view('after', 'float32'),
    delta: view('delta', 'float32'),
    ratio: view('ratio', 'float32'),
    percentChange: view('percentChange', 'float32'),
    zScore: view('zScore', 'float32'),
    status: {
      count: view('count', 'uint32', 1),
      sumOverflow: view('sumOverflow', 'uint32', 1),
      overflow,
      candidateOverflow:
        buffers.overflow === buffers.candidateOverflow
          ? graph.createDataView(overflow.buffer, {format: 'uint32', length: 1, byteOffset: 4})
          : view('candidateOverflow', 'uint32', 1),
      requiredCount: view('total', 'uint32', 1)
    }
  };
}

type ActualCompare = {
  count: number;
  overflow: number;
  candidateOverflow: number;
  total: number;
  keys: bigint[];
  columns: Record<
    'presence' | 'before' | 'after' | 'delta' | 'ratio' | 'percentChange' | 'zScore',
    number[]
  >;
  tailIsEmpty: boolean;
};

async function readCompare(buffers: CompareBuffers, capacity: number): Promise<ActualCompare> {
  const [count] = await readUint32(buffers.count, 1);
  const [overflow] = await readUint32(buffers.overflow, 1);
  const adjacentLossFlags = buffers.overflow === buffers.candidateOverflow;
  const candidateWords = await readUint32(buffers.candidateOverflow, adjacentLossFlags ? 2 : 1);
  const candidateOverflow = candidateWords[adjacentLossFlags ? 1 : 0];
  const [total] = await readUint32(buffers.total, 1);
  const cells = await readUint32(buffers.cells, 2 * capacity);
  const presence = await readUint32(buffers.presence, capacity);
  const mask = await readUint32(buffers.mask, capacity);
  const floats = async (
    name: 'before' | 'after' | 'delta' | 'ratio' | 'percentChange' | 'zScore'
  ) => readFloat32(buffers[name], capacity);
  const columns = {
    presence,
    before: await floats('before'),
    after: await floats('after'),
    delta: await floats('delta'),
    ratio: await floats('ratio'),
    percentChange: await floats('percentChange'),
    zScore: await floats('zScore')
  };
  let tailIsEmpty = true;
  for (let row = 0; row < capacity; row++) {
    // The mask is 1 exactly on the union rows below count.
    tailIsEmpty &&= mask[row] === (row < count ? 1 : 0);
  }
  for (let row = count; row < capacity; row++) {
    tailIsEmpty &&=
      cells[2 * row] === EMPTY_KEY &&
      cells[2 * row + 1] === EMPTY_KEY &&
      presence[row] === 0 &&
      columns.before[row] === 0 &&
      columns.after[row] === 0 &&
      Number.isNaN(columns.delta[row]) &&
      Number.isNaN(columns.ratio[row]) &&
      Number.isNaN(columns.percentChange[row]) &&
      Number.isNaN(columns.zScore[row]);
  }
  return {
    count,
    overflow,
    candidateOverflow,
    total,
    keys: Array.from({length: count}, (_, row) => joinCellKey(cells[2 * row], cells[2 * row + 1])),
    columns,
    tailIsEmpty
  };
}

function expectClose(actual: number, expected: number, tolerance: number, label: string): void {
  if (Number.isNaN(expected)) {
    expect(actual, label).toBeNaN();
    return;
  }
  expect(Math.abs(actual - expected), `${label}: ${actual} vs ${expected}`).toBeLessThanOrEqual(
    tolerance * Math.abs(expected) + 1e-30
  );
}

function expectMatchesOracle(
  actual: ActualCompare,
  expected: CompareResult,
  zScore: ZScore,
  label: string
): void {
  expect(actual.total, `${label} total`).toBe(expected.total);
  expect(actual.count, `${label} count`).toBe(expected.rows.length);
  expect(actual.overflow, `${label} overflow`).toBe(expected.overflow ? 1 : 0);
  expect(actual.candidateOverflow, `${label} candidate overflow`).toBe(
    expected.candidateOverflow ? 1 : 0
  );
  expect(actual.tailIsEmpty, `${label} empty tail`).toBe(true);
  expect(actual.keys.map(String), `${label} keys`).toEqual(
    expected.rows.map(row => String(row.key))
  );
  const {columns} = actual;
  const zTolerance = zScore === 'poisson' ? DIVISION_TOLERANCE : STANDARDIZED_TOLERANCE;
  for (const [row, entry] of expected.rows.entries()) {
    expect(columns.presence[row], `${label} presence ${row}`).toBe(entry.presence);
    // Object.is also checks the sign of zero.
    for (const name of ['before', 'after', 'delta'] as const) {
      expect(Object.is(columns[name][row], entry[name]), `${label} ${name} ${row}`).toBe(true);
    }
    expectClose(columns.ratio[row], entry.ratio, DIVISION_TOLERANCE, `${label} ratio ${row}`);
    expectClose(
      columns.percentChange[row],
      entry.percentChange,
      DIVISION_TOLERANCE,
      `${label} percent ${row}`
    );
    expectClose(columns.zScore[row], entry.zScore, zTolerance, `${label} z ${row}`);
  }
}

type CompareFixture = {
  before: InputTable;
  after: InputTable;
  buffers: CompareBuffers;
  compiled: ReturnType<GPUCommandGraph['compile']>;
  graph: GPUCommandGraph;
  run(
    before: readonly CompareInputCell[],
    after: readonly CompareInputCell[],
    overflow?: [number, number],
    candidateOverflow?: [number, number]
  ): Promise<ActualCompare>;
};

function createCompareFixture(
  fixture: Fixture,
  props: {
    beforeCapacity: number;
    afterCapacity: number;
    capacity: number;
    measure: Measure;
    zScore?: ZScore;
    sumScale?: number;
    adjacentLossFlags?: boolean;
  }
): CompareFixture {
  const graph = new GPUCommandGraph(fixture.device, {
    id: 'cell-table-compare-graph'
  });
  const before = createInputTable(fixture, props.beforeCapacity);
  const after = createInputTable(fixture, props.afterCapacity);
  const buffers = createCompareBuffers(fixture, props.capacity, props.adjacentLossFlags);
  graph.add(
    new GPUCellTableCompare({
      before: importInputTable(graph, 'before', before),
      after: importInputTable(graph, 'after', after),
      measure: props.measure,
      sumScale: props.sumScale ?? SUM_SCALE,
      zScore: props.zScore,
      output: importCompareOutput(graph, buffers, props.capacity)
    })
  );
  const compiled = graph.compile();
  return {
    before,
    after,
    buffers,
    compiled,
    graph,
    async run(beforeRows, afterRows, overflow = [0, 0], candidateOverflow = [0, 0]) {
      writeInputTable(before, beforeRows, overflow[0], candidateOverflow[0]);
      writeInputTable(after, afterRows, overflow[1], candidateOverflow[1]);
      submitGraph(fixture.device, compiled, undefined);
      return readCompare(buffers, props.capacity);
    }
  };
}

const cell = (key: bigint, count: number, sum = 0n): CompareInputCell => ({
  key,
  count,
  sum
});

it('standardizes only retained keys and gives identical finite deltas a score of zero', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = new Fixture(device);
  const comparison = (capacity: number) =>
    createCompareFixture(fixture, {
      beforeCapacity: 1,
      afterCapacity: 3,
      capacity,
      measure: 'count',
      zScore: 'standardized'
    });
  const prefix = comparison(1);
  const full = comparison(3);
  try {
    const rows = [cell(1n, 1), cell(2n, 3)];
    const bounded = await prefix.run([], rows);
    expect([bounded.count, bounded.total, bounded.overflow]).toEqual([1, 2, 1]);
    expect(bounded.columns.zScore).toEqual([0]);
    const complete = await full.run([], rows);
    expect([complete.count, complete.total, complete.overflow]).toEqual([2, 2, 0]);
    expect(complete.columns.zScore.slice(0, 2)).toEqual([-1, 1]);
    const equal = await full.run(
      [],
      [1n, 2n, 3n].map(key => cell(key, 16_777_186))
    );
    expect(equal.columns.zScore).toEqual([0, 0, 0]);
  } finally {
    prefix.compiled.destroy();
    full.compiled.destroy();
    fixture.destroy();
  }
});

it('invalidates the whole standardized population when a retained delta overflows in another workgroup', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = new Fixture(device);
  const rowCount = 257;
  const compare = createCompareFixture(fixture, {
    beforeCapacity: rowCount,
    afterCapacity: rowCount,
    capacity: rowCount + 1,
    measure: 'sum',
    zScore: 'standardized',
    sumScale: 2 ** -126
  });
  try {
    const rows = Array.from({length: rowCount - 1}, (_, row) => cell(BigInt(row), 1));
    const lastKey = BigInt(rows.length);
    const before = [...rows, cell(lastKey, 1, -2n)];
    const after = [...rows, cell(lastKey, 1, 2n)];
    const overflowed = await compare.run(before, after);
    expect(overflowed.count).toBe(rowCount);
    expect(overflowed.columns.delta[0]).toBe(0);
    expect(overflowed.columns.delta[rowCount - 1]).toBe(Infinity);
    expect(overflowed.columns.zScore).toEqual(Array<number>(rowCount + 1).fill(NaN));

    const finite = await compare.run(before, before);
    expect(finite.columns.zScore).toEqual([...Array<number>(rowCount).fill(0), NaN]);
  } finally {
    compare.compiled.destroy();
    fixture.destroy();
  }
});

it('GPUCellTableCompare preserves full-width signed differences and near cancellation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = new Fixture(device);
  const cases = [
    {before: -(1n << 62n), after: 1n << 62n, delta: 2 ** 63},
    {before: 1n << 62n, after: -(1n << 62n), delta: -(2 ** 63)},
    {before: (1n << 63n) - 1n, after: -(1n << 63n), delta: -(2 ** 64)},
    {before: -(1n << 63n), after: (1n << 63n) - 1n, delta: 2 ** 64},
    {before: (1n << 62n) + 17n, after: (1n << 62n) + 20n, delta: 3},
    {before: -(1n << 62n) - 17n, after: -(1n << 62n) - 20n, delta: -3},
    {
      before: -(1n << 62n),
      after: (1n << 62n) + (1n << 39n) + (1n << 31n),
      delta: 2 ** 63 + 2 ** 40
    },
    {
      before: (1n << 62n) + (1n << 39n) + (1n << 31n),
      after: -(1n << 62n),
      delta: -(2 ** 63 + 2 ** 40)
    }
  ];
  for (const sumScale of [1, SUM_SCALE, 2 ** -60]) {
    const compare = createCompareFixture(fixture, {
      beforeCapacity: cases.length,
      afterCapacity: cases.length,
      capacity: cases.length,
      measure: 'sum',
      zScore: 'poisson',
      sumScale
    });
    try {
      const actual = await compare.run(
        cases.map(({before}, row) => cell(BigInt(row + 1), 1, before)),
        cases.map(({after}, row) => cell(BigInt(row + 1), 1, after))
      );
      expect(actual.overflow).toBe(0);
      expect(actual.count).toBe(cases.length);
      expect(actual.columns.delta).toEqual(cases.map(entry => entry.delta / sumScale));
      // The derived percentage must use the corrected delta as well.
      expect(actual.columns.percentChange[0]).toBeCloseTo(-200, 3);
      expect(actual.columns.percentChange[1]).toBeCloseTo(-200, 3);
    } finally {
      compare.compiled.destroy();
    }
  }
  fixture.destroy();
});

it('GPUCellTableCompare default sum scores remain finite for full-width opposite changes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = new Fixture(device);
  const minimum = -(1n << 63n);
  const maximum = (1n << 63n) - 1n;
  try {
    for (const sumScale of [1, SUM_SCALE]) {
      const compare = createCompareFixture(fixture, {
        beforeCapacity: 2,
        afterCapacity: 2,
        capacity: 3,
        measure: 'sum',
        sumScale
      });
      try {
        const actual = await compare.run(
          [cell(1n, 1, minimum), cell(2n, 1, maximum)],
          [cell(1n, 1, maximum), cell(2n, 1, minimum)]
        );
        expect(actual.columns.zScore.slice(0, 2)).toEqual([1, -1]);
        expect(actual.columns.zScore[2]).toBeNaN();
        const rewritten = await compare.run(
          [cell(1n, 1, 0n), cell(2n, 1, 0n)],
          [cell(1n, 1, 1n), cell(2n, 1, -1n)]
        );
        expect(rewritten.columns.zScore.slice(0, 2)).toEqual([1, -1]);
      } finally {
        compare.compiled.destroy();
      }
    }
  } finally {
    fixture.destroy();
  }
});

/** Ascending distinct random cells; keys span both words, some differ only in the high word. */
function createRandomTable(seed: number, rows: number, universe: number): CompareInputCell[] {
  const random = createRandom(seed);
  const keys = new Set<bigint>();
  while (keys.size < rows) {
    const slot = BigInt(Math.floor(random() * universe));
    // Every third slot shares its low word with another slot and differs in the high word only.
    const key = slot % 3n === 0n ? slot << 32n : (slot << 8n) | 0xa000000000000000n;
    keys.add(key);
  }
  return [...keys]
    .sort((left, right) => (left < right ? -1 : 1))
    .map(key => {
      const magnitude = BigInt(Math.floor(random() * 1e6));
      // Sums span signs and exceed 2^32 so both words and the sign matter.
      const sum = (random() < 0.5 ? -1n : 1n) * (magnitude << BigInt(Math.floor(random() * 30)));
      return cell(key, 1 + Math.floor(random() * 500), sum);
    });
}

type Scenario = {
  name: string;
  before: CompareInputCell[];
  after: CompareInputCell[];
};

function getScenarios(): Scenario[] {
  const interleavedBefore = [1n, 3n, 5n, 7n, 9n].map((key, i) =>
    cell(key, i + 1, BigInt(i * 1000 - 2000))
  );
  const interleavedAfter = [2n, 3n, 6n, 7n, 10n, 11n].map((key, i) =>
    cell(key, 10 - i, BigInt(i * 70000))
  );
  return [
    {
      name: 'disjoint',
      before: [cell(1n, 3), cell(2n, 4)],
      after: [cell(10n, 1), cell(11n, 9)]
    },
    {
      name: 'disjoint reversed',
      before: [cell(10n, 1), cell(11n, 9)],
      after: [cell(1n, 3), cell(2n, 4)]
    },
    {
      name: 'identical',
      before: [cell(4n, 5, 100n), cell(8n, 6, -7n)],
      after: [cell(4n, 5, 100n), cell(8n, 6, -7n)]
    },
    {name: 'interleaved', before: interleavedBefore, after: interleavedAfter},
    {name: 'before empty', before: [], after: [cell(5n, 2), cell(6n, 3)]},
    {name: 'after empty', before: [cell(5n, 2), cell(6n, 3)], after: []},
    {name: 'both empty', before: [], after: []},
    {
      name: 'high word only',
      before: [cell(7n, 1), cell((1n << 32n) | 7n, 2), cell(3n << 32n, 3)],
      after: [
        cell(7n, 4),
        cell((2n << 32n) | 7n, 5),
        cell(3n << 32n, 6),
        cell(0xfffffffen << 32n, 8)
      ]
    },
    {
      name: 'one and one',
      before: [cell(0n, 2, 1n << 40n)],
      after: [cell(0n, 5, (1n << 40n) + 1n)]
    },
    {
      name: 'random overlapping',
      before: createRandomTable(11, 700, 2000),
      after: createRandomTable(12, 900, 2000)
    },
    {
      name: 'large (more than 256 rows each)',
      before: createRandomTable(21, 3000, 6000),
      after: createRandomTable(22, 2500, 6000)
    }
  ];
}

for (const [measure, zScore] of [
  ['count', 'poisson'],
  ['sum', 'standardized'],
  ['count', 'standardized'],
  ['sum', 'poisson']
] as const) {
  it(`GPUCellTableCompare ${measure} measure with ${zScore} z-score matches the CPU oracle`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const fixture = new Fixture(device);
    // Table and union capacities are larger than every scenario, so the tails are exercised.
    const scenarios = getScenarios();
    const maximumRows = 6000;
    const compare = createCompareFixture(fixture, {
      beforeCapacity: 3100,
      afterCapacity: 2600,
      capacity: maximumRows,
      measure,
      zScore
    });
    for (const scenario of scenarios) {
      const actual = await compare.run(scenario.before, scenario.after);
      const expected = compareCellTablesOnCPU(scenario.before, scenario.after, {
        measure,
        sumScale: SUM_SCALE,
        zScore,
        capacity: maximumRows
      });
      expectMatchesOracle(actual, expected, zScore, `${measure}/${scenario.name}`);
    }
    compare.compiled.destroy();
    fixture.destroy();
  });
}

it('GPUCellTableCompare Poisson z-score of sums is NaN where before + after is not positive', async () => {
  // Math review cells-joins-05. The statistic delta / sqrt(before + after) is a count statistic.
  // Expected values are worked by hand, not taken from the CPU oracle.
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = new Fixture(device);
  const compare = createCompareFixture(fixture, {
    beforeCapacity: 8,
    afterCapacity: 8,
    capacity: 8,
    measure: 'sum',
    zScore: 'poisson'
  });
  const scaled = (value: number) => BigInt(value * SUM_SCALE);
  const sums: [before: number, after: number, zScore: number][] = [
    // 7 / sqrt(25).
    [9, 16, 1.4],
    // sqrt(-2) has no value.
    [-3, 1, Number.NaN],
    // The denominator is 0 while the sums differ by 10: the old kernel wrote 0.
    [-5, 5, Number.NaN],
    // Both zero: defined as 0.
    [0, 0, 0],
    // Equal negative sums: the denominator is negative.
    [-7, -7, Number.NaN],
    // -4 / sqrt(4).
    [4, 0, -2]
  ];
  const actual = await compare.run(
    sums.map(([before], row) => cell(BigInt(row + 1), 1, scaled(before))),
    sums.map(([, after], row) => cell(BigInt(row + 1), 1, scaled(after)))
  );
  expect(actual.count).toBe(sums.length);
  for (const [row, [before, after, zScore]] of sums.entries()) {
    expect(actual.columns.before[row], `before ${row}`).toBe(before);
    expect(actual.columns.after[row], `after ${row}`).toBe(after);
    expectClose(actual.columns.zScore[row], zScore, DIVISION_TOLERANCE, `z ${row}`);
  }
  compare.compiled.destroy();
  fixture.destroy();
});

it('GPUCellTableCompare bounds the union and keeps input loss separate', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = new Fixture(device);
  const before = createRandomTable(31, 300, 900);
  const after = createRandomTable(32, 300, 900);
  for (const measure of ['count', 'sum'] as const) {
    const zScore = measure === 'count' ? 'poisson' : 'standardized';
    for (const capacity of [1, 7, 256, 400, 1000]) {
      const compare = createCompareFixture(fixture, {
        beforeCapacity: 300,
        afterCapacity: 300,
        capacity,
        measure,
        zScore
      });
      const actual = await compare.run(before, after);
      const expected = compareCellTablesOnCPU(before, after, {
        measure,
        sumScale: SUM_SCALE,
        zScore,
        capacity
      });
      expect(expected.overflow).toBe(capacity < expected.total);
      expectMatchesOracle(actual, expected, zScore, `${measure}/capacity ${capacity}`);
      compare.compiled.destroy();
    }
  }
  // An overflowed input table raises candidateOverflow, while final capacity still fits.
  const compare = createCompareFixture(fixture, {
    beforeCapacity: 4,
    afterCapacity: 4,
    capacity: 16,
    measure: 'count',
    zScore: 'poisson'
  });
  for (const flags of [
    [1, 0],
    [0, 1],
    [0, 0]
  ] as [number, number][]) {
    const actual = await compare.run([cell(1n, 1)], [cell(2n, 2)], flags);
    expect(actual.overflow).toBe(0);
    expect(actual.candidateOverflow).toBe(flags[0] | flags[1]);
    expect(actual.count).toBe(2);
    expect(actual.total).toBe(2);
  }
  compare.compiled.destroy();
  fixture.destroy();
});

it.each([
  false,
  true
])('GPUCellTableCompare keeps source loss separate with one retained cell and four union slots (adjacent flags=%s)', async adjacentLossFlags => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = new Fixture(device);
  const compare = createCompareFixture(fixture, {
    beforeCapacity: 1,
    afterCapacity: 1,
    capacity: 4,
    measure: 'count',
    adjacentLossFlags
  });
  try {
    for (const [overflow, candidateOverflow] of [
      [1, 0],
      [0, 1],
      [0, 0]
    ]) {
      const actual = await compare.run([cell(1n, 1)], [], [overflow, 0], [candidateOverflow, 0]);
      expect([actual.count, actual.total, actual.overflow, actual.candidateOverflow]).toEqual([
        1,
        1,
        0,
        overflow | candidateOverflow
      ]);
    }
  } finally {
    compare.compiled.destroy();
    fixture.destroy();
    device.destroy();
  }
});

it('GPUCellTableCompare follows rewritten tables without recompiling and is deterministic', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = new Fixture(device);
  const capacity = 1500;
  const compare = createCompareFixture(fixture, {
    beforeCapacity: 800,
    afterCapacity: 800,
    capacity,
    measure: 'sum',
    zScore: 'standardized'
  });
  const compiled = compare.compiled;
  const totals: number[] = [];
  for (const seed of [1, 2, 3, 1]) {
    const before = createRandomTable(seed * 3, 100 + seed * 150, 1200);
    const after = createRandomTable(seed * 3 + 1, 700 - seed * 100, 1200);
    const first = await compare.run(before, after);
    const expected = compareCellTablesOnCPU(before, after, {
      measure: 'sum',
      sumScale: SUM_SCALE,
      zScore: 'standardized',
      capacity
    });
    expectMatchesOracle(first, expected, 'standardized', `seed ${seed}`);
    totals.push(first.total);
    // Re-encoding the same graph gives bitwise identical output, including the z-scores.
    const bitsOf = async () => ({
      words: await Promise.all(
        (
          [
            'cells',
            'presence',
            'before',
            'after',
            'delta',
            'ratio',
            'percentChange',
            'zScore'
          ] as const
        ).map(async name =>
          readUint32(compare.buffers[name], name === 'cells' ? 2 * capacity : capacity)
        )
      )
    });
    const firstBits = await bitsOf();
    submitGraph(device, compiled, undefined);
    expect(await bitsOf()).toEqual(firstBits);
    expect(compare.compiled).toBe(compiled);
  }
  expect(new Set(totals).size).toBeGreaterThan(2);
  expect(totals[0]).toBe(totals[3]);
  compiled.destroy();
  fixture.destroy();
});

it('GPUCellTableCompare compares two real GPUCellAggregation periods in one graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const resolution = 6;
  for (const measure of ['count', 'sum'] as const) {
    const fixture = new Fixture(device);
    const positionsBefore = createPointPositions(41, 1500, resolution);
    const positionsAfter = createPointPositions(42, 1800, resolution);
    // Periods share clusters but differ elsewhere; a few NaN coordinates are skipped.
    positionsBefore[4] = NaN;
    const rowsBefore = positionsBefore.length / 2;
    const rowsAfter = positionsAfter.length / 2;
    const createValues = (seed: number, rows: number) => {
      const random = createRandom(seed);
      return Float32Array.from({length: rows}, () => Math.fround((random() - 0.4) * 500));
    };
    const valuesBefore = createValues(51, rowsBefore);
    const valuesAfter = createValues(52, rowsAfter);
    const graph = new GPUCommandGraph(device, {id: 'two-periods'});
    const tableCapacity = 2048;
    const createTable = (name: string): GPUCellTable => {
      const view = <Format extends 'uint32' | 'uint32x2'>(
        suffix: string,
        format: Format,
        length: number
      ) =>
        importGraphBuffer(
          graph,
          `${name}-${suffix}`,
          fixture.output(format === 'uint32x2' ? 2 * length : length),
          format,
          length
        );
      return {
        cells: view('cells', 'uint32x2', tableCapacity),
        rowCount: view('counts', 'uint32', tableCapacity),
        fixedPointSum: view('sums', 'uint32x2', tableCapacity),
        status: {
          count: view('count', 'uint32', 1),
          sumOverflow: view('sumOverflow', 'uint32', 1),
          overflow: view('overflow', 'uint32', 1),
          candidateOverflow: view('candidate-overflow', 'uint32', 1)
        }
      };
    };
    const periodBefore = createTable('period-a');
    const periodAfter = createTable('period-b');
    const aggregate = (
      id: string,
      positions: Float32Array,
      values: Float32Array,
      output: GPUCellTable
    ) =>
      new GPUCellAggregation({
        id,
        family: 'quadbin',
        resolution,
        positions: importGraphBuffer(
          graph,
          `${id}-positions`,
          fixture.input(positions),
          'float32x2',
          positions.length / 2
        ),
        values: importGraphBuffer(
          graph,
          `${id}-values`,
          fixture.input(values),
          'float32',
          values.length
        ),
        sumScale: SUM_SCALE,
        output
      });
    graph.add(aggregate('aggregate-a', positionsBefore, valuesBefore, periodBefore));
    graph.add(aggregate('aggregate-b', positionsAfter, valuesAfter, periodAfter));
    const capacity = 4096;
    const buffers = createCompareBuffers(fixture, capacity);
    const zScore = measure === 'count' ? 'poisson' : 'standardized';
    graph.add(
      new GPUCellTableCompare({
        before: periodBefore,
        after: periodAfter,
        measure,
        sumScale: SUM_SCALE,
        zScore,
        output: importCompareOutput(graph, buffers, capacity)
      })
    );
    const compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    const actual = await readCompare(buffers, capacity);
    const aggregateOnCPU = (positions: Float32Array, values: Float32Array): CompareInputCell[] =>
      aggregateCellsOnCPU({
        family: 'quadbin',
        resolution,
        keys: getQuadbinPointKeys(positions, resolution),
        values,
        sumScale: SUM_SCALE
      }).map(entry => ({
        key: entry.key,
        count: entry.count,
        sum: entry.sum
      }));
    const expectedBefore = aggregateOnCPU(positionsBefore, valuesBefore);
    const expectedAfter = aggregateOnCPU(positionsAfter, valuesAfter);
    expect(expectedBefore.length).toBeLessThan(tableCapacity);
    expect(expectedAfter.length).toBeLessThan(tableCapacity);
    const expected = compareCellTablesOnCPU(expectedBefore, expectedAfter, {
      measure,
      sumScale: SUM_SCALE,
      zScore,
      capacity
    });
    // Both periods contribute: cells only in one period and cells in both.
    const presences = new Set(expected.rows.map(row => row.presence));
    expect([...presences].sort()).toEqual([1, 2, 3]);
    expectMatchesOracle(actual, expected, zScore, `real ${measure}`);
    compiled.destroy();
    fixture.destroy();
  }
});

it('packed comparison measures and derived columns share one import across separate dispatches', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = new Fixture(device);
  const graph = new GPUCommandGraph(device);
  const before = createInputTable(fixture, 1);
  const after = createInputTable(fixture, 1);
  writeInputTable(before, [{key: 10n, count: 2, sum: 0n}]);
  writeInputTable(after, [{key: 10n, count: 8, sum: 0n}]);
  const output = importCompareOutput(graph, createCompareBuffers(fixture, 2), 2);
  const packed = fixture.output(192);
  const handle = importGraphBuffer(graph, 'packed-numerics', packed, 'float32').buffer;
  const offsets = {before: 4, after: 12, delta: 20, ratio: 28, percentChange: 260, zScore: 516};
  for (const name of Object.keys(offsets) as (keyof typeof offsets)[])
    output[name] = graph.createDataView(handle, {
      format: 'float32',
      length: 2,
      byteOffset: offsets[name]
    });
  graph.add(
    new GPUCellTableCompare({
      before: importInputTable(graph, 'before', before),
      after: importInputTable(graph, 'after', after),
      output
    })
  );
  const compiled = graph.compile();
  try {
    submitGraph(device, compiled, undefined);
    const words = await readFloat32(packed);
    const expected = {
      before: 2,
      after: 8,
      delta: 6,
      ratio: 4,
      percentChange: 300,
      zScore: 6 / Math.sqrt(10)
    };
    for (const name of Object.keys(offsets) as (keyof typeof offsets)[]) {
      expect(words[offsets[name] / 4]).toBeCloseTo(expected[name], 5);
      const tail = words[offsets[name] / 4 + 1];
      if (name === 'before' || name === 'after') expect(tail).toBe(0);
      else expect(Number.isNaN(tail)).toBe(true);
    }
  } finally {
    compiled.destroy();
    fixture.destroy();
    device.destroy();
  }
});

it('sum comparison preserves finite measures, ratios and percentages at extreme scales', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  for (const sumScale of [2 ** 126, 2 ** -120]) {
    const fixture = new Fixture(device);
    const graph = new GPUCommandGraph(device);
    const before = createInputTable(fixture, 1);
    const after = createInputTable(fixture, 1);
    const sum = sumScale > 1 ? 1n << 60n : 32n;
    writeInputTable(before, [{key: 1n, count: 1, sum}]);
    writeInputTable(after, [{key: 1n, count: 1, sum: 2n * sum}]);
    const buffers = createCompareBuffers(fixture, 1);
    graph.add(
      new GPUCellTableCompare({
        measure: 'sum',
        sumScale,
        before: importInputTable(graph, 'before', before),
        after: importInputTable(graph, 'after', after),
        output: importCompareOutput(graph, buffers, 1)
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      const result = await readCompare(buffers, 1);
      const expected = Number(sum) / sumScale;
      expect(result.columns.before).toEqual([expected]);
      expect(result.columns.after).toEqual([2 * expected]);
      expect(result.columns.delta).toEqual([expected]);
      expect(result.columns.ratio[0]).toBeCloseTo(2, 6);
      expect(result.columns.percentChange[0]).toBeCloseTo(100, 5);
    } finally {
      compiled.destroy();
      fixture.destroy();
    }
  }
  device.destroy();
});

for (const saturatedPeriod of ['before', 'after'] as const) {
  it(`GPUCellTableCompare preserves keys and counts with ${saturatedPeriod}-only sum saturation`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const fixture = new Fixture(device);
    const graph = new GPUCommandGraph(device);
    const before = createInputTable(fixture, 1);
    const after = createInputTable(fixture, 1);
    const buffers = createCompareBuffers(fixture, 4);
    // Hand-worked union: {1, 2}, each present in exactly one period. Neither table lost cells.
    writeInputTable(before, [
      {key: 1n, count: 7, sum: saturatedPeriod === 'before' ? (1n << 63n) - 1n : 3n}
    ]);
    writeInputTable(after, [
      {key: 2n, count: 9, sum: saturatedPeriod === 'after' ? (1n << 63n) - 1n : 3n}
    ]);
    ({before, after})[saturatedPeriod].sumOverflow.write(new Uint32Array([1]));
    const countBuffers = createCompareBuffers(fixture, 4);
    graph.add(
      new GPUCellTableCompare({
        id: 'count-compare',
        measure: 'count',
        before: importInputTable(graph, 'count-before', before),
        after: importInputTable(graph, 'count-after', after),
        output: importCompareOutput(graph, countBuffers, 4, 'count-out')
      })
    );
    graph.add(
      new GPUCellTableCompare({
        measure: 'sum',
        before: importInputTable(graph, 'before', before),
        after: importInputTable(graph, 'after', after),
        output: importCompareOutput(graph, buffers, 4)
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      const actual = await readCompare(buffers, 4);
      const counts = await readCompare(countBuffers, 4);
      expect(counts.keys).toEqual([1n, 2n]);
      expect(counts.columns.presence).toEqual([1, 2, 0, 0]);
      expect(counts.tailIsEmpty).toBe(true);
      expect(counts.columns.before).toEqual([7, 0, 0, 0]);
      expect(counts.columns.after).toEqual([0, 9, 0, 0]);
      expect(counts.columns.delta).toEqual([-7, 9, NaN, NaN]);
      expect(await readUint32(countBuffers.sumOverflow, 1)).toEqual([1]);
      expect(actual.keys).toEqual([1n, 2n]);
      expect(actual.columns.presence).toEqual([1, 2, 0, 0]);
      expect(actual.tailIsEmpty).toBe(true);
      expect([actual.count, actual.total, actual.overflow, actual.candidateOverflow]).toEqual([
        2, 2, 0, 0
      ]);
      expect(await readUint32(buffers.sumOverflow, 1)).toEqual([1]);
      for (const name of [
        'before',
        'after',
        'delta',
        'ratio',
        'percentChange',
        'zScore'
      ] as const) {
        expect(actual.columns[name], name).toHaveLength(4);
        expect(actual.columns[name].slice(0, 2), name).toEqual([NaN, NaN]);
        expect(actual.columns[name].slice(2), name).toEqual(
          name === 'before' || name === 'after' ? [0, 0] : [NaN, NaN]
        );
      }
    } finally {
      compiled.destroy();
      fixture.destroy();
    }
  });
}
