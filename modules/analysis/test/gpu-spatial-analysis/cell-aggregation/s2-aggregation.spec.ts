// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import type {GPUCellTable} from '../../../src/gpu-spatial-analysis/cell-aggregation/cell-table';
import {GPUCellAggregation} from '../../../src/gpu-spatial-analysis/cell-aggregation/gpu-cell-aggregation';
import {GPUCellPyramid} from '../../../src/gpu-spatial-analysis/cell-aggregation/gpu-cell-pyramid';
import {GPUCellRollup} from '../../../src/gpu-spatial-analysis/cell-aggregation/gpu-cell-rollup';
import {
  createInputBuffer,
  createOutputBuffer,
  createVectorView,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  aggregateS2RowsOnCPU,
  getS2AggregationParent,
  getS2BoundaryRows,
  packS2Words,
  S2_SUM_SCALE,
  type S2AggregationRow
} from './s2-aggregation-oracle';

const EMPTY_KEY = 0xffffffffffffffffn;

function createS2Fixture(device: Device, id: string) {
  const graph = new GPUCommandGraph(device, {id});
  const buffers: Buffer[] = [];
  const output = (wordCount: number): Buffer => {
    const buffer = createOutputBuffer(device, wordCount);
    buffers.push(buffer);
    return buffer;
  };
  const input = <Format extends 'uint32x2' | 'uint32' | 'float32'>(
    name: string,
    words: Float32Array | Uint32Array,
    format: Format
  ) => {
    const buffer = createInputBuffer(device, words);
    buffers.push(buffer);
    return importGraphBuffer(
      graph,
      name,
      buffer,
      format,
      words.length / (format === 'uint32x2' ? 2 : 1)
    );
  };
  const createTable = (prefix: string, capacity: number) => {
    const storage = {
      cells: output(2 * capacity),
      rowCount: output(capacity),
      fixedPointSum: output(2 * capacity),
      sum: output(capacity),
      minimum: output(capacity),
      maximum: output(capacity),
      count: output(1),
      requiredCount: output(1),
      overflow: output(1),
      candidateOverflow: output(1),
      sumOverflow: output(1)
    };
    const view = <Format extends 'uint32x2' | 'uint32' | 'float32'>(
      name: keyof typeof storage,
      format: Format,
      length: number
    ) => importGraphBuffer(graph, `${prefix}-${name}`, storage[name], format, length);
    const table: GPUCellTable = {
      cells: view('cells', 'uint32x2', capacity),
      rowCount: view('rowCount', 'uint32', capacity),
      fixedPointSum: view('fixedPointSum', 'uint32x2', capacity),
      sum: view('sum', 'float32', capacity),
      minimum: view('minimum', 'float32', capacity),
      maximum: view('maximum', 'float32', capacity),
      status: {
        count: view('count', 'uint32', 1),
        requiredCount: view('requiredCount', 'uint32', 1),
        overflow: view('overflow', 'uint32', 1),
        candidateOverflow: view('candidateOverflow', 'uint32', 1),
        sumOverflow: view('sumOverflow', 'uint32', 1)
      }
    };
    return {table, storage, capacity};
  };
  const rowViews = (rows: readonly S2AggregationRow[], highLow = false) => ({
    cells: input(
      'input-cells',
      packS2Words(
        rows.map(row => row.key),
        highLow
      ),
      'uint32x2'
    ),
    values: input('input-values', Float32Array.from(rows.map(row => row.value)), 'float32'),
    mask: input('input-mask', Uint32Array.from(rows.map(row => row.mask ?? 1)), 'uint32')
  });
  return {
    graph,
    output,
    rowViews,
    createTable,
    destroy: () => buffers.forEach(buffer => buffer.destroy())
  };
}

async function expectS2Table(
  {capacity, storage}: ReturnType<ReturnType<typeof createS2Fixture>['createTable']>,
  expected: ReturnType<typeof aggregateS2RowsOnCPU>,
  level: number,
  candidateLoss = 0
) {
  const [
    cells,
    rowCounts,
    fixedPointSums,
    sums,
    minimums,
    maximums,
    count,
    requiredCount,
    overflow,
    candidateOverflow,
    sumOverflow
  ] = await Promise.all([
    readUint32(storage.cells),
    readUint32(storage.rowCount),
    readUint32(storage.fixedPointSum),
    readFloat32(storage.sum),
    readFloat32(storage.minimum),
    readFloat32(storage.maximum),
    readUint32(storage.count),
    readUint32(storage.requiredCount),
    readUint32(storage.overflow),
    readUint32(storage.candidateOverflow),
    readUint32(storage.sumOverflow)
  ]);
  const visible = expected.slice(0, capacity);
  const emptyRows = capacity - visible.length;
  const label = `S2 level ${level}`;
  expect(count, `${label} count`).toEqual([visible.length]);
  expect(requiredCount, `${label} required count`).toEqual([expected.length]);
  expect(overflow, `${label} overflow`).toEqual([Number(expected.length > capacity)]);
  expect(candidateOverflow, `${label} inherited loss`).toEqual([candidateLoss]);
  expect(sumOverflow, `${label} sum overflow`).toEqual([0]);
  expect(cells, `${label} exact IDs and empty keys`).toEqual([
    ...packS2Words(visible.map(group => group.key)),
    ...packS2Words(Array<bigint>(emptyRows).fill(EMPTY_KEY))
  ]);
  expect(rowCounts, `${label} row counts`).toEqual([
    ...visible.map(group => group.rowCount),
    ...Array<number>(emptyRows).fill(0)
  ]);
  expect(fixedPointSums, `${label} fixed-point sums`).toEqual([
    ...packS2Words(visible.map(group => group.fixedPointSum)),
    ...Array<number>(2 * emptyRows).fill(0)
  ]);
  // All expected statistics are multiples of one quarter and exactly representable in float32.
  expect(sums, `${label} sums`).toEqual([
    ...visible.map(group => Number(group.fixedPointSum) / S2_SUM_SCALE),
    ...Array<number>(emptyRows).fill(0)
  ]);
  expect(minimums, `${label} minima`).toEqual([
    ...visible.map(group => group.minimum),
    ...Array<number>(emptyRows).fill(NaN)
  ]);
  expect(maximums, `${label} maxima`).toEqual([
    ...visible.map(group => group.maximum),
    ...Array<number>(emptyRows).fill(NaN)
  ]);
}

it('matches CPU S2 parent IDs and totals across every pyramid level and face', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createS2Fixture(device, 's2-pyramid-all-levels');
  try {
    const {graph} = fixture;
    const leafRows = getS2BoundaryRows();
    // A valid face cell is too coarse for the finest level and must never reappear downstream.
    const rows = [...leafRows, {key: 0x9000000000000000n, value: 41}];
    const resolutions = Array.from({length: 31}, (_, index) => 30 - index);
    const tables = resolutions.map(level => fixture.createTable(`level-${level}`, 26));
    const levelCounts = fixture.output(resolutions.length);
    graph.add(
      new GPUCellPyramid({
        family: 's2',
        ...fixture.rowViews(rows),
        resolutions,
        sumScale: S2_SUM_SCALE,
        output: {
          levels: tables.map(({table}) => table),
          levelCounts: importGraphBuffer(
            graph,
            'level-counts',
            levelCounts,
            'uint32',
            resolutions.length
          )
        }
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      const expectedCounts: number[] = [];
      for (const [index, level] of resolutions.entries()) {
        const expected = aggregateS2RowsOnCPU(leafRows, level);
        await expectS2Table(tables[index], expected, level);
        expectedCounts.push(expected.length);
      }
      expect(await readUint32(levelCounts)).toEqual(expectedCounts);
    } finally {
      compiled.destroy();
    }
  } finally {
    fixture.destroy();
  }
}, 60_000);

it('radix sorts 257 packed S2 rows at levels 14, 15 and 30', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createS2Fixture(device, 's2-packed-radix');
  try {
    // 257 rows exceed the published sort's bitonic cutoff. If the radix pass omits the
    // invalid bit, stable sorting interleaves invalid rows with valid zero-prefix keys.
    const keys = [
      1n,
      0n,
      3n,
      1n,
      0x8000000000000001n,
      2n,
      0x101n,
      0x8000000000000101n,
      0xc000000000000001n,
      0x7fffffffffffffffn,
      1n,
      EMPTY_KEY,
      0xbfffffffffffffffn
    ];
    const rows = Array.from({length: 257}, (_, index) => ({
      key: keys[index % keys.length],
      value: ((index % 19) - 9) / S2_SUM_SCALE
    }));
    const views = fixture.rowViews(rows);
    const resolutions = [14, 15, 30];
    const results = resolutions.map(level => fixture.createTable(`level-${level}`, 16));
    const {graph} = fixture;
    resolutions.forEach((resolution, index) => {
      graph.add(
        new GPUCellAggregation({
          id: `radix-${resolution}`,
          family: 's2',
          resolution,
          ...views,
          scratchMode: 'packed',
          sumScale: S2_SUM_SCALE,
          output: results[index].table
        })
      );
    });
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      for (const [index, level] of resolutions.entries()) {
        await expectS2Table(results[index], aggregateS2RowsOnCPU(rows, level), level);
      }
    } finally {
      compiled.destroy();
    }
  } finally {
    fixture.destroy();
  }
}, 60_000);

it('aggregates mixed-level high/low S2 chunks through tiled scratch', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createS2Fixture(device, 's2-tiled-mixed-levels');
  try {
    const {graph} = fixture;
    const rows = getS2BoundaryRows();
    const resolution = 15;
    rows.push(
      {key: getS2AggregationParent(rows[0].key, resolution)!, value: 12},
      {key: getS2AggregationParent(rows[6].key, resolution - 1)!, value: 100},
      {key: getS2AggregationParent(rows[7].key, 17)!, value: -6}
    );
    const views = fixture.rowViews(rows, true);
    const split = <Format extends 'uint32x2' | 'uint32' | 'float32'>(
      view: GraphDataView<Format>
    ) => {
      const firstLength = 11;
      return createVectorView(`${view.buffer.id}-chunks`, view.format, [
        graph.createDataView(view.buffer, {format: view.format, length: firstLength}),
        graph.createDataView(view.buffer, {
          format: view.format,
          length: view.length - firstLength,
          byteOffset: firstLength * view.rowByteLength
        })
      ]);
    };
    const result = fixture.createTable('mixed-result', 17);
    const aggregation = new GPUCellAggregation({
      id: 'mixed-tiled',
      family: 's2',
      resolution,
      cells: split(views.cells),
      values: split(views.values),
      mask: split(views.mask),
      wordOrder: 'high-low',
      sumScale: S2_SUM_SCALE,
      scratchTileSize: 8,
      output: result.table
    });
    expect(aggregation.usesTiledScratch).toBe(true);
    graph.add(aggregation);
    const packedResult = fixture.createTable('packed-result', 17);
    graph.add(
      new GPUCellAggregation({
        id: 'mixed-packed',
        family: 's2',
        resolution: resolution - 1,
        ...views,
        wordOrder: 'high-low',
        sumScale: S2_SUM_SCALE,
        scratchMode: 'packed',
        output: packedResult.table
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      await expectS2Table(result, aggregateS2RowsOnCPU(rows, resolution), resolution);
      await expectS2Table(packedResult, aggregateS2RowsOnCPU(rows, resolution - 1), resolution - 1);
    } finally {
      compiled.destroy();
    }
  } finally {
    fixture.destroy();
  }
}, 60_000);

it('rolls up only live S2 source rows and preserves both kinds of capacity loss', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createS2Fixture(device, 's2-rollup-live-prefix');
  try {
    const {graph} = fixture;
    // Two leaf siblings on face 0, one on face 4 and a valid face-5 key beyond source.count.
    const rows = [
      {key: 1n, value: -2},
      {key: 3n, value: 3},
      {key: 1n, value: 1.25},
      {key: 0x8000000000000001n, value: 7}
    ];
    const children = aggregateS2RowsOnCPU(rows, 30);
    const source = fixture.createTable('children', 4);
    source.storage.cells.write(
      packS2Words([...children.map(group => group.key), 0xa000000000000001n])
    );
    source.storage.rowCount.write(Uint32Array.of(...children.map(group => group.rowCount), 22));
    source.storage.fixedPointSum.write(
      packS2Words([...children.map(group => group.fixedPointSum), 44n])
    );
    source.storage.minimum.write(Float32Array.of(...children.map(group => group.minimum), 11));
    source.storage.maximum.write(Float32Array.of(...children.map(group => group.maximum), 11));
    source.storage.count.write(Uint32Array.of(children.length));
    source.storage.overflow.write(Uint32Array.of(1));
    const parents = fixture.createTable('parents', 1);
    graph.add(
      new GPUCellRollup({
        family: 's2',
        sourceResolution: 30,
        resolution: 0,
        source: source.table,
        sumScale: S2_SUM_SCALE,
        output: parents.table
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      await expectS2Table(parents, aggregateS2RowsOnCPU(rows, 0), 0, 1);

      // Two live child cells, one destination parent and only inherited candidate loss.
      source.storage.count.write(Uint32Array.of(2));
      source.storage.overflow.write(Uint32Array.of(0));
      source.storage.candidateOverflow.write(Uint32Array.of(1));
      submitGraph(device, compiled, undefined);
      await expectS2Table(parents, aggregateS2RowsOnCPU(rows.slice(0, 3), 0), 0, 1);

      // Both candidate flags are clear, while two parents compete for one slot.
      source.storage.count.write(Uint32Array.of(children.length));
      source.storage.candidateOverflow.write(Uint32Array.of(0));
      submitGraph(device, compiled, undefined);
      await expectS2Table(parents, aggregateS2RowsOnCPU(rows, 0), 0);

      source.storage.count.write(Uint32Array.of(0));
      submitGraph(device, compiled, undefined);
      await expectS2Table(parents, [], 0);
    } finally {
      compiled.destroy();
    }
  } finally {
    fixture.destroy();
  }
});

it('reports inherited S2 sum saturation when a direct parent sum would cancel it', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createS2Fixture(device, 's2-saturated-child');
  try {
    const magnitude = 2 ** 61;
    const rows = [
      ...Array.from({length: 4}, () => ({key: 1n, value: magnitude})),
      {key: 3n, value: -magnitude}
    ];
    const views = fixture.rowViews(rows);
    const leaves = fixture.createTable('leaves', 2);
    const rolled = fixture.createTable('rolled', 1);
    const direct = fixture.createTable('direct', 1);
    const {graph} = fixture;
    graph.add(
      new GPUCellPyramid({
        family: 's2',
        ...views,
        resolutions: [30, 29],
        sumScale: 1,
        output: {levels: [leaves.table, rolled.table]}
      })
    );
    graph.add(
      new GPUCellAggregation({
        family: 's2',
        ...views,
        resolution: 29,
        sumScale: 1,
        output: direct.table
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      const directSum = 3n * (1n << 61n);
      expect(await readUint32(leaves.storage.sumOverflow)).toEqual([1]);
      expect(await readUint32(rolled.storage.sumOverflow)).toEqual([1]);
      expect(await readUint32(rolled.storage.fixedPointSum)).toEqual([
        ...packS2Words([directSum - 1n])
      ]);
      expect(await readUint32(direct.storage.sumOverflow)).toEqual([0]);
      expect(await readUint32(direct.storage.fixedPointSum)).toEqual([...packS2Words([directSum])]);
    } finally {
      compiled.destroy();
    }
  } finally {
    fixture.destroy();
  }
});
