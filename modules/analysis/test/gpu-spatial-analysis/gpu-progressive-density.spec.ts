// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUPointDensity} from '../../src/gpu-spatial-analysis/point-density/gpu-point-density';
import {
  GPUProgressiveDensity,
  getGPUProgressiveDensityBatchParameterValues,
  type GPUProgressiveDensityProps
} from '../../src/gpu-spatial-analysis/point-density/progressive-density/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../utils/require-test-device';
import {
  BATCH_ENDS,
  BOUNDS,
  GEOMETRIC_BOUNDARY_COUNTS,
  GRID_SIZE,
  MAXIMUM_CONTRIBUTION,
  POPULATION,
  ROUNDED_BOUNDARY_COUNTS,
  ROUNDING_BOUNDARY_GRID,
  ROUNDING_BOUNDARY_ROW,
  computeDensityCensus,
  computeDensityInterval,
  type DensityRow
} from './progressive-density-reference';

const CELL_COUNT = GRID_SIZE[0] * GRID_SIZE[1];
const DEFAULT_GRID = {gridSize: GRID_SIZE, bounds: BOUNDS};
type DensityGrid = Pick<GPUProgressiveDensityProps, 'gridSize' | 'bounds'>;

function createStream(
  device: Device,
  populationRowCount: number,
  weighted: boolean,
  grid: DensityGrid = DEFAULT_GRID
) {
  const cellCount = grid.gridSize[0] * grid.gridSize[1];
  const buffers: Buffer[] = [];
  const compiledGraphs: {destroy(): void}[] = [];
  const keep = (buffer: Buffer): Buffer => {
    buffers.push(buffer);
    return buffer;
  };
  const allocate = (length: number) => keep(createOutputBuffer(device, length));
  const runningSum = allocate(cellCount);
  const progress = allocate(3);
  const values = allocate(cellCount);
  const upperBound = allocate(cellCount);
  const rowCount = allocate(1);
  const coverage = allocate(1);
  const complete = allocate(1);
  const approximation = allocate(1);
  const invalidCount = allocate(1);
  function reset(): void {
    runningSum.write(new Uint32Array(cellCount));
    progress.write(new Uint32Array(3));
  }
  reset();

  function poisonOutputs(): void {
    values.write(new Float32Array(cellCount).fill(-11));
    upperBound.write(new Float32Array(cellCount).fill(-12));
    coverage.write(Float32Array.of(-13));
    rowCount.write(Uint32Array.of(0xfffffff1));
    complete.write(Uint32Array.of(0xfffffff2));
    approximation.write(Uint32Array.of(0xfffffff3));
    invalidCount.write(Uint32Array.of(0xfffffff4));
  }

  function createBatch(batchRowCount: number) {
    const graph = new GPUCommandGraph(device);
    const positions = keep(
      createInputBuffer(device, new Float32Array(2 * Math.max(1, batchRowCount)))
    );
    const weights = weighted
      ? keep(createInputBuffer(device, new Float32Array(Math.max(1, batchRowCount))))
      : undefined;
    const parameters = keep(createInputBuffer(device, new Uint32Array(3)));
    const positionRows = importGraphBuffer(
      graph,
      'positions',
      positions,
      'float32x2',
      batchRowCount
    );
    const weightRows =
      weights && importGraphBuffer(graph, 'weights', weights, 'float32', batchRowCount);
    graph.add(
      new GPUProgressiveDensity({
        ...grid,
        populationRowCount,
        positions:
          batchRowCount > 0
            ? positionRows
            : graph.createDataView(positionRows.buffer, {
                format: 'float32x2',
                length: 0,
                byteOffset: positions.byteLength
              }),
        weights:
          batchRowCount > 0 || !weightRows
            ? weightRows
            : graph.createDataView(weightRows.buffer, {
                format: 'float32',
                length: 0,
                byteOffset: weightRows.buffer.byteLength
              }),
        parameters: importGraphBuffer(graph, 'parameters', parameters, 'uint32', 3),
        state: {
          progress: importGraphBuffer(graph, 'progress', progress, 'uint32', 3),
          sum: importGraphBuffer(graph, 'running-sum', runningSum, 'uint32', cellCount)
        },
        output: {
          values: importGraphBuffer(graph, 'values', values, 'float32', cellCount),
          upperBound: importGraphBuffer(graph, 'upper-bound', upperBound, 'float32', cellCount),
          rowCount: importGraphBuffer(graph, 'row-count', rowCount, 'uint32', 1),
          coverage: importGraphBuffer(graph, 'coverage', coverage, 'float32', 1),
          status: {
            complete: importGraphBuffer(graph, 'complete', complete, 'uint32', 1),
            approximation: importGraphBuffer(graph, 'approximation', approximation, 'uint32', 1),
            invalidCount: importGraphBuffer(graph, 'invalid-count', invalidCount, 'uint32', 1)
          }
        }
      })
    );
    const compiled = graph.compile();
    compiledGraphs.push(compiled);
    return (rows: readonly DensityRow[], declarations: Uint32Array) => {
      parameters.write(declarations);
      if (rows.length > 0) {
        positions.write(
          Float32Array.from(rows.flatMap(([positionX, positionY]) => [positionX, positionY]))
        );
        weights?.write(Float32Array.from(rows, row => row[2]));
      }
      submitGraph(device, compiled);
    };
  }

  const batches = new Map<number, ReturnType<typeof createBatch>>();
  return {
    async submit(
      rows: readonly DensityRow[],
      rowOffset: number,
      maximumContribution: number,
      remainingRowCount = populationRowCount - rowOffset - rows.length
    ) {
      let batch = batches.get(rows.length);
      if (!batch) {
        batch = createBatch(rows.length);
        batches.set(rows.length, batch);
      }
      poisonOutputs();
      batch(
        rows,
        getGPUProgressiveDensityBatchParameterValues({
          rowOffset,
          maximumContribution,
          remainingRowCount
        })
      );
      return {
        values: await readFloat32(values, cellCount),
        upperBound: await readFloat32(upperBound, cellCount),
        rowCount: (await readUint32(rowCount, 1))[0],
        coverage: (await readFloat32(coverage, 1))[0],
        complete: (await readUint32(complete, 1))[0],
        approximation: (await readUint32(approximation, 1))[0],
        invalidCount: (await readUint32(invalidCount, 1))[0]
      };
    },
    reset,
    async readGridWords() {
      return {
        values: await readUint32(values, cellCount),
        upperBound: await readUint32(upperBound, cellCount)
      };
    },
    destroy() {
      for (const compiled of compiledGraphs) compiled.destroy();
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

async function readOrdinaryDensityCensus(
  device: Device,
  weighted: boolean,
  rows: readonly DensityRow[],
  grid: DensityGrid = DEFAULT_GRID
): Promise<number[]> {
  const cellCount = grid.gridSize[0] * grid.gridSize[1];
  const graph = new GPUCommandGraph(device);
  const positions = createInputBuffer(
    device,
    Float32Array.from(rows.flatMap(([positionX, positionY]) => [positionX, positionY]))
  );
  const weights = weighted
    ? createInputBuffer(
        device,
        Float32Array.from(rows, row => row[2])
      )
    : undefined;
  const values = createOutputBuffer(device, cellCount);
  try {
    graph.add(
      new GPUPointDensity({
        ...grid,
        positions: importGraphBuffer(graph, 'positions', positions, 'float32x2', rows.length),
        weights: weights && importGraphBuffer(graph, 'weights', weights, 'float32', rows.length),
        statistic: weighted ? 'sum' : 'count',
        sumAccumulation: 'atomic',
        output: {values: importGraphBuffer(graph, 'values', values, 'float32', cellCount)}
      })
    );
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled);
      return await readUint32(values, cellCount);
    } finally {
      compiled.destroy();
    }
  } finally {
    positions.destroy();
    weights?.destroy();
    values.destroy();
  }
}

it.each([
  false,
  true
])('encloses the adversarial census at every prefix, weighted %s', async weighted => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const cap = weighted ? MAXIMUM_CONTRIBUTION : 1;
  const census = computeDensityCensus(POPULATION, weighted);
  const stream = createStream(device, POPULATION.length, weighted);
  try {
    const skipped = await stream.submit(POPULATION.slice(2, 4), 2, cap);
    expect(skipped).toMatchObject({
      rowCount: 0,
      coverage: 0,
      complete: 0,
      approximation: 0,
      invalidCount: 0
    });
    expect(skipped.values.every(Number.isNaN)).toBe(true);
    expect(skipped.upperBound.every(Number.isNaN)).toBe(true);

    let previousEnd = 0;
    for (const end of BATCH_ENDS) {
      const actual = await stream.submit(POPULATION.slice(previousEnd, end), previousEnd, cap);
      const expected = computeDensityInterval(
        POPULATION.slice(0, end),
        POPULATION.length - end,
        weighted,
        cap
      );
      expect(actual).toEqual({
        ...expected,
        rowCount: end,
        coverage: Math.fround(end / POPULATION.length),
        complete: Number(end === POPULATION.length),
        approximation: Number(end !== POPULATION.length),
        invalidCount: 0
      });
      for (const [cell, exact] of census.entries()) {
        expect(actual.values[cell]).toBeLessThanOrEqual(exact);
        expect(actual.upperBound[cell]).toBeGreaterThanOrEqual(exact);
      }
      if (end === 2) {
        // Replay with invalid weights, then try to shorten the suffix or lower the retained cap.
        expect(
          await stream.submit(
            [
              [4, 1, -1],
              [4, 1, NaN]
            ],
            0,
            cap
          )
        ).toEqual(actual);
        expect(await stream.submit(POPULATION.slice(2, 4), 2, cap, 0)).toEqual(actual);
        expect(await stream.submit(POPULATION.slice(2, 4), 2, cap - 1)).toEqual(actual);
      }
      previousEnd = end;
    }
    const finiteRows = POPULATION.filter(
      ([positionX, positionY]) => Number.isFinite(positionX) && Number.isFinite(positionY)
    );
    const censusWords = await readOrdinaryDensityCensus(device, weighted, finiteRows);
    expect(censusWords).toEqual(Array.from(new Uint32Array(Float32Array.from(census).buffer)));
    expect(await stream.readGridWords()).toEqual({values: censusWords, upperBound: censusWords});
  } finally {
    stream.destroy();
  }
});

it.each([
  false,
  true
])('certifies the upstream float32 boundary assignment, weighted %s', async weighted => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const stream = createStream(device, 1, weighted, ROUNDING_BOUNDARY_GRID);
  const rows = [ROUNDING_BOUNDARY_ROW];
  try {
    expect(await stream.submit([], 0, 1)).toEqual({
      values: [0, 0],
      upperBound: [1, 1],
      rowCount: 0,
      coverage: 0,
      complete: 0,
      approximation: 1,
      invalidCount: 0
    });
    const census = await stream.submit(rows, 0, 1);
    const upstreamWords = await readOrdinaryDensityCensus(
      device,
      weighted,
      rows,
      ROUNDING_BOUNDARY_GRID
    );
    const upstreamCounts = Array.from(new Float32Array(Uint32Array.from(upstreamWords).buffer));
    // Round-to-nearest puts the point on the edge. WGSL also permits rounding toward the left.
    expect([ROUNDED_BOUNDARY_COUNTS, GEOMETRIC_BOUNDARY_COUNTS]).toContainEqual(upstreamCounts);
    expect(census).toEqual({
      values: upstreamCounts,
      upperBound: upstreamCounts,
      rowCount: 1,
      coverage: 1,
      complete: 1,
      approximation: 0,
      invalidCount: 0
    });
    expect(await stream.readGridWords()).toEqual({
      values: upstreamWords,
      upperBound: upstreamWords
    });
  } finally {
    stream.destroy();
  }
});

it.each([
  ['plain literal', 1e21 - 2 ** 17],
  ['exponent-form literal', 1e21],
  ['last narrow float32 endpoint', 2 ** 125 - 2 ** 101]
] as const)('matches ordinary census words at the %s', async (_label, maximumX) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = {gridSize: [2, 1], bounds: [0, 0, maximumX, 1]} as const;
  const rows: readonly DensityRow[] = [
    [0, 0.5, 2],
    [Math.fround(maximumX), 0.5, 3]
  ];
  const stream = createStream(device, rows.length, true, grid);
  try {
    expect(await stream.submit(rows.slice(0, 1), 0, 3)).toEqual({
      values: [2, 0],
      upperBound: [5, 3],
      rowCount: 1,
      coverage: 0.5,
      complete: 0,
      approximation: 1,
      invalidCount: 0
    });
    expect(await stream.submit(rows.slice(1), 1, 3)).toEqual({
      values: [2, 3],
      upperBound: [2, 3],
      rowCount: 2,
      coverage: 1,
      complete: 1,
      approximation: 0,
      invalidCount: 0
    });
    const ordinaryWords = await readOrdinaryDensityCensus(device, true, rows, grid);
    expect(await stream.readGridWords()).toEqual({
      values: ordinaryWords,
      upperBound: ordinaryWords
    });
  } finally {
    stream.destroy();
  }
});

it.each([
  false,
  true
])('excludes nonfinite X and Y from the grid while counting coverage, weighted %s', async weighted => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rows: readonly DensityRow[] = [
    [1, 0.5, 1],
    [NaN, 0.5, 1],
    [1, NaN, 1],
    [Infinity, 0.5, 1],
    [1, -Infinity, 1]
  ];
  const stream = createStream(device, rows.length, weighted);
  try {
    const expected = [1, 0, 0, 0, 0, 0];
    expect(await stream.submit(rows, 0, 1)).toEqual({
      values: expected,
      upperBound: expected,
      rowCount: 5,
      coverage: 1,
      complete: 1,
      approximation: 0,
      invalidCount: 0
    });
  } finally {
    stream.destroy();
  }
});

it('rejects out-of-contract weights on the GPU and keeps the failure across submissions', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const stream = createStream(device, 8, true);
  try {
    const rejected: DensityRow[] = [
      [1, 0.5, 6],
      [1, 0.5, -1],
      [1, 0.5, 1.5],
      [1, 0.5, NaN],
      [7, 0.5, Infinity],
      [1, 0.5, 2 ** -149]
    ];
    const first = await stream.submit(
      [
        [0, 0, -0],
        [1, 0.5, 1]
      ],
      0,
      5
    );
    expect(first).toMatchObject({
      rowCount: 2,
      coverage: 0.25,
      complete: 0,
      approximation: 1,
      invalidCount: 0
    });
    const failed = await stream.submit(rejected, 2, 5);
    expect(failed).toMatchObject({
      rowCount: 2,
      coverage: 0.25,
      complete: 0,
      approximation: 0,
      invalidCount: 6
    });
    expect(failed.values.every(Number.isNaN)).toBe(true);
    expect(failed.upperBound.every(Number.isNaN)).toBe(true);
    expect(await stream.submit([], 8, 5)).toEqual(failed);
    stream.reset();
    expect(await stream.submit(POPULATION, 0, 5)).toMatchObject({
      values: [3, 0, 0, 0, 0, 15],
      upperBound: [3, 0, 0, 0, 0, 15],
      rowCount: 8,
      coverage: 1,
      complete: 1,
      approximation: 0,
      invalidCount: 0
    });
  } finally {
    stream.destroy();
  }
});

it('keeps the invalid-weight failure when an admitted nonempty batch reaches census', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const stream = createStream(device, 3, true);
  const unavailable = Array<number>(CELL_COUNT).fill(NaN);
  try {
    const first = await stream.submit([[1, 0.5, 1]], 0, 1);
    expect(first).toMatchObject({rowCount: 1, complete: 0, approximation: 1, invalidCount: 0});
    expect(first.coverage).toBeCloseTo(1 / 3, 6);
    const rejected = await stream.submit([[1, 0.5, -1]], 1, 1);
    expect(rejected).toMatchObject({
      values: unavailable,
      upperBound: unavailable,
      rowCount: 1,
      complete: 0,
      approximation: 0,
      invalidCount: 1
    });
    expect(rejected.coverage).toBeCloseTo(1 / 3, 6);
    const census = await stream.submit([[1, 0.5, 1]], 2, 1);
    expect(census).toMatchObject({
      values: unavailable,
      upperBound: unavailable,
      rowCount: 2,
      complete: 0,
      approximation: 0,
      invalidCount: 1
    });
    expect(census.coverage).toBeCloseTo(2 / 3, 6);
  } finally {
    stream.destroy();
  }
});

it('preserves the exact float32 integer ceiling and keeps zero budgets distinct from census', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const stream = createStream(device, 2, true);
  const empty = createStream(device, 0, false);
  const zeroGrid = [0, 0, 0, 0, 0, 0];
  try {
    const cap = 2 ** 23;
    const row: DensityRow = [6, 2, cap];
    expect(await stream.submit([row], 0, cap + 1)).toMatchObject({rowCount: 0, complete: 0});
    const prefix = await stream.submit([row], 0, cap);
    expect(prefix).toMatchObject({
      values: [0, 0, 0, 0, 0, cap],
      upperBound: [cap, cap, cap, cap, cap, 2 ** 24],
      rowCount: 1,
      complete: 0
    });
    const census = [0, 0, 0, 0, 0, 2 ** 24];
    expect(await stream.submit([row], 1, cap)).toMatchObject({
      values: census,
      upperBound: census,
      rowCount: 2,
      complete: 1
    });
    stream.reset();
    expect(await stream.submit([], 0, 0)).toMatchObject({
      values: zeroGrid,
      upperBound: zeroGrid,
      rowCount: 0,
      complete: 0,
      approximation: 1
    });
    expect(await empty.submit([], 0, 1)).toEqual({
      values: zeroGrid,
      upperBound: zeroGrid,
      rowCount: 0,
      coverage: 1,
      complete: 1,
      approximation: 0,
      invalidCount: 0
    });
  } finally {
    empty.destroy();
    stream.destroy();
  }
});
