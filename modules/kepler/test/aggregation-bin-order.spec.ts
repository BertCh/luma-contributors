// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {Buffer, type Device} from '@luma.gl/core';
import {GPUVector} from '@luma.gl/graph/gpu-data';
import {GPUKeplerAggregation, KeplerDatasetRegistry} from '@luma-contributors/kepler';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {requireTestDevice} from '../../analysis/test/utils/require-test-device';
import {
  AggregationRuntime,
  type NativeAggregationLayer
} from '../../../examples/deck/kepler-compute/src/aggregation-runtime';
import {getFirstAppearanceIndices} from '../../../examples/deck/kepler-compute/src/aggregation-scale-lookup';
import {AggregationStatistics} from '../../../examples/deck/kepler-compute/src/aggregation-statistics-gpu';
import {getAggregationStylePlan} from '../../../examples/deck/kepler-compute/src/aggregation-statistics-plan';

function makeVector<Format extends 'uint32' | 'float32' | 'float32x2'>(
  device: Device,
  format: Format,
  values: Uint32Array | Float32Array
): GPUVector<Format> {
  return new GPUVector({
    type: 'buffer',
    name: 'bin-order-column',
    format,
    length: values.length / (format === 'float32x2' ? 2 : 1),
    buffer: device.createBuffer({
      data: values,
      usage: Buffer.STORAGE | Buffer.VERTEX | Buffer.COPY_SRC | Buffer.COPY_DST
    }),
    ownsBuffer: true
  });
}

type StatisticsProbe = {
  programs: Map<string, {statistics?: {readScaleInput(): Promise<Float32Array>}}>;
};

type BinOrderCase = {
  codes: number[];
  longitudeOffsets: number[];
  dictionarySize: number;
  /** Rows visible to values (GPU filters); defaults to all rows. */
  visible?: number[];
  /** Rows that form bins (native CPU-filtered topology); defaults to `visible`. */
  topology?: number[];
};

async function readCellIndices(kind: 'grid' | 'hexagon', testCase: BinOrderCase) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {codes, longitudeOffsets, dictionarySize} = testCase;
  const visible = testCase.visible ?? codes.map(() => 1);
  const mask = makeVector(device, 'uint32', Uint32Array.from(visible));
  const topologyMask = testCase.topology
    ? makeVector(device, 'uint32', Uint32Array.from(testCase.topology))
    : undefined;
  const category = makeVector(device, 'uint32', Uint32Array.from(codes));
  const registry = new KeplerDatasetRegistry({memoryBudgetBytes: 64 * 1024 * 1024});
  const labels = Array.from({length: dictionarySize}, (_, index) => `label-${index}`);
  const runtime = new AggregationRuntime({
    device,
    memoryRegistry: registry,
    longitude: longitudeOffsets.map(offset => -74 + offset * 0.1),
    latitude: codes.map(() => 40.7),
    selectionMask: mask,
    columns: {category: {values: category}},
    getCategoryLabels: column => (column === 'category' ? labels : undefined)
  });
  try {
    const layer: NativeAggregationLayer = {
      id: kind,
      type: kind,
      config: {
        columns: {lat: {value: 'latitude'}, lng: {value: 'longitude'}},
        colorField: {name: 'category', type: 'string'},
        colorScale: 'linear',
        visConfig: {
          worldUnitSize: 2,
          coverage: 1,
          colorAggregation: 'mode',
          colorRange: {colors: ['#000000', '#ffffff']}
        }
      }
    };
    expect(runtime.resolve(layer, mask, 0, topologyMask).reason).toBeUndefined();
    const encoder = device.createCommandEncoder();
    runtime.encode(encoder);
    device.submit(encoder.finish());
    const statistics = (runtime as unknown as StatisticsProbe).programs.get(kind)!.statistics!;
    return Array.from(await statistics.readScaleInput());
  } finally {
    const fence = device.createFence();
    await runtime.destroy(fence.signaled);
    fence.destroy();
    mask.destroy();
    topologyMask?.destroy();
    category.destroy();
  }
}

/** One point per cell, source rows deliberately out of spatial order: cell-id order != bin order. */
it.each([
  'grid',
  'hexagon'
] as const)('categorical mode %s cells are indexed by first source row (native bin order) on the GPU', async kind => {
  const codes = [2, 0, 2, 1, 0, 1];
  const longitudeOffsets = [3, 0, 5, 1, 4, 2];
  const cellValues = (
    await readCellIndices(kind, {codes, longitudeOffsets, dictionarySize: 3})
  ).filter(Number.isFinite);
  // Expected: rows ordered by longitude give the cell-id order; value = first-appearance index.
  const expectedIndices = getFirstAppearanceIndices(
    codes.map((_, row) => row),
    codes
  );
  const rowsByCell = longitudeOffsets
    .map((offset, row) => ({offset, row}))
    .sort((first, second) => first.offset - second.offset);
  const expected = rowsByCell.map(({row}) => expectedIndices.get(codes[row])!);
  expect(cellValues.length).toBe(expected.length);
  expect([...cellValues].sort()).toEqual([...expected].sort());
  if (kind === 'grid') expect(cellValues).toEqual(expected);
});

/**
 * Native forms bins from the CPU-filtered rows and only the per-bin values honour GPU range
 * filters: a bin whose first row is hidden by a GPU filter keeps its position in bin order.
 */
it('bin order follows the topology rows when a filter hides a row inside a bin', async () => {
  // Cells A (offset 0), B (1), C (2). Row 0 is in cell A but hidden from values.
  const codes = [0, 1, 2, 1];
  const longitudeOffsets = [0, 1, 0, 2];
  const visible = [0, 1, 1, 1];
  const withTopology = (
    await readCellIndices('grid', {
      codes,
      longitudeOffsets,
      dictionarySize: 3,
      visible,
      topology: [1, 1, 1, 1]
    })
  ).filter(Number.isFinite);
  // Bin order A(row 0), B(row 1), C(row 3); values A=code 2, B=1, C=1 -> indices 0, 1, 1.
  expect(withTopology).toEqual([0, 1, 1]);
  const visibleOnly = (
    await readCellIndices('grid', {codes, longitudeOffsets, dictionarySize: 3, visible})
  ).filter(Number.isFinite);
  // Without the topology mask bins start at their first visible row: B, A, C -> 1, 0, 0.
  expect(visibleOnly).toEqual([1, 0, 0]);
});

it('first-appearance indices work for dictionaries above 16,384 labels', async () => {
  const codes = [19999, 17000, 19999, 40, 17000, 5];
  const longitudeOffsets = [3, 0, 5, 1, 4, 2];
  const cellValues = (
    await readCellIndices('grid', {codes, longitudeOffsets, dictionarySize: 20000})
  ).filter(Number.isFinite);
  const expectedIndices = getFirstAppearanceIndices(
    codes.map((_, row) => row),
    codes
  );
  const rowsByCell = longitudeOffsets
    .map((offset, row) => ({offset, row}))
    .sort((first, second) => first.offset - second.offset);
  expect(cellValues).toEqual(rowsByCell.map(({row}) => expectedIndices.get(codes[row])!));
});

it('grid boundary cells agree for counts, weighted sums and independently masked bin order', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // Row 0 forms the first bin at x = 0 but is filtered out of the per-cell statistics.
  const positions = makeVector(
    device,
    'float32x2',
    Float32Array.of(0, 0, 3, 0, 1, 0, -1, 0, 0, 0, 5, 0, 3, 0, NaN, 0, 6, 0, 2, 0, 0, 1)
  );
  const selectionMask = makeVector(
    device,
    'uint32',
    Uint32Array.of(0, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1)
  );
  const binOrderMask = makeVector(
    device,
    'uint32',
    Uint32Array.of(1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1)
  );
  const weights = makeVector(
    device,
    'float32',
    Float32Array.of(99, 30, 20, 10, 11, 50, 99, 99, 99, 99, 70)
  );
  const categories = makeVector(device, 'uint32', Uint32Array.of(0, 3, 2, 3, 1, 0, 0, 0, 0, 0, 2));
  const aggregation = new GPUKeplerAggregation({
    device,
    positions,
    selectionMask,
    topology: {kind: 'grid', origin: [-1, 0], cellSize: [1, 1], gridSize: [6, 2]}
  });
  const shared = {
    device,
    positions,
    selectionMask,
    binOrderMask,
    layout: aggregation.layout,
    counts: aggregation.counts.data[0],
    columns: {weight: {values: weights}, category: {values: categories}},
    palette: [0xff000000, 0xffffffff]
  };
  let sums: AggregationStatistics | undefined;
  let modes: AggregationStatistics | undefined;
  try {
    sums = new AggregationStatistics({
      ...shared,
      id: 'boundary-sums',
      plan: getAggregationStylePlan({
        type: 'grid',
        config: {
          colorField: {name: 'weight'},
          colorScale: 'linear',
          visConfig: {colorAggregation: 'sum'}
        }
      })
    });
    modes = new AggregationStatistics({
      ...shared,
      id: 'boundary-modes',
      categoryCounts: {color: 4},
      plan: getAggregationStylePlan({
        type: 'grid',
        config: {
          colorField: {name: 'category', type: 'string'},
          colorScale: 'linear',
          visConfig: {colorAggregation: 'mode'}
        }
      })
    });
    const encoder = device.createCommandEncoder();
    aggregation.encode(encoder);
    sums.encode(encoder);
    modes.encode(encoder);
    device.submit(encoder.finish());
    const [countBytes, sumValues, scaleInput] = await Promise.all([
      aggregation.counts.data[0].buffer.readAsync(0, 12 * Uint32Array.BYTES_PER_ELEMENT),
      sums.readColorValues(),
      modes.readScaleInput()
    ]);
    expect(Array.from(new Uint32Array(countBytes.slice().buffer))).toEqual([
      1, 1, 1, 0, 1, 1, 0, 1, 0, 0, 0, 0
    ]);
    expect(Array.from(sumValues)).toEqual([10, 11, 20, NaN, 30, 50, NaN, 70, NaN, NaN, NaN, NaN]);
    expect(Array.from(scaleInput)).toEqual([1, 0, 2, NaN, 1, 3, NaN, 2, NaN, NaN, NaN, NaN]);
  } finally {
    const fence = device.createFence();
    await fence.signaled;
    fence.destroy();
    sums?.destroy();
    modes?.destroy();
    aggregation.destroy();
    for (const vector of [positions, selectionMask, binOrderMask, weights, categories]) {
      vector.destroy();
    }
  }
});

/**
 * Every weighted aggregation routes through GPUGroupStatistics column outputs (D8 singular names):
 * a renamed port must fail here rather than at the first advanced Kepler grid.
 */
it('every weighted grid aggregation constructs and reads its group statistic', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // Cell 0 holds the weights 1, 2, 2, 6; cell 1 holds 5, 5.
  const positions = makeVector(
    device,
    'float32x2',
    Float32Array.of(0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1.5, 0.5, 1.5, 0.5)
  );
  const selectionMask = makeVector(device, 'uint32', Uint32Array.of(1, 1, 1, 1, 1, 1));
  const weights = makeVector(device, 'float32', Float32Array.of(1, 2, 2, 6, 5, 5));
  const aggregation = new GPUKeplerAggregation({
    device,
    positions,
    selectionMask,
    topology: {kind: 'grid', origin: [0, 0], cellSize: [1, 1], gridSize: [2, 1]}
  });
  const sampleVariance = (3.0625 + 0.5625 + 0.5625 + 10.5625) / 3;
  const expected: Record<string, [number, number]> = {
    average: [2.75, 5],
    sum: [11, 10],
    minimum: [1, 5],
    maximum: [6, 5],
    median: [2, 5],
    stdev: [Math.sqrt(sampleVariance), 0],
    variance: [sampleVariance, 0],
    mode: [2, 5],
    countUnique: [3, 1]
  };
  const statistics: AggregationStatistics[] = [];
  try {
    for (const colorAggregation of Object.keys(expected)) {
      statistics.push(
        new AggregationStatistics({
          device,
          id: `weighted-${colorAggregation}`,
          positions,
          selectionMask,
          layout: aggregation.layout,
          counts: aggregation.counts.data[0],
          columns: {weight: {values: weights}},
          palette: [0xff000000, 0xffffffff],
          plan: getAggregationStylePlan({
            type: 'grid',
            config: {
              colorField: {name: 'weight'},
              colorScale: 'linear',
              visConfig: {colorAggregation}
            }
          })
        })
      );
    }
    const encoder = device.createCommandEncoder();
    aggregation.encode(encoder);
    for (const statistic of statistics) statistic.encode(encoder);
    device.submit(encoder.finish());
    const values = await Promise.all(statistics.map(statistic => statistic.readColorValues()));
    Object.entries(expected).forEach(([colorAggregation, [first, second]], index) => {
      const [actualFirst, actualSecond] = Array.from(values[index]);
      expect(actualFirst, colorAggregation).toBeCloseTo(first, 5);
      expect(actualSecond, colorAggregation).toBeCloseTo(second, 5);
    });
  } finally {
    const fence = device.createFence();
    await fence.signaled;
    fence.destroy();
    for (const statistic of statistics) statistic.destroy();
    aggregation.destroy();
    for (const vector of [positions, selectionMask, weights]) vector.destroy();
  }
});
