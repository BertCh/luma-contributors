// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUNetworkReachability} from '../../../src/gpu-network/network-reachability/index';
import {
  GPUCellWeights,
  type GPUCellWeightsProps
} from '../../../src/gpu-spatial-analysis/cell-weights/index';
import {
  GPUGlobalSpatialStatistics,
  GPU_GLOBAL_SPATIAL_STATISTICS_LAYOUT
} from '../../../src/gpu-spatial-analysis/global-spatial-statistics/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  BORDER_CELLS,
  computeCellWeightsOracle,
  getLowWordFixture,
  ISLAND_CELL,
  MISSING_BRIDGE_CELLS,
  PENTAGON_CELL,
  RADIUS_BOUNDARY_CELLS,
  RADIX_FIRST_DUPLICATE_CELLS,
  SHUFFLED_PENTAGON_DISK
} from './cell-weights-oracle';

const NEIGHBOR_CANARY = 0xdecafbad;
const WEIGHT_CANARY = -17;
type Options = Pick<
  GPUCellWeightsProps,
  'radius' | 'includeSelf' | 'normalization' | 'duplicatePolicy'
>;

/** Allocate fixed-size ports and replay the same compiled graph with new cell words. */
function createFixture(
  device: Device,
  rowCount: number,
  capacity: number,
  options: Options,
  consumers: {
    startNode?: number;
    statisticsMode?: 'tiled' | 'reference';
    chunkedStatistics?: boolean;
  } = {}
) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const track = (buffer: Buffer) => {
    buffers.push(buffer);
    return buffer;
  };
  const makeOutput = <Format extends 'uint32' | 'float32'>(
    name: string,
    format: Format,
    length: number
  ) => {
    const buffer = track(createOutputBuffer(device, length));
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, length)};
  };
  const makeGuardedOutput = <Format extends 'uint32' | 'float32'>(name: string, format: Format) => {
    const backing = makeOutput(name, format, capacity + 2);
    return {
      buffer: backing.buffer,
      view: graph.createDataView(backing.view.buffer, {format, byteOffset: 4, length: capacity})
    };
  };
  const input = track(createInputBuffer(device, new Uint32Array(2 * (rowCount + 1))));
  const inputView = importGraphBuffer(graph, 'cells', input, 'uint32x2');
  const offsets = makeOutput('offsets', 'uint32', rowCount + 1);
  const neighbors = makeGuardedOutput('neighbors', 'uint32');
  const weights = makeGuardedOutput('weights', 'float32');
  const costs = makeGuardedOutput('costs', 'float32');
  const count = makeOutput('count', 'uint32', 1);
  const requiredCount = makeOutput('required-count', 'uint32', 1);
  const overflow = makeOutput('overflow', 'uint32', 1);
  const invalidCount = makeOutput('invalid-count', 'uint32', 1);
  const complete = makeOutput('complete', 'uint32', 1);
  const producer = new GPUCellWeights({
    ...options,
    cells: graph.createDataView(inputView.buffer, {
      format: 'uint32x2',
      length: rowCount,
      byteOffset: 8
    }),
    output: {
      offsets: offsets.view,
      neighbors: neighbors.view,
      weights: weights.view,
      costs: costs.view,
      status: {
        count: count.view,
        requiredCount: requiredCount.view,
        overflow: overflow.view,
        invalidCount: invalidCount.view,
        complete: complete.view
      }
    }
  });
  graph.add(producer);
  const route =
    consumers.startNode === undefined
      ? undefined
      : {
          startNode: consumers.startNode,
          costs: makeOutput('route-costs', 'float32', rowCount),
          incomplete: makeOutput('route-incomplete', 'uint32', 1),
          converged: makeOutput('route-converged', 'uint32', 1)
        };
  if (route) {
    const startNodes = track(createInputBuffer(device, new Uint32Array([route.startNode])));
    graph.add(
      new GPUNetworkReachability({
        topology: producer.networkTopology,
        startNodes: importGraphBuffer(graph, 'start', startNodes, 'uint32', 1),
        maximumIterations: 6,
        localIterations: 1,
        output: {
          costs: route.costs.view,
          status: {inputIncomplete: route.incomplete.view, converged: route.converged.view}
        }
      })
    );
  }
  const statistics = consumers.statisticsMode && {
    summary: makeOutput(
      'statistics-summary',
      'float32',
      GPU_GLOBAL_SPATIAL_STATISTICS_LAYOUT.length
    ),
    counts: makeOutput('statistics-counts', 'uint32', 3),
    overflow: makeOutput('statistics-overflow', 'uint32', 1),
    incomplete: makeOutput('statistics-incomplete', 'uint32', 1)
  };
  if (statistics) {
    const values = track(
      createInputBuffer(device, new Float32Array([1, 99, 2, 4].slice(0, rowCount)))
    );
    const {status: weightsStatus, ...chunkWeights} = producer.outputWeights;
    graph.add(
      new GPUGlobalSpatialStatistics({
        weights: consumers.chunkedStatistics
          ? {
              rowCount,
              chunks: [{rowStart: 0, rowCount, weights: chunkWeights}],
              status: weightsStatus
            }
          : producer.outputWeights,
        values: importGraphBuffer(graph, 'statistics-values', values, 'float32', rowCount),
        mode: consumers.statisticsMode,
        statistics: ['moran'],
        output: {
          summary: statistics.summary.view,
          counts: statistics.counts.view,
          status: {overflow: statistics.overflow.view, inputIncomplete: statistics.incomplete.view}
        }
      })
    );
  }
  const compiled = graph.compile();
  return {
    async compare(cells: readonly string[]) {
      expect(cells).toHaveLength(rowCount);
      const words = new Uint32Array(2 * (rowCount + 1));
      for (const [row, cell] of cells.entries()) {
        const key = BigInt(`0x${cell}`);
        words[2 * (row + 1)] = Number(key & 0xffffffffn);
        words[2 * (row + 1) + 1] = Number(key >> 32n);
      }
      input.write(words);
      neighbors.buffer.write(new Uint32Array(capacity + 2).fill(NEIGHBOR_CANARY));
      weights.buffer.write(new Float32Array(capacity + 2).fill(WEIGHT_CANARY));
      costs.buffer.write(new Float32Array(capacity + 2).fill(WEIGHT_CANARY));
      submitGraph(device, compiled, undefined);

      const expected = computeCellWeightsOracle(cells, capacity, options);
      const [actualCount] = await readUint32(count.buffer);
      expect({
        count: actualCount,
        requiredCount: (await readUint32(requiredCount.buffer))[0],
        overflow: (await readUint32(overflow.buffer))[0],
        invalidCount: (await readUint32(invalidCount.buffer))[0],
        complete: (await readUint32(complete.buffer))[0]
      }).toEqual(expected.status);
      const actualOffsets = await readUint32(offsets.buffer);
      expect(actualOffsets).toEqual(expected.offsets);
      expect(actualOffsets[rowCount]).toBe(actualCount);
      const actualNeighbors = await readUint32(neighbors.buffer);
      const actualWeights = await readFloat32(weights.buffer);
      const actualCosts = await readFloat32(costs.buffer);
      const liveNeighbors = actualNeighbors.slice(1, 1 + actualCount);
      expect(liveNeighbors).toEqual(expected.neighbors);
      expect(actualCosts.slice(1, 1 + actualCount)).toEqual(expected.costs);
      for (const [slot, expectedWeight] of expected.weights.entries()) {
        const weight = actualWeights[slot + 1];
        expect(Number.isFinite(weight)).toBe(true);
        expect(Math.abs(weight - expectedWeight)).toBeLessThanOrEqual(1e-7);
      }
      for (const index of [0, capacity + 1]) {
        expect(actualNeighbors[index]).toBe(NEIGHBOR_CANARY);
        expect(actualWeights[index]).toBe(WEIGHT_CANARY);
        expect(actualCosts[index]).toBe(WEIGHT_CANARY);
      }
      return {
        offsets: actualOffsets,
        neighbors: liveNeighbors,
        route: route && {
          costs: await readFloat32(route.costs.buffer),
          incomplete: (await readUint32(route.incomplete.buffer))[0],
          converged: (await readUint32(route.converged.buffer))[0]
        },
        statistics: statistics && {
          moran: (await readFloat32(statistics.summary.buffer))[
            GPU_GLOBAL_SPATIAL_STATISTICS_LAYOUT.moran
          ],
          counts: await readUint32(statistics.counts.buffer),
          overflow: (await readUint32(statistics.overflow.buffer))[0],
          incomplete: (await readUint32(statistics.incomplete.buffer))[0]
        }
      };
    },
    destroy() {
      compiled.destroy();
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

it('maps the full pentagon disk to sorted original rows independently of input order', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, 7, 32, {});
  try {
    await fixture.compare(SHUFFLED_PENTAGON_DISK);
    await fixture.compare(SHUFFLED_PENTAGON_DISK.slice().reverse());
    await fixture.compare(Array<string>(7).fill('0'));
    await fixture.compare(SHUFFLED_PENTAGON_DISK);
  } finally {
    fixture.destroy();
  }
});

it('routes along the supplied border subset with unit edge costs and preserves the island', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, 4, 8, {normalization: 'row'}, {startNode: 0});
  try {
    expect((await fixture.compare(BORDER_CELLS)).route).toEqual({
      costs: [0, Infinity, 1, 2],
      incomplete: 0,
      converged: 1
    });
  } finally {
    fixture.destroy();
  }
});

it('matches radius-two disks with the bridge outside the supplied set', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, 3, 5, {radius: 2});
  try {
    await fixture.compare(MISSING_BRIDGE_CELLS);
  } finally {
    fixture.destroy();
  }
});

it('keeps distance eight and excludes distance nine from the origin', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, 3, 6, {radius: 8});
  try {
    const {offsets, neighbors} = await fixture.compare(RADIUS_BOUNDARY_CELLS);
    expect(offsets).toEqual([0, 1, 3, 4]);
    expect(neighbors).toEqual([1, 0, 2, 1]);
  } finally {
    fixture.destroy();
  }
});

it('applies duplicate and self policies, publishes a truncated row, and resets on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, 4, 3, {
    duplicatePolicy: 'first',
    includeSelf: true,
    normalization: 'row'
  });
  try {
    await fixture.compare([PENTAGON_CELL, BORDER_CELLS[0], PENTAGON_CELL, '0']);
    await fixture.compare(['0', PENTAGON_CELL, 'ffffffffffffffff', '0']);
  } finally {
    fixture.destroy();
  }
});

it('uses both H3 key words and excludes all duplicate rows on the radix route', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const lowWordCells = getLowWordFixture();
  const fixture = createFixture(device, 513, 32, {});
  try {
    await fixture.compare([...lowWordCells, PENTAGON_CELL, ...Array<string>(506).fill('0')]);
    await fixture.compare([
      lowWordCells[3],
      ...lowWordCells.slice().reverse(),
      ...Array<string>(506).fill('0')
    ]);
  } finally {
    fixture.destroy();
  }
});

it('keeps the lowest duplicate row on the radix route', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, 513, 4, {duplicatePolicy: 'first'});
  try {
    const {offsets, neighbors} = await fixture.compare(RADIX_FIRST_DUPLICATE_CELLS);
    expect(offsets.slice(0, 3)).toEqual([0, 1, 2]);
    expect(offsets.slice(512)).toEqual([2, 2]);
    expect(neighbors).toEqual([1, 0]);
  } finally {
    fixture.destroy();
  }
});

it('treats different hexadecimal spellings as the same duplicate cell', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, 2, 2, {includeSelf: true});
  try {
    await fixture.compare([PENTAGON_CELL, PENTAGON_CELL.toUpperCase()]);
  } finally {
    fixture.destroy();
  }
});

it('qualifies converged reachability on truncated cell topology and clears the flag on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, 2, 1, {}, {startNode: 1});
  try {
    const partial = await fixture.compare([PENTAGON_CELL, BORDER_CELLS[0]]);
    expect(partial.offsets).toEqual([0, 1, 1]);
    expect(partial.neighbors).toEqual([1]);
    expect(partial.route).toEqual({costs: [Infinity, 0], incomplete: 1, converged: 1});
    const complete = await fixture.compare([PENTAGON_CELL, ISLAND_CELL]);
    expect(complete.route).toEqual({costs: [Infinity, 0], incomplete: 0, converged: 1});
  } finally {
    fixture.destroy();
  }
});

it.each([
  ['tiled', false],
  ['tiled', true],
  ['reference', false],
  ['reference', true]
] as const)('global %s Moran honors the certificate with overflow clear (chunked %s)', async (statisticsMode, chunkedStatistics) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, 4, 8, {}, {statisticsMode, chunkedStatistics});
  try {
    for (const cells of [
      BORDER_CELLS,
      [BORDER_CELLS[0], '0', ...BORDER_CELLS.slice(2)],
      BORDER_CELLS
    ]) {
      const {statistics} = await fixture.compare(cells);
      expect(statistics?.overflow).toBe(0);
      if (cells[1] === '0') {
        expect(statistics?.incomplete).toBe(1);
        expect(statistics?.moran).toBeNaN();
      } else {
        expect(statistics?.incomplete).toBe(0);
        // The retained path has values [1, 2, 4] and centered values [-4, -1, 5] / 3.
        // Moran's I is (3 / 4) * (2 * (4 - 5)) / (16 + 1 + 25).
        expect(statistics?.moran).toBeCloseTo(-1 / 28, 5);
      }
    }
  } finally {
    fixture.destroy();
  }
});

it('counts a single valid radius-zero cell as an island with one allocated slot', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createFixture(device, 1, 1, {radius: 0}, {statisticsMode: 'tiled'});
  try {
    const {offsets, neighbors, statistics} = await fixture.compare([PENTAGON_CELL]);
    expect(offsets).toEqual([0, 0]);
    expect(neighbors).toEqual([]);
    expect(statistics).toEqual({moran: NaN, counts: [0, 1, 0], overflow: 0, incomplete: 0});
  } finally {
    fixture.destroy();
  }
});
