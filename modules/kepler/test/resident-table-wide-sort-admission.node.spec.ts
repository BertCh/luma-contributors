// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ComputePipeline, type ComputePipelineProps, type Device} from '@luma.gl/core';
import {NullDevice} from '@luma.gl/core/test-utils';
import * as arrow from 'apache-arrow';
import {expect, test, vi} from 'vitest';
import {KeplerComputeSession, type KeplerSessionExplorer} from '../src';
import {MAXIMUM_ORIGINAL_SORT_ROWS} from '../../../examples/deck/kepler-compute/src/original-table-sort';
import {
  ResidentTableGPUSorter,
  type ResidentTableGPUSortRequest
} from '../../../examples/deck/kepler-compute/src/resident-table-gpu-sorter';
import {getPublishedTableSortMemoryBudgetBytes} from '../../../examples/deck/kepler-compute/src/resident-table-sort-keys';

type Kind = 'float64' | 'int64' | 'uint64';
type PrepareSort = (
  population: ResidentTableGPUSortRequest['population'],
  budget: number
) => Promise<number>;

const MEBIBYTE = 1024 * 1024;
const MINIMUM_WIDE_SORT_ROWS = MAXIMUM_ORIGINAL_SORT_ROWS + 1;
const DEVICE_LIMITS = [
  {maxStorageBufferBindingSize: 128 * MEBIBYTE, maxBufferSize: 256 * MEBIBYTE},
  {maxStorageBufferBindingSize: 2 ** 31, maxBufferSize: 2 ** 32 - 4}
] as const;

// Compile real command graphs and allocate real NullDevice buffers without submitting GPU work.
class PlanningPipeline extends ComputePipeline {
  readonly device: Device;
  readonly handle = null;

  constructor(device: Device, props: ComputePipelineProps) {
    super(device, props);
    this.device = device;
  }

  setBindings(): void {}
  protected override destroyHandle(): void {}
}

function makeWideColumn(kind: Kind, length: number): arrow.Vector {
  const nullBitmap = new Uint8Array(Math.ceil(length / 8)).fill(0b1111_1110);
  const nullCount = Math.ceil(length / 8);
  switch (kind) {
    case 'float64':
      return arrow.makeVector(
        arrow.makeData({
          type: new arrow.Float64(),
          data: new Float64Array(length).fill(1.5),
          nullBitmap,
          nullCount,
          length
        })
      );
    case 'int64':
      return arrow.makeVector(
        arrow.makeData({
          type: new arrow.Int64(),
          data: new BigInt64Array(length).fill(-10_000_000_000n),
          nullBitmap,
          nullCount,
          length
        })
      );
    case 'uint64':
      return arrow.makeVector(
        arrow.makeData({
          type: new arrow.Uint64(),
          data: new BigUint64Array(length).fill(10_000_000_000n),
          nullBitmap,
          nullCount,
          length
        })
      );
  }
}

async function withSortProbe(
  kind: Kind,
  rowCount: number,
  limits: {maxStorageBufferBindingSize: number; maxBufferSize: number},
  check: (prepare: PrepareSort) => Promise<void>
): Promise<void> {
  const device = new NullDevice({_cachePipelines: false, _cacheShaders: false});
  Object.defineProperty(device, 'type', {value: 'webgpu'});
  for (const [name, value] of Object.entries({
    ...limits,
    maxComputeWorkgroupsPerDimension: 65_535,
    maxStorageBuffersPerShaderStage: 16
  }))
    Object.defineProperty(device.limits, name, {value});
  const session = new KeplerComputeSession({device, memoryBudgetBytes: 4 * 2 ** 30});
  const pipeline = vi.spyOn(device, 'createComputePipeline').mockImplementation(props => {
    expect(session.registry.memoryUsage.reservedBytes.gpu).toBeGreaterThan(0);
    return new PlanningPipeline(device, props!);
  });
  try {
    const dataset = session.importArrowDataset({
      id: 'wide',
      table: new arrow.Table({wide: makeWideColumn(kind, rowCount)}),
      normalization: {
        float64: {mode: 'round', maximumAbsoluteError: 0, maximumRelativeError: 1e-6}
      }
    });
    // Preparation never reads the explorer's selection mask. At the first GPU-planned size,
    // the selected population must include every row to stay above the CPU cutoff.
    const explorer = {
      dataset,
      isCurrent: true,
      allowIncompletePopulation: false
    } as unknown as KeplerSessionExplorer;
    await check(async (population, budget) => {
      expect(session.registry.memoryUsage.availableBytes).toBeGreaterThanOrEqual(budget);
      const sorter = new ResidentTableGPUSorter({session, explorer, memoryBudgetBytes: budget});
      try {
        const populationRows =
          population === 'all'
            ? rowCount
            : Math.max(MINIMUM_WIDE_SORT_ROWS, rowCount - Math.ceil(rowCount / 11));
        expect(sorter.planSort('wide', populationRows).route).toBe('gpu');
        const program = await (
          sorter as unknown as {
            getProgram(
              request: ResidentTableGPUSortRequest
            ): Promise<{accountedByteLength: number}>;
          }
        ).getProgram({column: 'wide', direction: 'ascending', population, offset: 0, limit: 3});
        expect(session.registry.memoryUsage.reservedBytes.gpu).toBe(program.accountedByteLength);
        return program.accountedByteLength;
      } finally {
        await sorter.destroy();
        expect(session.registry.memoryUsage.reservedBytes.gpu).toBe(0);
      }
    });
  } finally {
    pipeline.mockRestore();
    await session.destroy(Promise.resolve());
    device.destroy();
  }
}

// Phase 1 measurements for both populations and all three kinds.
const cases = [
  {rowCount: MINIMUM_WIDE_SORT_ROWS, twoPassBudget: 32_571_516, expectedBytes: 18_874_448},
  {rowCount: 300_000, twoPassBudget: 37_265_536, expectedBytes: 21_600_008},
  {rowCount: 1_048_576, twoPassBudget: 130_088_960, expectedBytes: 75_497_480},
  {rowCount: 12_582_912, twoPassBudget: 1_661_009_920, expectedBytes: 956_301_320}
].flatMap(fixture => (['float64', 'int64', 'uint64'] as const).map(kind => ({...fixture, kind})));

test.each(cases)('$rowCount $kind rows fit the published and former two-pass budgets', async ({
  rowCount,
  kind,
  twoPassBudget,
  expectedBytes
}) => {
  await withSortProbe(kind, rowCount, DEVICE_LIMITS[0], async prepare => {
    const publishedBudget = getPublishedTableSortMemoryBudgetBytes(rowCount);
    for (const population of ['all', 'selected'] as const) {
      await expect(prepare(population, publishedBudget), population).resolves.toBe(expectedBytes);
      await expect(prepare(population, twoPassBudget), population).resolves.toBe(expectedBytes);
    }
  });
}, 120_000);

test('the SQL sort prepares with 2 GiB storage bindings and a 4 GiB minus 4 byte buffer cap', async () => {
  const rowCount = 300_000;
  await withSortProbe('int64', rowCount, DEVICE_LIMITS[1], async prepare => {
    const budget = getPublishedTableSortMemoryBudgetBytes(rowCount);
    await expect(prepare('selected', budget)).resolves.toBeLessThanOrEqual(budget);
  });
});

test('the SQL sort admits the last row that fits a storage binding', async () => {
  // Scale the storage boundary down for a real max/max+1 allocation under NullDevice.
  // All row-sized buffers are separate packed uint32 vectors.
  const boundary = 300_000;
  const limits = {maxStorageBufferBindingSize: boundary * 4, maxBufferSize: boundary * 8};
  for (const rowCount of [boundary, boundary + 1]) {
    await withSortProbe('int64', rowCount, limits, async prepare => {
      const budget = getPublishedTableSortMemoryBudgetBytes(rowCount);
      if (rowCount === boundary) {
        await expect(prepare('selected', budget)).resolves.toBeLessThanOrEqual(budget);
      } else {
        await expect(prepare('selected', budget)).rejects.toThrow(
          'GPUDataFrame analytics output exceeds available GPU buffer capacity'
        );
      }
    });
  }
});
