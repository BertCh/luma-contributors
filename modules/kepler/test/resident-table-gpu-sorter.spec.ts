// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUData, GPUVector} from '@luma.gl/graph/gpu-data';
import * as arrow from 'apache-arrow';
import {expect, test, vi} from 'vitest';
import {requireTestDevice} from '../../analysis/test/utils/require-test-device';
import {KeplerComputeSession, type KeplerSessionExplorer} from '../src/session/compute-session';
import type {KeplerArrowDataset} from '../src/session/compute-session';
import type {KeplerDatasetSnapshot} from '../src/runtime/dataset-registry';
import {
  readWideWords,
  ResidentTableGPUSorter
} from '../../../examples/deck/kepler-compute/src/resident-table-gpu-sorter';
import {
  getPublishedTableSortMemoryBudgetBytes,
  type WideSortKind
} from '../../../examples/deck/kepler-compute/src/resident-table-sort-keys';

const USAGE = Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST;

function makeExplorer(
  dataset: KeplerDatasetSnapshot<KeplerArrowDataset>,
  selectionMask: GPUVector<'uint32'>,
  selectedCount: number
): KeplerSessionExplorer {
  return {
    dataset,
    selectionMask,
    isCurrent: true,
    allowIncompletePopulation: false,
    readReadyRevision: async () => 1,
    readSelectedCount: async () => ({
      revision: 1,
      datasetRevision: dataset.revision,
      selectedCount
    })
  } as KeplerSessionExplorer;
}

test.each([
  {labels: ['z', 'a', 'a'], codes: [2, 1, 3], keys: [0, 0, 0xffffffff]},
  {
    labels: ['z', 'a', 'a'],
    codes: [0xffffffff, 0, 3],
    keys: [0xffffffff, 1, 0xffffffff]
  },
  {
    labels: [],
    codes: [0, 0xffffffff, 1],
    keys: [0xffffffff, 0xffffffff, 0xffffffff]
  }
])('dictionary remap produces exact ranks and stable rows for $codes', async ({
  labels,
  codes,
  keys
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const session = new KeplerComputeSession({
    device,
    memoryBudgetBytes: 64 * 1024 * 1024
  });
  const dataset = session.importArrowDataset({
    id: 'dictionary',
    table: new arrow.Table({label: arrow.vectorFromArray(['z', 'a', 'a'])})
  });
  const codeVector = new GPUVector({
    name: 'label',
    type: 'data',
    format: 'uint32',
    ownsData: true,
    data: [[], codes.slice(0, 2), [], codes.slice(2)].map((words, chunkIndex) => {
      const byteOffset = chunkIndex === 3 ? 260 : 0;
      const physical = new Uint32Array(byteOffset / 4 + Math.max(words.length, 1));
      physical.set(words, byteOffset / 4);
      return new GPUData({
        format: 'uint32',
        buffer: device.createBuffer({data: physical, usage: USAGE}),
        ownsBuffer: true,
        byteOffset,
        length: words.length
      });
    })
  });
  // Supply physical dictionary layouts Arrow import normally canonicalizes.
  Reflect.set(dataset.value.columns, 'label', codeVector);
  const dictionary = dataset.value.prepared.dictionaries['label']!;
  Reflect.set(dataset.value, 'prepared', {
    ...dataset.value.prepared,
    dictionaries: {
      ...dataset.value.prepared.dictionaries,
      label: {...dictionary, values: labels}
    }
  });
  const explorer = makeExplorer(dataset, codeVector, 3);
  const sorter = new ResidentTableGPUSorter({
    session,
    explorer,
    memoryBudgetBytes: 32 * 1024 * 1024
  });
  const compile = vi.spyOn(GPUCommandGraph.prototype, 'compile');
  const allocate = vi.spyOn(device, 'createBuffer');
  const createEncoder = device.createCommandEncoder.bind(device);
  const copies: string[] = [];
  const encoderSpy = vi.spyOn(device, 'createCommandEncoder').mockImplementation(props => {
    const encoder = createEncoder(props);
    const copy = encoder.copyBufferToBuffer.bind(encoder);
    vi.spyOn(encoder, 'copyBufferToBuffer').mockImplementation(options => {
      copies.push(options.destinationBuffer.id);
      copy(options);
    });
    return encoder;
  });
  try {
    for (const direction of ['ascending', 'descending'] as const) {
      const result = await sorter.readSortedRows({
        column: 'label',
        direction,
        population: 'all',
        offset: 0,
        limit: 3
      });
      const expected = [0, 1, 2].sort(
        (first, second) =>
          (direction === 'ascending' ? 1 : -1) * (keys[first] - keys[second]) || first - second
      );
      expect(result?.rows).toEqual(new Uint32Array(expected));
      const keyBuffer = [...allocate.mock.results]
        .reverse()
        .find(allocation => allocation.value?.id === 'table-sort-rank-keys')!.value as Buffer;
      const bytes = await keyBuffer.readAsync();
      expect([...new Uint32Array(bytes.buffer, bytes.byteOffset, 3)]).toEqual(keys);
      const remapIndex = compile.mock.contexts
        .map(graph => (graph as GPUCommandGraph).id)
        .lastIndexOf('table-sort-rank-remap');
      const remap = compile.mock.results[remapIndex].value;
      expect(remap.stats.nodeOrder).toEqual(['rank-remap-1', 'rank-remap-3']);
      expect(remap.preflight).toMatchObject({
        commandCount: 0,
        maximumInvocationCount: 0,
        readByteLength: 0,
        writeByteLength: 0
      });
    }
    expect(copies).not.toContain('table-sort-selected');
  } finally {
    encoderSpy.mockRestore();
    compile.mockRestore();
    allocate.mockRestore();
    await sorter.destroy();
    codeVector.destroy();
    await session.destroy(Promise.resolve());
  }
});

const WIDE_SORT_KINDS = ['float64', 'wide-int64', 'wide-uint64'] as const;

test.each(WIDE_SORT_KINDS)(
  'GPU SQL sort matches CPU word ordering for %s pages above the CPU threshold',
  checkWideSortPages,
  120_000
);

async function checkWideSortPages(kind: WideSortKind) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rowCount = 300_000;
  const floats = [0, -0, 1.5, -2.5, NaN, Infinity, -Infinity, null, 1.5 + 2 ** -40, null];
  const signed = [-(1n << 63n), (1n << 63n) - 1n, -1n, 0n, 1n, 1n << 32n, null];
  const unsigned = [0n, 1n, (1n << 64n) - 1n, 1n << 63n, 1n << 32n, null];
  const values: arrow.Vector =
    kind === 'float64'
      ? arrow.vectorFromArray(
          Array.from({length: rowCount}, (_, row) => floats[row % floats.length]),
          new arrow.Float64()
        )
      : arrow.vectorFromArray(
          Array.from({length: rowCount}, (_, row) => {
            const words = kind === 'wide-int64' ? signed : unsigned;
            return words[row % words.length];
          }),
          kind === 'wide-int64' ? new arrow.Int64() : new arrow.Uint64()
        );
  // Arrow validity hides these payloads from host consumers. The two-word sort still orders
  // the low words within the invalid high-word class.
  for (const chunk of values.data) {
    const payload = new Uint32Array(
      chunk.values.buffer,
      chunk.values.byteOffset,
      chunk.values.byteLength / 4
    );
    for (let row = 0; row < chunk.length; row++) {
      if (!chunk.getValid(row)) payload[row * 2] = 1 + (row % 13);
    }
  }
  const source = new arrow.Table({wide: values});
  const session = new KeplerComputeSession({
    device,
    memoryBudgetBytes: 256 * 1024 * 1024
  });
  const dataset = session.importArrowDataset({
    id: 'wide',
    table: source.slice(0, 100_003).concat(source.slice(100_003)),
    normalization: {
      float64: {
        mode: 'round',
        maximumAbsoluteError: 0,
        maximumRelativeError: 1e-6
      }
    }
  });
  const maskWords = Uint32Array.from({length: rowCount}, (_, row) => Number(row % 11 !== 0));
  const selectedCount = maskWords.reduce((total, selected) => total + selected, 0);
  const maskBuffer = device.createBuffer({data: maskWords, usage: USAGE});
  const mask = new GPUVector({
    name: 'mask',
    type: 'data',
    format: 'uint32',
    ownsData: true,
    data: [
      new GPUData({
        format: 'uint32',
        buffer: maskBuffer,
        ownsBuffer: true,
        length: rowCount
      })
    ]
  });
  const explorer = makeExplorer(dataset, mask, selectedCount);
  const sorter = new ResidentTableGPUSorter({
    session,
    explorer,
    memoryBudgetBytes: getPublishedTableSortMemoryBudgetBytes(rowCount)
  });
  const compile = vi.spyOn(GPUCommandGraph.prototype, 'compile');
  const compiledWideSqlGraphs = () =>
    compile.mock.contexts.filter(
      graph => (graph as GPUCommandGraph).id === 'kepler-table-wide-sort'
    ).length;
  try {
    expect(sorter.planSort('wide', selectedCount).route).toBe('gpu');
    const words = readWideWords(dataset.value.source.getChild('wide')!, kind, rowCount);
    for (const [directionIndex, direction] of (['ascending', 'descending'] as const).entries()) {
      const request = {
        column: 'wide',
        direction,
        population: 'selected' as const
      };
      const directionSign = direction === 'ascending' ? 1 : -1;
      // The high-word pass treats invalid high words as equal, preserving low-word order.
      // Equal words retain source row order in both directions.
      const ordered = Uint32Array.from(maskWords.keys())
        .filter(row => maskWords[row] === 1)
        .sort(
          (first, second) =>
            words.valid[second] - words.valid[first] ||
            (words.valid[first] ? directionSign * (words.hi[first] - words.hi[second]) : 0) ||
            directionSign * (words.lo[first] - words.lo[second]) ||
            first - second
        );
      const pageSize = 130;
      const offsets = [0, pageSize, Math.floor(selectedCount / 2), selectedCount - 63];
      if (kind === 'float64') {
        const firstZero = ordered.findIndex(row => values.get(row) === 0);
        const zeroOffset = firstZero + pageSize;
        const zeroRows = ordered.subarray(zeroOffset, zeroOffset + pageSize);
        expect(zeroRows.every(row => values.get(row) === 0)).toBe(true);
        expect(zeroRows.some(row => Object.is(values.get(row), 0))).toBe(true);
        expect(zeroRows.some(row => Object.is(values.get(row), -0))).toBe(true);
        offsets.push(zeroOffset);
      }
      for (const offset of offsets) {
        const page = {...request, offset, limit: pageSize};
        const actual = await sorter.readSortedRows(page);
        expect(compiledWideSqlGraphs()).toBe(directionIndex + 1);
        expect(actual).toEqual({
          rows: ordered.slice(offset, offset + page.limit),
          totalCount: selectedCount
        });
      }
    }
  } finally {
    compile.mockRestore();
    await sorter.destroy();
    mask.destroy();
    await session.destroy(Promise.resolve());
  }
}
