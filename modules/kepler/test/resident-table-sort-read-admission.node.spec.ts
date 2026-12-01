// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as arrow from 'apache-arrow';
import {Buffer} from '@luma.gl/core';
import {NullDevice} from '@luma.gl/core/test-utils';
import {expect, test, vi} from 'vitest';
import {GPUResidentExplorer} from '../src/exploration/gpu-resident-explorer';
import {GPUData, GPUVector} from '@luma.gl/graph/gpu-data';
import {
  KeplerComputeSession,
  KeplerSessionExplorer,
  type KeplerArrowDataset
} from '../src/session/compute-session';
import {ResidentTableGPUSorter} from '../../../examples/deck/kepler-compute/src/resident-table-gpu-sorter';
import {MAXIMUM_ORIGINAL_SORT_ROWS} from '../../../examples/deck/kepler-compute/src/original-table-sort';
import {withOriginalSourceTable} from '../../../examples/deck/kepler-compute/src/resident-table-provider';
import {estimateKeplerResidentRowCacheByteLength} from '../src/session/resident-dataset';

test.each([
  'codes',
  'validity'
] as const)('unaligned dictionary %s in a later chunk use only the bounded CPU route', async unaligned => {
  const device = new NullDevice({});
  const session = new KeplerComputeSession({device, memoryBudgetBytes: 16 * 1024 * 1024});
  const schema = [{name: 'label', format: 'uint32', dictionary: ['b', 'a']}] as const;
  const chunkLengths = [1, MAXIMUM_ORIGINAL_SORT_ROWS];
  const buffers: Buffer[] = [];
  const makeVector = (name: string, lastOffset: number) =>
    new GPUVector({
      name,
      type: 'data',
      format: 'uint32',
      data: chunkLengths.map((length, index) => {
        const byteOffset = index === 0 ? 0 : lastOffset;
        const data = new Uint8Array(length * 4 + 4);
        new DataView(data.buffer).setUint32(byteOffset, name === 'label' ? index : 1, true);
        const buffer = device.createBuffer({
          data,
          usage: Buffer.STORAGE | Buffer.COPY_SRC
        });
        buffers.push(buffer);
        return new GPUData({format: 'uint32', length, buffer, byteOffset, ownsBuffer: false});
      })
    });
  const request = session.registry.beginRequest('dictionary-sort-test', []);
  let sorter: ResidentTableGPUSorter | undefined;
  try {
    const dataset = session.adoptResidentDataset({
      id: 'dictionary-sort',
      schema,
      columns: {label: makeVector('label', unaligned === 'codes' ? 1 : 0)},
      validity: {label: makeVector('label-validity', unaligned === 'validity' ? 1 : 0)},
      request,
      cpuReservation: session.registry.reserveMemory(
        estimateKeplerResidentRowCacheByteLength(schema, chunkLengths),
        'cpu',
        'scratch'
      ),
      gpuReservation: session.registry.reserveMemory(
        buffers.reduce((total, buffer) => total + buffer.byteLength, 0),
        'gpu',
        'scratch'
      ),
      destroy: () => buffers.forEach(buffer => buffer.destroy())
    });
    if (!dataset) throw new Error('Expected an adopted dictionary dataset');
    const codes = dataset.value.columns['label'];
    const validity = dataset.value.analytics.validity['label'];
    const readCodes = vi.fn(() => codes);
    const readValidity = vi.fn(() => validity);
    Object.defineProperty(dataset.value.columns, 'label', {get: readCodes, enumerable: false});
    Object.defineProperty(dataset.value.analytics.validity, 'label', {
      get: readValidity,
      enumerable: false
    });
    const explorer = {
      dataset,
      isCurrent: true,
      readReadyRevision: async () => 1
    } as KeplerSessionExplorer;
    sorter = new ResidentTableGPUSorter({session, explorer, memoryBudgetBytes: 8 * 1024 * 1024});
    expect(sorter.planSort('label', MAXIMUM_ORIGINAL_SORT_ROWS)).toMatchObject({route: 'cpu'});
    expect(readCodes).toHaveBeenCalledOnce();
    expect(readValidity).toHaveBeenCalledOnce();
    expect(sorter.planSort('label', dataset.rowCount)).toEqual({
      route: 'refused',
      reason: expect.stringMatching(new RegExp(`${unaligned}.*uint32-aligned`))
    });
    await expect(
      sorter.readSortedRows({
        column: 'label',
        direction: 'ascending',
        population: 'all',
        offset: 0,
        limit: 1
      })
    ).rejects.toThrow(/uint32-aligned/);
    expect(readCodes).toHaveBeenCalledTimes(3);
    expect(readValidity).toHaveBeenCalledTimes(3);
    const page = {
      revision: 1,
      datasetRevision: dataset.revision,
      totalCount: 2,
      sourceRowIndices: Uint32Array.of(0, 1),
      columns: {},
      validity: {}
    };
    const provider = withOriginalSourceTable(
      {
        datasetId: dataset.id,
        sourceRevision: dataset.revision,
        maximumPageSize: 2,
        fields: [{name: 'label', sortable: true}],
        getRevision: () => '1',
        subscribe: () => () => {},
        async readPage({offset, limit, columns}) {
          expect(columns).toEqual([]);
          return {...page, sourceRowIndices: page.sourceRowIndices.slice(offset, offset + limit)};
        },
        async readRows(rows) {
          return {...page, sourceRowIndices: Uint32Array.from(rows)};
        }
      },
      dataset.value.source,
      () => true,
      dataset.value.resident,
      undefined,
      sorter
    );
    const result = await provider.readPage({
      view: 'original',
      population: 'selected',
      offset: 0,
      limit: 2,
      columns: ['label'],
      sort: {column: 'label', direction: 'ascending'}
    });
    expect(result?.sourceRowIndices).toEqual(Uint32Array.of(1, 0));
    expect(result?.columns['label']).toEqual(['a', 'b']);
  } finally {
    await sorter?.destroy();
    request.cancel();
    await session.destroy(Promise.resolve());
    device.destroy();
  }
});

test('all-row pages share read admission and skip the selected-count transfer', async () => {
  const device = new NullDevice({});
  const session = new KeplerComputeSession({device, memoryBudgetBytes: 8 * 1024 * 1024});
  const table = new arrow.Table({wide: arrow.makeVector(new BigInt64Array([2n, 1n]))});
  const source = {id: 'source', table, normalization: {float64: {mode: 'exact' as const}}};
  const dataset = session.importArrowDataset(source);
  const lease = session.registry.acquireDataset<KeplerArrowDataset>(dataset.id);
  const readSelectedCountValue = vi.fn(async () => 2);
  const resident = Object.assign(Object.create(GPUResidentExplorer.prototype), {
    revision: 5,
    encodedRevision: 4,
    destroyed: false,
    activeReads: 0,
    maximumConcurrentReads: 1,
    transferredBytes: 0,
    readSelectedCountValue
  });
  const explorer: KeplerSessionExplorer = Object.assign(
    Object.create(KeplerSessionExplorer.prototype),
    {
      dataset,
      lease,
      explorer: resident,
      isCurrentDataset: () => session.registry.getDataset(dataset.id)?.revision === dataset.revision
    }
  );
  const sorter = new ResidentTableGPUSorter({session, explorer, memoryBudgetBytes: 1024 * 1024});
  const rows = device.createBuffer({data: new Uint32Array([1, 0]), usage: Buffer.COPY_SRC});
  const encode = vi.fn();
  Reflect.set(sorter, 'program', {
    key: 'wide:ascending:all',
    revision: 5,
    rows,
    rowsOffset: 0,
    encode,
    destroy: () => rows.destroy(),
    reservation: {release: () => {}}
  });
  const submit = vi.spyOn(device, 'submit');
  const read = vi.spyOn(rows, 'readAsync');
  const request = {
    column: 'wide',
    direction: 'ascending',
    population: 'all',
    offset: 1,
    limit: 1
  } as const;
  try {
    expect(await sorter.readSortedRows(request)).toBeNull(); // Discarded encoding.
    resident.encodedRevision = 5;
    resident.activeReads = 1;
    expect(await sorter.readSortedRows(request)).toBeNull();
    resident.activeReads = 0;
    expect(await sorter.readSortedRows(request)).toEqual({
      rows: new Uint32Array([0]),
      totalCount: 2
    });
    expect(read).toHaveBeenCalledExactlyOnceWith(4, 4);
    expect(encode).not.toHaveBeenCalled();
    expect(submit).not.toHaveBeenCalled();
    expect(readSelectedCountValue).not.toHaveBeenCalled();
    expect(resident.transferredBytes).toBe(0);
    expect(resident.activeReads).toBe(0);
    expect(await sorter.readSortedRows({...request, population: 'selected', limit: 0})).toEqual({
      rows: new Uint32Array(0),
      totalCount: 2
    });
    expect(readSelectedCountValue).toHaveBeenCalledOnce();
    session.importArrowDataset({
      ...source,
      table: new arrow.Table({wide: arrow.makeVector(new BigInt64Array([3n]))})
    });
    expect(await sorter.readSortedRows(request)).toBeNull();
    expect(read).toHaveBeenCalledOnce();
  } finally {
    await sorter.destroy();
    await lease.release();
    await session.destroy(Promise.resolve());
    device.destroy();
  }
});
