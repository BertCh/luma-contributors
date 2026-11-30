// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as arrow from 'apache-arrow';
import {Buffer} from '@luma.gl/core';
import {NullDevice} from '@luma.gl/core/test-utils';
import {expect, test, vi} from 'vitest';
import {GPUResidentExplorer} from '../src/exploration/gpu-resident-explorer';
import {
  KeplerComputeSession,
  KeplerSessionExplorer,
  type KeplerArrowDataset
} from '../src/session/compute-session';
import {ResidentTableGPUSorter} from '../../../examples/deck/kepler-compute/src/resident-table-gpu-sorter';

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
