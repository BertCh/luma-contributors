// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as arrow from 'apache-arrow';
import {NullDevice} from '@luma.gl/core/test-utils';
import {expect, test, vi} from 'vitest';
import {KeplerComputeSession} from '../src/session/compute-session';
import {DuckDBRuntime} from '../../../examples/deck/kepler-compute/src/duckdb-runtime';
import {ResidentSqlGpuRuntime} from '../../../examples/deck/kepler-compute/src/resident-sql-gpu-runtime';

const makeTable = (value: number) => arrow.tableFromArrays({value: new Float32Array([value])});

// Promise.withResolvers is ES2024; the test typecheck targets ES2022 lib.
function createDeferredTable() {
  let resolve!: (table: arrow.Table) => void;
  const promise = new Promise<arrow.Table>(promiseResolve => {
    resolve = promiseResolve;
  });
  return {promise, resolve};
}

async function createFixture(extraSources: Readonly<Record<string, number>> = {}) {
  const device = new NullDevice({});
  const session = new KeplerComputeSession({device, memoryBudgetBytes: 1024 * 1024});
  session.importArrowDataset({id: 'source', table: makeTable(1)});
  for (const [id, value] of Object.entries(extraSources))
    session.importArrowDataset({id, table: makeTable(value)});
  const connection = {
    query: vi.fn(async (_sql: string) => makeTable(2)),
    getTableNames: vi.fn(async (sql: string) => {
      const name = /^SELECT value FROM "?([^"]+)"?$/.exec(sql)?.[1];
      return name ? [name] : [];
    }),
    insertArrowTable: vi.fn(async (_table: arrow.Table, _options: {name: string}) => {}),
    destroy: vi.fn(async () => {})
  };
  const runtime = new DuckDBRuntime({
    session,
    datasetId: 'source',
    createConnection: async () => connection
  });
  await runtime.initialize();
  await runtime.registerSource();
  return {
    device,
    session,
    connection,
    runtime,
    async destroy() {
      await runtime.destroy();
      await session.destroy(Promise.resolve());
      device.destroy();
    }
  };
}

test('DuckDB and GPU SQL give the physical observations dataset priority over the active source', async () => {
  const fixture = await createFixture({Observations: 7});
  const {runtime, session, connection} = fixture;
  const gpu = new ResidentSqlGpuRuntime(session);
  try {
    expect(gpu.getRegistration().tables).toContainEqual({
      name: 'Observations',
      datasetId: 'Observations',
      columnCount: 1
    });
    const sql = 'SELECT value FROM "observations"';
    await runtime.runSql(sql);
    const registrations = connection.insertArrowTable.mock.calls.filter(
      ([, options]) => options.name.toLowerCase() === 'observations'
    );
    expect(registrations.map(([table]) => table.getChild('value')?.get(0))).toEqual([7]);
    expect(connection.query).toHaveBeenCalledExactlyOnceWith(sql);
    session.importArrowDataset({id: 'Observations', table: makeTable(8)});
    await expect(runtime.runSql(sql)).rejects.toThrow(/table observations changed/i);
    expect(connection.query).toHaveBeenCalledTimes(1);
  } finally {
    gpu.destroy();
    await fixture.destroy();
  }
});

test('DuckDB refuses to reuse an active-source alias after a physical dataset claims it', async () => {
  const fixture = await createFixture();
  const gpu = new ResidentSqlGpuRuntime(fixture.session);
  const observationsOwner = () =>
    gpu.getRegistration().tables.find(table => table.name.toLowerCase() === 'observations')
      ?.datasetId;
  try {
    expect(observationsOwner()).toBe('source');
    fixture.session.importArrowDataset({id: 'observations', table: makeTable(7)});
    expect(observationsOwner()).toBe('observations');
    await expect(fixture.runtime.runSql('SELECT value FROM observations')).rejects.toThrow(
      /table observations changed/i
    );
    expect(fixture.connection.query).not.toHaveBeenCalled();
  } finally {
    gpu.destroy();
    await fixture.destroy();
  }
});

test('a physical dataset name takes precedence over a colliding bare alias on both backends', async () => {
  const fixture = await createFixture({'other-source': 9, other_source: 7, É: 5, é: 3});
  const {session, runtime, connection} = fixture;
  const gpu = new ResidentSqlGpuRuntime(session);
  try {
    for (const [name, value] of [
      ['other_source', 7],
      ['other-source', 9],
      ['É', 5],
      ['é', 3]
    ] as const) {
      expect(gpu.getRegistration().tables.find(table => table.name === name)?.datasetId).toBe(name);
      await runtime.runSql(`SELECT value FROM "${name}"`);
      const registrations = connection.insertArrowTable.mock.calls.filter(
        ([, options]) => options.name === name
      );
      expect(registrations.map(([table]) => table.getChild('value')?.get(0))).toEqual([value]);
    }
  } finally {
    gpu.destroy();
    await fixture.destroy();
  }
});

test('SQL preview exposes a stable borrowed generation without upload and import reuses its resident result', async () => {
  const fixture = await createFixture();
  const {runtime, device} = fixture;
  const createBuffer = vi.spyOn(device, 'createBuffer');
  try {
    await runtime.runSql('SELECT value FROM observations');
    const result = runtime.currentResult!;
    expect(result.generation).toBe(1);
    expect(result.source).toEqual({datasetId: 'source', revision: 1});
    expect(result.relations).toEqual([{name: 'observations', datasetId: 'source', revision: 1}]);
    expect(Object.isFrozen(result.relations)).toBe(true);
    expect(Object.isFrozen(result.relations[0])).toBe(true);
    expect(result.sql).toBe('SELECT value FROM observations');
    expect(result.table).toBe(runtime.resultArrowTable);
    expect(Object.isFrozen(result)).toBe(true);
    expect(runtime.currentResult).toBe(result);
    expect(runtime.isResultCurrent(result)).toBe(true);
    expect(createBuffer).not.toHaveBeenCalled();
    expect(runtime.statistics.uploads).toBe(0);
    const resident = runtime.importResult(result.generation);
    const allocations = createBuffer.mock.calls.length;
    expect(runtime.importResult(result.generation)).toBe(resident);
    expect(runtime.importedDataset).toBe(resident);
    expect(createBuffer).toHaveBeenCalledTimes(allocations);
    expect(runtime.statistics.uploads).toBe(1);
  } finally {
    createBuffer.mockRestore();
    await fixture.destroy();
  }
});

test('a newer query immediately invalidates prepared generations and failed queries do not revive old results', async () => {
  const fixture = await createFixture();
  const {runtime, connection} = fixture;
  try {
    await runtime.runSql('first');
    const first = runtime.currentResult!;
    const next = createDeferredTable();
    connection.query.mockReturnValueOnce(next.promise);
    const pending = runtime.runSql('second');
    expect(runtime.isResultCurrent(first)).toBe(false);
    expect(runtime.currentResult).toBeUndefined();
    expect(runtime.resultArrowTable).toBeUndefined();
    expect(runtime.resultGeneration).toBe(2);
    expect(runtime.statistics.retainedResultBytes).toBe(0);
    await expect(runtime.runSql('overlapping')).rejects.toThrow('already running');
    expect(runtime.resultGeneration).toBe(2);
    next.resolve(makeTable(3));
    await pending;
    expect(runtime.currentResult!.generation).toBe(2);
    expect(runtime.currentResult!.table.getChild('value')!.get(0)).toBe(3);
    expect(() => runtime.importResult(first.generation)).toThrow('generation is stale');
    connection.query.mockRejectedValueOnce(new Error('invalid SQL'));
    await expect(runtime.runSql('bad')).rejects.toThrow('invalid SQL');
    expect(runtime.resultArrowTable).toBeUndefined();
    expect(runtime.currentResult).toBeUndefined();
    expect(runtime.statistics.uploads).toBe(0);
  } finally {
    await fixture.destroy();
  }
});

test('source replacement and runtime destruction invalidate asynchronous publication identities', async () => {
  const fixture = await createFixture();
  const {runtime, session, connection} = fixture;
  try {
    await runtime.runSql('first');
    const result = runtime.currentResult!;
    session.importArrowDataset({id: 'source', table: makeTable(9)});
    expect(runtime.isResultCurrent(result)).toBe(false);
    expect(runtime.resultArrowTable).toBeUndefined();
    expect(() => runtime.importResult(result.generation)).toThrow('stale');
  } finally {
    await fixture.destroy();
  }
  expect(connection.destroy).toHaveBeenCalledOnce();

  const pendingFixture = await createFixture();
  try {
    const next = createDeferredTable();
    pendingFixture.connection.query.mockReturnValueOnce(next.promise);
    const query = pendingFixture.runtime.runSql('pending');
    await Promise.resolve();
    const destruction = pendingFixture.runtime.destroy();
    next.resolve(makeTable(10));
    await query;
    await destruction;
    expect(pendingFixture.runtime.currentResult).toBeUndefined();
    expect(pendingFixture.runtime.resultArrowTable).toBeUndefined();
    expect(pendingFixture.runtime.statistics.retainedResultBytes).toBe(0);
  } finally {
    await pendingFixture.destroy();
  }
});
