// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createRequire} from 'node:module';
import {NullDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import * as arrow from 'apache-arrow';
import * as duckdb from '@duckdb/duckdb-wasm/blocking';
import {createKeplerDuckDBExecutor} from '../src/execution/duckdb-executor';
import {KeplerComputeSession} from '../src/session/compute-session';
import {DuckDBRuntime} from '../../../examples/deck/kepler-compute/src/duckdb-runtime';

async function createDuckDbConnection() {
  const require = createRequire(import.meta.url);
  const database = await duckdb.createDuckDB(
    {
      mvp: {
        mainModule: require.resolve('@duckdb/duckdb-wasm/dist/duckdb-mvp.wasm'),
        // The blocking Node bindings never start a worker; the bundle type still names one.
        mainWorker: require.resolve('@duckdb/duckdb-wasm/dist/duckdb-node-mvp.worker.cjs')
      },
      eh: {
        mainModule: require.resolve('@duckdb/duckdb-wasm/dist/duckdb-eh.wasm'),
        // The blocking Node bindings never start a worker; the bundle type still names one.
        mainWorker: require.resolve('@duckdb/duckdb-wasm/dist/duckdb-node-eh.worker.cjs')
      }
    },
    new duckdb.VoidLogger(),
    duckdb.NODE_RUNTIME
  );
  await database.instantiate();
  database.open({});
  const connection = database.connect();
  return {
    async query(sql: string) {
      return connection.query(sql);
    },
    async getTableNames(sql: string) {
      return connection.getTableNames(sql);
    },
    async insertArrowTable(table: arrow.Table, options: {name: string}) {
      connection.insertArrowFromIPCStream(arrow.tableToIPC(table, 'stream'), {
        ...options,
        create: true
      });
    },
    async destroy() {
      try {
        connection.close();
      } finally {
        database.reset();
      }
    }
  };
}

it('the optional real DuckDB-WASM complement registers Arrow and returns typed grouped Arrow', async () => {
  const connection = await createDuckDbConnection();
  try {
    const executor = createKeplerDuckDBExecutor(connection);
    await executor.registerArrowResult(
      'observations',
      arrow.tableFromArrays({
        category: new Uint32Array([0, 1, 0, 1]),
        value: new Float32Array([1, 10, 3, 20])
      }),
      {datasetId: 'observations', revision: 1}
    );
    const result = await executor.execute({
      kind: 'sql',
      sql: `SELECT category,
      CAST(AVG(value) AS FLOAT) AS value, CAST(COUNT(*) AS INTEGER) AS count
      FROM observations GROUP BY category ORDER BY category`
    });
    expect(result.residency).toBe('cpu-arrow');
    expect(result.rowCount).toBe(2);
    expect(result.columns).toEqual(['category', 'value', 'count']);
    expect(Array.from(result.table.getChild('value')!.toArray())).toEqual([2, 15]);
    expect(Array.from(result.table.getChild('count')!.toArray())).toEqual([2, 2]);
    expect(result.table.getChild('value')!.type.toString()).toBe('Float32');
    expect(executor.statistics).toEqual({
      queries: 1,
      importedTables: 1,
      importedRows: 4,
      resultRows: 2
    });
    expect(executor.getRelationSource('observations')).toEqual({
      datasetId: 'observations',
      revision: 1
    });
  } finally {
    await connection.destroy();
  }
}, 30000);

async function withDuckDbRuntime(
  check: (fixture: {
    runtime: DuckDBRuntime;
    importValue: (id: string, value: number) => void;
  }) => Promise<void>
) {
  const device = new NullDevice({});
  const session = new KeplerComputeSession({device, memoryBudgetBytes: 1024 * 1024});
  const importValue = (id: string, value: number) => {
    session.importArrowDataset({
      id,
      table: arrow.tableFromArrays({value: new Int32Array([value])})
    });
  };
  importValue('main', 42);
  const runtime = new DuckDBRuntime({
    session,
    datasetId: 'main',
    createConnection: createDuckDbConnection
  });
  try {
    await runtime.initialize();
    await runtime.registerSource();
    await check({runtime, importValue});
  } finally {
    await runtime.destroy();
    await session.destroy(Promise.resolve());
    device.destroy();
  }
}

it('DuckDB parses unquoted Unicode dependencies and refuses installed stale revisions', async () => {
  await withDuckDbRuntime(async ({runtime, importValue}) => {
    importValue('É', 42);
    importValue('é', 10);
    await runtime.runSql('SELECT * FROM "é"');
    await runtime.runSql('SELECT * FROM "É"');
    expect(runtime.previewRows()).toEqual([{value: 42}]);
    importValue('É', 77);
    await runtime.runSql('SELECT * FROM é');
    expect(runtime.previewRows()).toEqual([{value: 10}]);
    await expect(runtime.runSql('SELECT * FROM É')).rejects.toThrow(/table É changed/i);
  });
});

it('DuckDB refuses an unresolved dynamic reference when an installed alias changes owner', async () => {
  await withDuckDbRuntime(async ({runtime, importValue}) => {
    const sql = "SELECT * FROM query_table('obser' || 'vations')";
    await runtime.runSql(sql);
    expect(runtime.previewRows()).toEqual([{value: 42}]);
    importValue('observations', 7);
    await expect(runtime.runSql(sql)).rejects.toThrow(/table observations changed/i);
  });
});

it.each([
  ["SELECT 'observations' AS label", {label: 'observations'}],
  ['WITH observations AS (SELECT 8 AS v) SELECT * FROM observations', {v: 8}]
])('DuckDB ignores a stale relation name outside the dependency set: %s', async (sql, row) => {
  await withDuckDbRuntime(async ({runtime, importValue}) => {
    importValue('observations', 7);
    await runtime.runSql(sql);
    expect(runtime.previewRows()).toEqual([row]);
  });
});

it.each([
  'revision',
  'owner'
])('a completed DuckDB result tracks a relation %s change', async change => {
  await withDuckDbRuntime(async ({runtime, importValue}) => {
    if (change === 'revision') importValue('lookup', 7);
    await runtime.runSql(`SELECT * FROM ${change === 'revision' ? 'lookup' : 'observations'}`);
    const result = runtime.currentResult!;
    expect(runtime.previewRows()).toEqual([{value: change === 'revision' ? 7 : 42}]);
    expect(runtime.isResultCurrent(result)).toBe(true);
    importValue('unrelated', 99);
    expect(runtime.isResultCurrent(result)).toBe(true);
    if (change === 'revision') importValue('lookup', 8);
    else importValue('observations', 8);
    expect(runtime.isResultCurrent(result)).toBe(false);
    expect(runtime.currentResult).toBeUndefined();
    expect(() => runtime.importResult(result.generation)).toThrow(/stale/i);
    expect(runtime.statistics.uploads).toBe(0);
  });
});
