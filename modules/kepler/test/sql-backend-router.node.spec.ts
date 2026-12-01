// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {NullDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUData, GPUVector} from '@luma.gl/graph/gpu-data';
import * as arrow from 'apache-arrow';
import {expect, test, vi} from 'vitest';
import {estimateKeplerResidentRowCacheByteLength} from '../src/session/resident-dataset';
import {KeplerComputeSession} from '../src/session/compute-session';
import {
  ResidentSqlGpuRuntime,
  type ResidentSqlQuery
} from '../../../examples/deck/kepler-compute/src/resident-sql-gpu-runtime';
import * as distinct from '../../../examples/deck/kepler-compute/src/resident-sql-distinct';
import {
  planSqlRoute,
  runSqlWithFallback,
  SqlExecutionRefusal
} from '../../../examples/deck/kepler-compute/src/sql-backend-router';

test('SQL routing keeps supported statements on the GPU and explains fallbacks', () => {
  const planner = {
    query(sql: string) {
      if (sql.includes('WINDOW')) throw new Error('window functions are unsupported');
      return {sql};
    }
  };
  expect(planSqlRoute('SELECT 1', planner)).toEqual({backend: 'gpu', query: {sql: 'SELECT 1'}});
  const fallback = planSqlRoute('SELECT WINDOW', planner);
  expect(fallback).toMatchObject({backend: 'duckdb', requiresArrowTransfer: true});
  expect(planSqlRoute('SELECT 1', null).backend).toBe('duckdb');
});

test('an execution-time refusal retries the same statement on DuckDB with the reason', async () => {
  const planner = {query: (sql: string) => ({sql})};
  const routes: string[] = [];
  let duckDbRuns = 0;
  const outcome = await runSqlWithFallback({
    sql: 'SELECT CAST(x AS VARCHAR) FROM t',
    planner,
    executeGpu: async () => {
      throw new SqlExecutionRefusal(
        'CAST to VARCHAR needs 2000000 distinct values (GPU limit 1048576)'
      );
    },
    executeDuckDb: async () => {
      duckDbRuns++;
    },
    onRoute: route => routes.push(route.backend)
  });
  expect(outcome).toMatchObject({backend: 'duckdb', requiresArrowTransfer: true});
  expect(outcome.backend === 'duckdb' && outcome.reason).toMatch(/distinct values/);
  expect(duckDbRuns).toBe(1);
  expect(routes).toEqual(['gpu', 'duckdb']);
});

test('an aliased numeric GROUP BY that the resident planner declines runs on DuckDB', async () => {
  const device = new NullDevice({});
  Object.defineProperty(device, 'type', {value: 'webgpu'});
  const session = new KeplerComputeSession({
    device,
    memoryBudgetBytes: 16 * 1024 * 1024
  });
  const runtime = new ResidentSqlGpuRuntime(session);
  const readDistinct = vi.spyOn(distinct, 'findResidentSqlDistinctKeys').mockResolvedValue([0, 1]);
  const executeGpu = vi.fn(
    async (query: ResidentSqlQuery) => (await runtime.execute(query)).rowCount
  );
  const executeDuckDb = vi.fn(async () => {});
  try {
    session.importArrowDataset({
      id: 'observations',
      table: new arrow.Table({k: arrow.makeVector(new Uint32Array([0, 1]))})
    });
    await expect(
      runSqlWithFallback({
        sql: 'SELECT k AS group_key, COUNT(*) AS n FROM observations GROUP BY k',
        planner: runtime.planner,
        executeGpu,
        executeDuckDb
      })
    ).resolves.toMatchObject({
      backend: 'duckdb',
      reason: 'GPUSQL grouped queries must group by every non-aggregate SELECT expression',
      requiresArrowTransfer: true
    });
    expect(executeDuckDb).toHaveBeenCalledTimes(1);
    expect(executeGpu).not.toHaveBeenCalled();
    expect(readDistinct).not.toHaveBeenCalled();
  } finally {
    readDistinct.mockRestore();
    runtime.destroy();
    await session.destroy(Promise.resolve());
    device.destroy();
  }
});

test('only statements that use unaligned resident columns route to DuckDB', async () => {
  const device = new NullDevice({});
  Object.defineProperty(device, 'type', {value: 'webgpu'});
  const session = new KeplerComputeSession({device, memoryBudgetBytes: 16 * 1024 * 1024});
  const runtime = new ResidentSqlGpuRuntime(session);
  const schema = [
    {name: 'offset key', format: 'uint32'},
    {name: 'aligned', format: 'uint32'},
    {name: 'nullable', format: 'uint32'}
  ] as const;
  const buffers: Buffer[] = [];
  const makeVector = (name: string, byteOffset: number) => {
    const buffer = device.createBuffer({
      byteLength: 12,
      usage: Buffer.STORAGE | Buffer.COPY_SRC
    });
    buffers.push(buffer);
    return new GPUVector({
      name,
      type: 'data',
      format: 'uint32',
      data: [new GPUData({format: 'uint32', buffer, byteOffset, length: 2, ownsBuffer: false})]
    });
  };
  try {
    const columns = Object.fromEntries(
      schema.map(({name}) => [name, makeVector(name, name === 'offset key' ? 1 : 0)])
    );
    const validity = {nullable: makeVector('nullable-validity', 2)};
    const request = session.registry.beginRequest('unaligned-test', []);
    expect(
      session.adoptResidentDataset({
        id: 'observations',
        schema,
        columns,
        validity,
        request,
        cpuReservation: session.registry.reserveMemory(
          estimateKeplerResidentRowCacheByteLength(schema, [2]),
          'cpu',
          'scratch'
        ),
        gpuReservation: session.registry.reserveMemory(48, 'gpu', 'scratch'),
        destroy: () => buffers.forEach(buffer => buffer.destroy())
      })
    ).not.toBeNull();
    request.cancel();
    session.importArrowDataset({
      id: 'labels',
      table: new arrow.Table({key: arrow.makeVector(new Uint32Array([0, 1]))})
    });
    const executeGpu = vi.fn(async (_query: ResidentSqlQuery) => 2);
    const executeDuckDb = vi.fn(async () => {});
    const reserve = vi.spyOn(session.registry, 'reserveMemory');
    const allocate = vi.spyOn(device, 'createBuffer');
    const run = (sql: string) =>
      runSqlWithFallback({sql, planner: runtime.planner, executeGpu, executeDuckDb});
    const refusals = [
      ['SELECT "offset key" FROM observations', 'offset key'],
      ['SELECT CAST(aligned AS FLOAT) AS number FROM observations WHERE nullable > 0', 'nullable'],
      ['SELECT "offset key", COUNT(*) FROM observations GROUP BY "offset key"', 'offset key'],
      ['SELECT COUNT(nullable) FROM observations', 'nullable'],
      ['SELECT aligned FROM observations ORDER BY aligned, nullable', 'nullable'],
      ['SELECT COUNT(*) AS nullable FROM observations HAVING COUNT(nullable) > 0', 'nullable'],
      ['SELECT sample . nullable FROM observations AS sample', 'nullable'],
      ['SELECT * FROM observations', 'offset key'],
      [
        'SELECT aligned FROM labels JOIN observations ON labels.key = observations.nullable',
        'nullable'
      ],
      [
        'SELECT CAST(observations.aligned AS FLOAT) AS value FROM observations JOIN labels ON observations.aligned = labels.key WHERE observations."offset key" > 0',
        'offset key'
      ],
      [
        'SELECT observations.aligned FROM observations JOIN labels ON observations.aligned = labels.key AND observations.nullable = labels.key',
        'nullable'
      ],
      ['SELECT aligned FROM observations UNION ALL SELECT nullable FROM observations', 'nullable']
    ];
    try {
      for (const [sql, column] of refusals) {
        executeDuckDb.mockClear();
        await expect(run(sql), sql).resolves.toMatchObject({
          backend: 'duckdb',
          reason: expect.stringMatching(new RegExp(`Column "${column}".*uint32-aligned`)),
          requiresArrowTransfer: true
        });
        expect(executeDuckDb).toHaveBeenCalledTimes(1);
      }
      expect(executeGpu).not.toHaveBeenCalled();
      expect(reserve).not.toHaveBeenCalled();
      expect(allocate).not.toHaveBeenCalled();
      executeDuckDb.mockClear();
      await expect(run('SELECT aligned FROM observations')).resolves.toEqual({
        backend: 'gpu',
        rowCount: 2
      });
      await expect(
        run('SELECT SUM(aligned) AS nullable FROM observations ORDER BY nullable')
      ).resolves.toEqual({backend: 'gpu', rowCount: 2});
      await expect(run('SELECT COUNT(*) FROM observations')).resolves.toEqual({
        backend: 'gpu',
        rowCount: 2
      });
      await expect(
        run(
          'SELECT observations.aligned FROM observations JOIN labels ON observations.aligned = labels.key'
        )
      ).resolves.toEqual({backend: 'gpu', rowCount: 2});
      expect(executeDuckDb).not.toHaveBeenCalled();
    } finally {
      allocate.mockRestore();
      reserve.mockRestore();
    }
  } finally {
    runtime.destroy();
    await session.destroy(Promise.resolve());
    buffers.forEach(buffer => {
      if (!buffer.destroyed) buffer.destroy();
    });
    device.destroy();
  }
});

test.each([
  {sql: 'SELECT a FROM t AS left WHERE left.bad > 0', excluded: 'bad'},
  {sql: 'SELECT CAST(a AS FLOAT) AS value FROM t AS left WHERE left.bad > 0', excluded: 'bad'},
  {sql: 'SELECT CAST(a AS FLOAT) AS bad FROM t WHERE t.bad > 0', excluded: 'bad'},
  {sql: 'SELECT CAST(a AS FLOAT) AS bad FROM t WHERE bad > 0', excluded: 'bad'},
  {
    sql: 'SELECT a FROM t WHERE t.__luma_sql_expr_0 > CAST(a AS FLOAT)',
    excluded: '__luma_sql_expr_0'
  },
  {sql: 'WITH q AS (SELECT * FROM t) SELECT * FROM "Q"', excluded: 'bad'},
  {sql: 'SELECT CAST("É" AS FLOAT) AS f FROM t', excluded: 'É'},
  {sql: 'SELECT CAST("é" AS FLOAT) AS f FROM t'},
  {sql: 'SELECT COUNT(*) AS bad FROM t HAVING "COUNT"(bad) > 0', excluded: 'bad'},
  {sql: 'SELECT SUM(a) AS bad FROM t ORDER BY (bad)'},
  {sql: 'SELECT a FROM t WHERE CAST(a AS FLOAT) > 0'},
  {sql: 'SELECT * FROM t', excluded: 'bad'},
  {sql: 'SELECT left.* FROM t AS left', excluded: 'bad'},
  {sql: 'SELECT a FROM t UNION ALL SELECT * FROM other', excluded: 'bad'},
  {sql: 'SELECT bad FROM t WHERE bad > 0', excluded: 'bad', emptyChunk: true}
])('resident column admission follows the planner for $sql', async ({
  sql,
  excluded,
  emptyChunk
}) => {
  const device = new NullDevice({});
  Object.defineProperty(device, 'type', {value: 'webgpu'});
  const session = new KeplerComputeSession({device, memoryBudgetBytes: 16 * 1024 * 1024});
  const runtime = new ResidentSqlGpuRuntime(session);
  const buffer = device.createBuffer({
    data: new Uint32Array([1, 2, 3]),
    usage: Buffer.STORAGE | Buffer.COPY_SRC
  });
  const makeVector = (name: string, byteOffset: number) =>
    new GPUVector({
      name,
      type: 'data',
      format: 'uint32',
      data: [
        ...(emptyChunk ? [new GPUData({format: 'uint32', buffer, byteOffset, length: 0})] : []),
        new GPUData({
          format: 'uint32',
          buffer,
          byteOffset: emptyChunk ? 0 : byteOffset,
          length: 2
        })
      ]
    });
  try {
    const rows = arrow.makeVector(new Uint32Array([1, 2]));
    session.importArrowDataset({id: 'q', table: new arrow.Table({a: rows})});
    for (const id of ['t', 'other']) {
      const snapshot = session.importArrowDataset({
        id,
        table: new arrow.Table({a: rows, bad: rows, __luma_sql_expr_0: rows, É: rows, é: rows})
      });
      Object.assign(snapshot.value.columns, {
        a: makeVector('a', 0),
        bad: makeVector('bad', 1),
        __luma_sql_expr_0: makeVector('__luma_sql_expr_0', 1),
        É: makeVector('É', 1),
        é: makeVector('é', 0)
      });
      if (emptyChunk)
        Object.assign(snapshot.value.analytics.validity, {
          a: undefined,
          bad: undefined,
          __luma_sql_expr_0: undefined,
          É: undefined,
          é: undefined
        });
    }
    const reserve = vi.spyOn(session.registry, 'reserveMemory');
    const allocate = vi.spyOn(device, 'createBuffer');
    const executeGpu = vi.fn(async (_query: ResidentSqlQuery) => 1);
    const executeDuckDb = vi.fn(async () => {});
    // Let the real planner construct derived columns, while skipping their GPU dispatch.
    const compile = vi.spyOn(GPUCommandGraph.prototype, 'compile').mockReturnValue({
      encode() {},
      destroy() {}
    } as unknown as ReturnType<GPUCommandGraph['compile']>);
    try {
      const result = await runSqlWithFallback({
        sql,
        planner: runtime.planner,
        executeGpu,
        executeDuckDb
      });
      if (excluded) {
        expect(result).toMatchObject({
          backend: 'duckdb',
          reason: expect.stringMatching(new RegExp(`Column "${excluded}".*uint32-aligned`))
        });
        expect(executeDuckDb).toHaveBeenCalledTimes(1);
        expect(executeGpu).not.toHaveBeenCalled();
        expect(reserve).not.toHaveBeenCalled();
        expect(allocate).not.toHaveBeenCalled();
      } else {
        expect(result).toEqual({backend: 'gpu', rowCount: 1});
        expect(executeDuckDb).not.toHaveBeenCalled();
      }
    } finally {
      compile.mockRestore();
      allocate.mockRestore();
      reserve.mockRestore();
    }
  } finally {
    runtime.destroy();
    await session.destroy(Promise.resolve());
    buffer.destroy();
    device.destroy();
  }
});

test.each([
  'WITH q AS (SELECT a, a, a_1 FROM t) SELECT a_1 FROM "q"',
  'WITH q AS (SELECT a, "A", a_1 FROM t) SELECT a_1 FROM "q"',
  'WITH q AS (SELECT a, missing FROM t) SELECT a FROM "q"'
])('an uncertain CTE projection routes the original SQL to DuckDB: %s', async sql => {
  const device = new NullDevice({});
  const session = new KeplerComputeSession({device, memoryBudgetBytes: 1024 * 1024});
  const runtime = new ResidentSqlGpuRuntime(session);
  try {
    session.importArrowDataset({
      id: 't',
      table: arrow.tableFromArrays({a: new Int32Array([1]), a_1: new Int32Array([9])})
    });
    const executeGpu = vi.fn(async () => 1);
    const duckDb = vi.fn(async (_sql: string) => {});
    await expect(
      runSqlWithFallback({
        sql,
        planner: runtime.planner,
        executeGpu,
        executeDuckDb: () => duckDb(sql)
      })
    ).resolves.toMatchObject({backend: 'duckdb'});
    expect(executeGpu).not.toHaveBeenCalled();
    expect(duckDb).toHaveBeenCalledExactlyOnceWith(sql);
  } finally {
    runtime.destroy();
    await session.destroy(Promise.resolve());
    device.destroy();
  }
});

test('wide SQL declines a candidate that binds to a different physical column', async () => {
  const device = new NullDevice({});
  const session = new KeplerComputeSession({device, memoryBudgetBytes: 1024 * 1024});
  const runtime = new ResidentSqlGpuRuntime(session);
  try {
    session.importArrowDataset({
      id: 't',
      table: arrow.tableFromArrays({É: new Int32Array([1]), é: new BigInt64Array([9n])}),
      normalization: {float64: {mode: 'exact'}}
    });
    const executeGpu = vi.fn(async () => 1);
    const executeDuckDb = vi.fn(async () => {});
    await expect(
      runSqlWithFallback({
        sql: 'SELECT SUM("É") FROM t',
        planner: runtime.planner,
        executeGpu,
        executeDuckDb
      })
    ).resolves.toMatchObject({backend: 'duckdb'});
    expect(executeGpu).not.toHaveBeenCalled();
    expect(executeDuckDb).toHaveBeenCalledOnce();
    expect(runtime.planner.query('SELECT SUM("é") FROM t')).toMatchObject({
      kind: 'wide-aggregate',
      wide: {plan: {items: [{column: 'é'}]}}
    });
  } finally {
    runtime.destroy();
    await session.destroy(Promise.resolve());
    device.destroy();
  }
});

test('other GPU failures are errors, not fallbacks, and planning refusals skip the GPU', async () => {
  const planner = {query: (sql: string) => ({sql})};
  let duckDbRuns = 0;
  await expect(
    runSqlWithFallback({
      sql: 'SELECT 1',
      planner,
      executeGpu: async () => {
        throw new Error('SQL sources changed during execution');
      },
      executeDuckDb: async () => {
        duckDbRuns++;
      }
    })
  ).rejects.toThrow(/sources changed/);
  expect(duckDbRuns).toBe(0);
  const ran = await runSqlWithFallback({
    sql: 'SELECT 1',
    planner: {
      query: () => {
        throw new Error('window functions are unsupported');
      }
    },
    executeGpu: async () => 1,
    executeDuckDb: async () => {
      duckDbRuns++;
    }
  });
  expect(ran).toMatchObject({backend: 'duckdb', reason: 'window functions are unsupported'});
  expect(duckDbRuns).toBe(1);
  const gpu = await runSqlWithFallback({
    sql: 'SELECT 1',
    planner,
    executeGpu: async () => 7,
    executeDuckDb: async () => {
      duckDbRuns++;
    }
  });
  expect(gpu).toEqual({backend: 'gpu', rowCount: 7});
});
