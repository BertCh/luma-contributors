// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {NullDevice} from '@luma.gl/core/test-utils';
import * as arrow from 'apache-arrow';
import {expect, test, vi} from 'vitest';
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
