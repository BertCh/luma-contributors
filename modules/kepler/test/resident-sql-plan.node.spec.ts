// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {
  CompiledGPUDataFrameAggregation,
  CompiledGPUDataFrameGlobalSort,
  CompiledGPUDataFrameGroupedAggregation,
  CompiledGPUDataFrameJoin,
  CompiledGPUDataFrameQuery,
  CompiledGPUDataFrameUnionAll,
  GPUDataFrame
} from '@luma.gl/graph/gpu-dataframe';
import {GPUTable} from '@luma.gl/graph/gpu-tables';
import {createResidentSqlContext} from '../../../examples/deck/kepler-compute/src/resident-sql-gpu-runtime';
import {
  planResidentSqlBatchGathers,
  planResidentSqlMaterialization
} from '../../../examples/deck/kepler-compute/src/resident-sql-plan';

function makeFake(prototype: object, format = 'float32', rowCount = 3) {
  const vector = {format, data: [{}]};
  return Object.assign(Object.create(prototype), {
    table: {numRows: rowCount, schema: {fields: [{name: 'a'}]}, gpuVectors: {a: vector}},
    validity: {},
    rowIndices: {data: [{length: rowCount}]},
    selectedCounts: {data: [{length: 1}]}
  });
}

test('batch gather planning preserves chunk boundaries and drops empty batches', () => {
  expect(planResidentSqlBatchGathers([2, 0, 5])).toEqual({
    gathers: [
      {sourceChunkIndex: 0, rowCount: 2},
      {sourceChunkIndex: 2, rowCount: 5}
    ],
    rowCount: 7
  });
  expect(planResidentSqlBatchGathers([0, 0]).rowCount).toBe(0);
});

test('materialization keeps source batch selections for row-returning plans', () => {
  for (const [prototype, execution] of [
    [CompiledGPUDataFrameQuery.prototype, 'projection'],
    [CompiledGPUDataFrameJoin.prototype, 'unique-right-join'],
    [CompiledGPUDataFrameUnionAll.prototype, 'union-all']
  ] as const) {
    const compiled = makeFake(prototype);
    expect(planResidentSqlMaterialization(compiled, {execution})).toEqual({
      kind: 'batches',
      rowIndices: compiled.rowIndices,
      selectedCounts: compiled.selectedCounts
    });
  }
});

test('materialization uses the global result vectors even when there is a batch selection', () => {
  for (const [prototype, execution] of [
    [CompiledGPUDataFrameGlobalSort.prototype, 'global-sort'],
    [CompiledGPUDataFrameGroupedAggregation.prototype, 'observed-grouping'],
    [CompiledGPUDataFrameGroupedAggregation.prototype, 'dense-grouping'],
    [CompiledGPUDataFrameJoin.prototype, 'unique-right-join'],
    [CompiledGPUDataFrameUnionAll.prototype, 'union-all']
  ] as const) {
    const globalRowIndices = {data: [{length: 3}]};
    const globalSelectedCount = {data: [{length: 1}]};
    const compiled = Object.assign(makeFake(prototype), {globalRowIndices, globalSelectedCount});
    const plan = planResidentSqlMaterialization(compiled, {execution});
    expect(plan).toEqual({kind: 'global-sort', globalRowIndices, globalSelectedCount});
  }
});

test('aggregate result selections are independent of source row selection', () => {
  const singleton = makeFake(CompiledGPUDataFrameAggregation.prototype, 'uint32', 1);
  const groups = makeFake(CompiledGPUDataFrameGroupedAggregation.prototype, 'float32', 12);
  expect(planResidentSqlMaterialization(singleton, {execution: 'global-aggregation'})).toEqual({
    kind: 'dense',
    rowCount: 1
  });
  expect(planResidentSqlMaterialization(groups, {execution: 'dense-grouping'})).toEqual({
    kind: 'dense',
    rowCount: 12
  });
  for (const [compiled, explanation] of [
    [groups, {execution: 'observed-grouping'}],
    [groups, {execution: 'dense-grouping', having: true}],
    [groups, {execution: 'dense-grouping', page: {offset: 1, limit: 3}}],
    [singleton, {execution: 'global-aggregation', having: true}],
    [singleton, {execution: 'global-aggregation', page: {offset: 1}}]
  ] as const) {
    expect(planResidentSqlMaterialization(compiled, explanation)).toEqual({
      kind: 'batches',
      rowIndices: compiled.rowIndices,
      selectedCounts: compiled.selectedCounts
    });
  }
});

test('materialization planning states the readback reason for unsupported columns', () => {
  const plan = planResidentSqlMaterialization(
    makeFake(CompiledGPUDataFrameQuery.prototype, 'float16'),
    {execution: 'projection'}
  );
  expect(plan).toMatchObject({
    kind: 'batches',
    readbackReason: 'column "a" has no resident storage format'
  });
});

test('dense SQL guards dictionary occupancy before HAVING and paging without changing outputs', () => {
  const table = new GPUTable({
    schema: {
      fields: [
        {name: 'city', format: 'uint32', nullable: false, metadata: new Map()},
        {name: 'amount', format: 'float32', nullable: false, metadata: new Map()}
      ],
      metadata: new Map()
    }
  });
  const frame = new GPUDataFrame({table, dictionaries: {city: ['Alpha', 'Beta']}});
  const context = createResidentSqlContext({places: frame});
  for (const [projection, names] of [
    ['SUM(amount) AS total', ['city', 'total']],
    ['COUNT(*) AS n', ['city', 'n']],
    ['COUNT(*)', ['city', 'count_all']]
  ] as const) {
    const grouped = context.query(`SELECT city, ${projection} FROM places GROUP BY city`);
    expect(grouped.sql).toBe(
      `SELECT city, ${projection} FROM places GROUP BY city HAVING COUNT(*) > 0`
    );
    expect(grouped.explain()).toMatchObject({
      execution: 'dense-grouping',
      having: true,
      columns: names
    });
  }
  const paged = context.query(
    'SELECT city, COUNT(*) AS "order" FROM places GROUP BY city HAVING "order" = 0 OR "order" > 1 ORDER BY "order" LIMIT 3 OFFSET 1;'
  );
  expect(paged.sql).toBe(
    'SELECT city, COUNT(*) AS "order" FROM places GROUP BY city HAVING COUNT(*) > 0 AND ("order" = 0 OR "order" > 1) ORDER BY "order" LIMIT 3 OFFSET 1;'
  );
  expect(paged.explain()).toMatchObject({
    execution: 'dense-grouping',
    having: true,
    columns: ['city', 'order'],
    page: {offset: 1, limit: 3}
  });
  const observedSql = 'SELECT city FROM places GROUP BY city';
  const observed = context.query(observedSql);
  expect(observed.sql).toBe(observedSql);
  expect(observed.explain()).toMatchObject({execution: 'observed-grouping', columns: ['city']});
});
