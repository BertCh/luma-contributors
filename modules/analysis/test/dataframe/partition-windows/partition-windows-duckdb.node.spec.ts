// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createRequire} from 'node:module';
import * as duckdb from '@duckdb/duckdb-wasm/blocking';
import {expect, it} from 'vitest';
import {
  evaluatePartitionWindows,
  FLOAT_RESULTS,
  FLOAT_ROWS,
  getOrderedTimestamp,
  getWindowObservation,
  MASKED_OBSERVATION_RESULTS,
  MASKED_OBSERVATION_ROWS,
  normalizePartitionId,
  NULL_PARTITION_RESULTS,
  NULL_PARTITION_ROWS,
  type PartitionWindowRow,
  WORD_RESULTS,
  WORD_ROWS
} from './partition-window-oracle';

function getWindowQuery(rows: readonly PartitionWindowRow[], lagOffset = 1, leadOffset = 1) {
  const timeType = rows.some(row => typeof row.timestamp === 'bigint') ? 'BIGINT' : 'REAL';
  const records = rows.map((row, sourceRow) => {
    const partitionId = normalizePartitionId(row.partitionId);
    const time = getOrderedTimestamp(row.timestamp);
    const observation = getWindowObservation(row);
    const timeLiteral = time === null ? 'NULL' : `'${Object.is(time, -0) ? '-0' : time}'`;
    return `(${sourceRow}, ${partitionId ?? 'NULL'}, CAST(${timeLiteral} AS ${timeType}),
      CAST(${observation ?? 'NULL'} AS REAL))`;
  });
  return /* sql */ `
    WITH observations(original_row, partition_id, time_key, observation) AS (
      VALUES ${records.join(',\n')}
    )
    SELECT original_row,
      CAST(rank() OVER (
        PARTITION BY partition_id ORDER BY time_key ASC NULLS LAST
      ) AS INTEGER) AS window_rank,
      lag(observation, ${lagOffset}) OVER by_row AS lag_value,
      lead(observation, ${leadOffset}) OVER by_row AS lead_value,
      CAST(sum(observation) OVER (
        PARTITION BY partition_id ORDER BY time_key ASC NULLS LAST, original_row
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
      ) AS REAL) AS running_total
    FROM observations
    WINDOW by_row AS (PARTITION BY partition_id ORDER BY time_key ASC NULLS LAST, original_row)
    ORDER BY original_row
  `;
}

it('matches DuckDB SQL windows over original scalar and exact signed-word tables', async () => {
  const require = createRequire(import.meta.url);
  const database = await duckdb.createDuckDB(
    {
      mvp: {
        mainModule: require.resolve('@duckdb/duckdb-wasm/dist/duckdb-mvp.wasm'),
        mainWorker: require.resolve('@duckdb/duckdb-wasm/dist/duckdb-node-mvp.worker.cjs')
      },
      eh: {
        mainModule: require.resolve('@duckdb/duckdb-wasm/dist/duckdb-eh.wasm'),
        mainWorker: require.resolve('@duckdb/duckdb-wasm/dist/duckdb-node-eh.worker.cjs')
      }
    },
    new duckdb.VoidLogger(),
    duckdb.NODE_RUNTIME
  );
  try {
    await database.instantiate();
    database.open({});
    const connection = database.connect();
    try {
      for (const [rows, expected, lagOffset, leadOffset] of [
        [FLOAT_ROWS, FLOAT_RESULTS, 1, 1],
        [WORD_ROWS, WORD_RESULTS, 1, 1],
        [MASKED_OBSERVATION_ROWS, MASKED_OBSERVATION_RESULTS, 1, 1],
        [NULL_PARTITION_ROWS, NULL_PARTITION_RESULTS, 1, 1],
        [FLOAT_ROWS, evaluatePartitionWindows(FLOAT_ROWS, 0, 2), 0, 2]
      ] as const) {
        const result = connection.query(getWindowQuery(rows, lagOffset, leadOffset));
        expect(result.numRows).toBe(rows.length);
        expect(Array.from(result.getChild('original_row')!)).toEqual(rows.map((_, index) => index));
        const columns = ['window_rank', 'lag_value', 'lead_value', 'running_total'].map(name =>
          Array.from(result.getChild(name)!)
        );
        expect(rows.map((_, index) => columns.map(column => column[index]))).toEqual(expected);
      }
    } finally {
      connection.close();
    }
  } finally {
    database.reset();
  }
});
