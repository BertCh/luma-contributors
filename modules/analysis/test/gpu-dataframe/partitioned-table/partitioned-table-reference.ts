// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  ParquetDatasetSource,
  ParquetWriter,
  type ParquetDatasetFile,
  type ParquetDatasetFileQuery
} from '@loaders.gl/tables/parquet/bundled';
import * as arrow from 'apache-arrow';
import {expect} from 'vitest';

type FixtureRow = {readonly measurement: number | null; readonly selected: number};
type FixtureFragment = Readonly<{
  id: string;
  bbox?: ParquetDatasetFile['bbox'];
  partition?: string | null;
  rows: readonly FixtureRow[];
}>;

// Order is deliberately different from lexical file ID order. The unknown descriptor has
// neither a bbox nor a partition. The last descriptor touches the query's eastern edge.
export const FIXTURE: readonly FixtureFragment[] = [
  {
    id: 'z-first',
    bbox: [0, 0, 4, 4],
    partition: 'keep',
    rows: [
      {measurement: 4, selected: 1},
      {measurement: 101, selected: 0},
      {measurement: null, selected: 1},
      {measurement: -2, selected: 1},
      {measurement: 8, selected: 1}
    ]
  },
  {
    id: 'bbox-pruned',
    bbox: [20, 0, 22, 4],
    partition: 'keep',
    rows: [
      {measurement: 900, selected: 1},
      {measurement: 600, selected: 1}
    ]
  },
  {
    id: 'partition-pruned',
    bbox: [0, 0, 4, 4],
    partition: null,
    rows: [{measurement: -400, selected: 1}]
  },
  {
    id: 'm-unknown',
    rows: [
      {measurement: 16, selected: 1},
      {measurement: -12, selected: 0},
      {measurement: 0, selected: 1}
    ]
  },
  {
    id: 'a-last',
    bbox: [10, 2, 20, 3],
    partition: 'keep',
    rows: [
      {measurement: 0.5, selected: 1},
      {measurement: 32, selected: 0}
    ]
  }
];

export const FIXTURE_QUERY = {
  bbox: [0, 0, 10, 10],
  partitions: {region: ['keep', 'also-kept']},
  predicate: {op: '=', args: [{property: 'selected'}, 1]},
  batchSize: 2,
  fileConcurrency: 3
} as const;

// Hand-derived from the rows above. The Node spec verifies the same constants with DuckDB SQL
// over the complete generated Parquet dataset. Both specs compare these binary values exactly.
export const EXPECTED_FILTERED_AGGREGATES = {
  rowCount: 7,
  validCount: 6,
  sum: 26.5,
  minimum: -2,
  maximum: 16
};
export const EXPECTED_FILTERED_ROWS = [
  ['z-first', 0, 4],
  ['z-first', 2, null],
  ['z-first', 3, -2],
  ['z-first', 4, 8],
  ['m-unknown', 0, 16],
  ['m-unknown', 2, 0],
  ['a-last', 0, 0.5]
];
export const EXPECTED_FULL_AGGREGATES = {
  rowCount: 13,
  validCount: 12,
  sum: 1247.5,
  minimum: -400,
  maximum: 900
};

const FILE_SCHEMA = new arrow.Schema([
  new arrow.Field('measurement', new arrow.Float32(), true),
  new arrow.Field('selected', new arrow.Int32(), false)
]);

function makeFileTable(rows: readonly FixtureRow[]) {
  return new arrow.Table(FILE_SCHEMA, {
    measurement: arrow.vectorFromArray(
      rows.map(row => row.measurement),
      new arrow.Float32()
    ),
    selected: arrow.makeVector(Int32Array.from(rows, row => row.selected))
  });
}

/** Original partitions as independently written Parquet files, in provider order. */
export async function makePartitionedFixtureFiles() {
  return await Promise.all(
    FIXTURE.map(async fragment => ({
      id: fragment.id,
      bbox: fragment.bbox,
      partitions: fragment.partition === undefined ? undefined : {region: fragment.partition},
      filename: `${fragment.id}.parquet`,
      data: new Blob([
        await ParquetWriter.encode(makeFileTable(fragment.rows), {
          parquet: {rowGroupSize: 3, useDataPageV2: true, dictionary: false}
        })
      ])
    }))
  );
}

export async function makePartitionedFixture() {
  const files = await makePartitionedFixtureFiles();
  const queries: ParquetDatasetFileQuery[] = [];
  const source = new ParquetDatasetSource(
    query => {
      queries.push(query);
      return files;
    },
    {core: {worker: false}}
  );
  return {source, queries, emptyBatch: makeEmptyScanBatch()};
}

/** Descriptor metadata for the DuckDB join. Observation values come from read_parquet. */
export function makeDuckDBDescriptorTable(
  files: Awaited<ReturnType<typeof makePartitionedFixtureFiles>>
) {
  return new arrow.Table({
    file_path: arrow.vectorFromArray(
      files.map(file => file.filename),
      new arrow.Utf8()
    ),
    file_id: arrow.vectorFromArray(
      files.map(file => file.id),
      new arrow.Utf8()
    ),
    file_order: arrow.makeVector(Int32Array.from(files, (_file, fileIndex) => fileIndex)),
    region_present: arrow.vectorFromArray(
      files.map(file => file.partitions !== undefined && Object.hasOwn(file.partitions, 'region')),
      new arrow.Bool()
    ),
    region: arrow.vectorFromArray(
      files.map(file => file.partitions?.region ?? null),
      new arrow.Utf8()
    ),
    west: arrow.vectorFromArray(
      files.map(file => file.bbox?.[0] ?? null),
      new arrow.Float64()
    ),
    east: arrow.vectorFromArray(
      files.map(file => file.bbox?.[2] ?? null),
      new arrow.Float64()
    ),
    south: arrow.vectorFromArray(
      files.map(file => file.bbox?.[1] ?? null),
      new arrow.Float64()
    ),
    north: arrow.vectorFromArray(
      files.map(file => file.bbox?.[3] ?? null),
      new arrow.Float64()
    )
  });
}

function makeEmptyScanBatch(): arrow.RecordBatch {
  const batch = new arrow.RecordBatch(FILE_SCHEMA, undefined);
  expect(batch.numRows).toBe(0);
  expect(batch.schema.fields.map(field => field.name)).toEqual(['measurement', 'selected']);
  return batch;
}

/** Synthetic schema provenance for testing empty batches and large source positions. */
export function makeScanBatch(
  values: readonly (number | null)[],
  metadata?: Record<string, unknown>
): arrow.RecordBatch {
  if (!values.length) return makeEmptyScanBatch();
  const batch = makeFileTable(values.map(measurement => ({measurement, selected: 1}))).batches[0];
  const schema = new arrow.Schema(
    batch.schema.fields,
    new Map(metadata ? [['loaders.gl.parquetProvenance', JSON.stringify(metadata)]] : [])
  );
  return new arrow.RecordBatch(schema, batch.data);
}
