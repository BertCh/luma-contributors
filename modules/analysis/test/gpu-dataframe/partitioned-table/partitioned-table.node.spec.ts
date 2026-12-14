// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createRequire} from 'node:module';
import * as duckdb from '@duckdb/duckdb-wasm/blocking';
import {ParquetDatasetSource} from '@loaders.gl/tables/parquet/bundled';
import {GPUSQLContext} from '@luma.gl/graph/gpu-sql';
import {NullDevice} from '@luma.gl/core/test-utils';
import * as arrow from 'apache-arrow';
import {expect, it, vi} from 'vitest';
import {
  PartitionedTableScan,
  type PartitionedTableScanProps
} from '../../../src/geospatial-analysis/partitioned-table/index';
import {readPartitionedTableChunk} from '../../../src/geospatial-analysis/partitioned-table/partitioned-table-provenance';
import {
  EXPECTED_FILTERED_AGGREGATES,
  EXPECTED_FILTERED_ROWS,
  EXPECTED_FULL_AGGREGATES,
  FIXTURE_QUERY,
  makeDuckDBDescriptorTable,
  makePartitionedFixtureFiles,
  makeScanBatch
} from './partitioned-table-reference';

const SOURCE = {
  async *scan() {
    yield makeScanBatch([]);
  }
};
const PROPS = {source: SOURCE, columns: {measurement: 'float32'}} as const;
const PROVENANCE = {
  datasetFileId: 'west/part-1',
  datasetFileIndex: 4,
  datasetPartitions: {zone: null, integer: 9, enabled: false},
  rowGroupIndex: 2,
  rowOffset: 0x100000003,
  rowCount: 2,
  rowIndices: [0x100000003, 0x200000001]
};

it('validates all construction limits before calling the provider', () => {
  const cases: [Partial<PartitionedTableScanProps>, RegExp][] = [
    [
      {source: {} as typeof SOURCE},
      /^partitioned-table source.scan must be a Parquet dataset scan/
    ],
    [{columns: {}}, /^partitioned-table columns count must be an integer in \[1, 64\]/],
    [
      {
        columns: Object.fromEntries(
          Array.from({length: 65}, (_, index) => [`field${index}`, 'float32'])
        )
      },
      /^partitioned-table columns count must be an integer in \[1, 64\]/
    ],
    [
      {columns: {indices: 'uint32'}},
      /^partitioned-table columns names must be nonempty and available/
    ],
    [
      {columns: {measurement: 'float64'} as unknown as PartitionedTableScanProps['columns']},
      /^partitioned-table columns.measurement must be float32, sint32 or uint32/
    ],
    [
      {query: {batchSize: 0}},
      /^partitioned-table query.batchSize must be an integer in \[1, 4294967294\]/
    ],
    [
      {query: {fileConcurrency: 1.5}},
      /^partitioned-table query.fileConcurrency must be an integer/
    ],
    [
      {query: {bbox: [0, 3, 1, 2]}},
      /^partitioned-table query.bbox must contain 4, 6 or 8 finite coordinates/
    ],
    [{maximumResidentBytes: 0}, /^partitioned-table maximumResidentBytes must be an integer in/],
    [{maximumChunks: 32769}, /^partitioned-table maximumChunks must be an integer in \[1, 32768\]/]
  ];
  for (const [overrides, message] of cases) {
    expect(() => new PartitionedTableScan({...PROPS, ...overrides})).toThrow(message);
  }
});

it('snapshots the scan query and preserves empty graph vector formats', async () => {
  const device = new NullDevice({});
  const scan = vi.fn(SOURCE.scan);
  const bbox: [number, number, number, number] = [170, -15, -175, 15];
  const regions = ['west', 'east'];
  const columns = {measurement: 'float32'} as const;
  const table = new PartitionedTableScan({
    source: {scan},
    columns,
    query: {bbox, partitions: {region: regions}}
  });
  bbox[0] = 0;
  regions.reverse();
  try {
    const result = await table.upload(device);
    expect(scan).toHaveBeenCalledOnce();
    expect(scan).toHaveBeenCalledWith(
      expect.objectContaining({
        columns: ['measurement'],
        bbox: [170, -15, -175, 15],
        partitions: {region: ['west', 'east']}
      })
    );
    expect(result).toMatchObject({chunks: [], rowCount: 0});
    expect(result.dataFrame.numRows).toBe(0);
    expect(result.dataFrame.columnNames).toEqual(['measurement']);
    expect(result.columns.measurement).toMatchObject({format: 'float32', data: []});
    expect(result.validity.measurement).toMatchObject({format: 'uint32', data: []});
    expect(result.sourceRows).toMatchObject({format: 'uint32x2', data: []});
    result.destroy();
  } finally {
    device.destroy();
  }
});

it('keeps file identity and exact file row words across a filtered gap', () => {
  const result = readPartitionedTableChunk(
    'partitioned-table',
    makeScanBatch([3, null], PROVENANCE),
    7
  );
  expect(Array.from(result.sourceRows)).toEqual([3, 1, 1, 2]);
  expect(result.chunk).toEqual({
    datasetFileId: 'west/part-1',
    datasetFileIndex: 4,
    rowGroupIndex: 2,
    partitions: {zone: null, integer: 9, enabled: false},
    rowOffset: 7,
    rowCount: 2
  });
  const contiguous = readPartitionedTableChunk(
    'partitioned-table',
    makeScanBatch([0, -2], {...PROVENANCE, rowOffset: 0xffffffff, rowIndices: undefined}),
    0
  );
  expect(Array.from(contiguous.sourceRows)).toEqual([0xffffffff, 0, 0, 1]);
});

it('refuses missing, malformed, and non-increasing source identity', () => {
  const cases: [Record<string, unknown> | undefined, RegExp][] = [
    [undefined, /^partitioned-table source.scan must supply loaders.gl dataset provenance/],
    [
      {...PROVENANCE, rowCount: 1},
      /^partitioned-table source.scan must supply loaders.gl dataset provenance/
    ],
    [
      {...PROVENANCE, datasetFileIndex: -1},
      /^partitioned-table source.scan datasetFileIndex must be an integer/
    ],
    [
      {...PROVENANCE, rowGroupIndex: -1},
      /^partitioned-table source.scan rowGroupIndex must be an integer/
    ],
    [{...PROVENANCE, rowOffset: -1}, /^partitioned-table source.scan rowOffset must be an integer/],
    [
      {...PROVENANCE, rowIndices: [1]},
      /^partitioned-table source.scan rowIndices must have one absolute row/
    ],
    [
      {...PROVENANCE, rowIndices: [PROVENANCE.rowOffset, PROVENANCE.rowOffset]},
      /^partitioned-table source.scan sparse source row must be an integer in/
    ],
    [
      {...PROVENANCE, rowOffset: Number.MAX_SAFE_INTEGER, rowIndices: undefined},
      /^partitioned-table source.scan last source row must be an integer in/
    ]
  ];
  for (const [metadata, message] of cases) {
    expect(() =>
      readPartitionedTableChunk('partitioned-table', makeScanBatch([3, null], metadata), 0)
    ).toThrow(message);
  }
});

function makeTrackedDevice() {
  const device = new NullDevice({});
  device.limits.maxStorageBufferBindingSize = 128;
  const readDestroyCalls: (() => number)[] = [];
  const createBuffer = device.createBuffer.bind(device);
  vi.spyOn(device, 'createBuffer').mockImplementation(props => {
    const buffer = createBuffer(props);
    const destroy = vi.spyOn(buffer, 'destroy');
    readDestroyCalls.push(() => destroy.mock.calls.length);
    return buffer;
  });
  return {device, destroyCounts: () => readDestroyCalls.map(read => read())};
}

it('checks resident bytes and actual Arrow formats before allocating', async () => {
  const {device, destroyCounts} = makeTrackedDevice();
  const source = {
    async *scan() {
      yield makeScanBatch([3, null], PROVENANCE);
    }
  };
  try {
    await expect(
      new PartitionedTableScan({
        ...PROPS,
        source,
        maximumResidentBytes: 31
      }).upload(device)
    ).rejects.toThrow(/^partitioned-table maximumResidentBytes must be at most 31$/);
    await expect(
      new PartitionedTableScan({
        source,
        columns: {measurement: 'uint32'}
      }).upload(device)
    ).rejects.toThrow(/^partitioned-table source.scan column "measurement" must.*uint32$/);
    expect(destroyCounts()).toEqual([]);
  } finally {
    device.destroy();
  }
});

it('destroys buffers of a successful nonempty upload exactly once', async () => {
  const {device, destroyCounts} = makeTrackedDevice();
  const source = {
    async *scan() {
      yield makeScanBatch([3, null], PROVENANCE);
    }
  };
  try {
    const result = await new PartitionedTableScan({...PROPS, source}).upload(device);
    try {
      expect(result.rowCount).toBe(2);
      const {dataFrame} = result;
      expect(dataFrame.table.gpuVectors['measurement'].data[0]).toBe(
        result.columns.measurement.data[0]
      );
      expect(dataFrame.schema.fields[0].nullable).toBe(true);
      expect(dataFrame.validity.measurement).toBe(result.validity.measurement);
      const query = new GPUSQLContext({active: dataFrame}).query(
        'SELECT measurement FROM active WHERE measurement > :minimum',
        {parameters: {minimum: 2}}
      );
      expect(query.supportsGraphContribution).toBe(true);
      expect(query.explain().execution).toBe('projection');
      expect(destroyCounts()).toEqual([0, 0, 0]);
    } finally {
      result.destroy();
      result.destroy();
    }
    expect(destroyCounts()).toEqual([1, 1, 1]);
  } finally {
    device.destroy();
  }
});

it('releases a successful batch when the next batch exceeds the budget', async () => {
  const {device, destroyCounts} = makeTrackedDevice();
  const source = {
    async *scan() {
      yield makeScanBatch([3, null], PROVENANCE);
      expect(destroyCounts()).toEqual([0, 0, 0]);
      yield makeScanBatch([7], {
        ...PROVENANCE,
        rowOffset: 0x200000002,
        rowCount: 1,
        rowIndices: undefined
      });
    }
  };
  try {
    await expect(
      new PartitionedTableScan({
        ...PROPS,
        source,
        maximumResidentBytes: 32
      }).upload(device)
    ).rejects.toThrow(/^partitioned-table maximumResidentBytes must be at most 32$/);
    expect(destroyCounts()).toEqual([1, 1, 1]);
  } finally {
    device.destroy();
  }
});

it('rejects overlapping batches of one file before allocating a second chunk', async () => {
  const {device, destroyCounts} = makeTrackedDevice();
  const source = {
    async *scan() {
      yield makeScanBatch([3, null], PROVENANCE);
      yield makeScanBatch([7], {
        ...PROVENANCE,
        rowOffset: 0x200000001,
        rowCount: 1,
        rowIndices: undefined
      });
    }
  };
  try {
    await expect(new PartitionedTableScan({...PROPS, source}).upload(device)).rejects.toThrow(
      /^partitioned-table source.scan source rows must increase across successive batches/
    );
    expect(destroyCounts()).toEqual([1, 1, 1]);
  } finally {
    device.destroy();
  }
});

it.each([
  false,
  true
])('identifies rows after provider-side pruning (explicit IDs: %s)', async explicitIds => {
  const files = await makePartitionedFixtureFiles();
  const first = {
    id: explicitIds ? files[0].id : undefined,
    data: files[0].data,
    partitions: {region: 'drop'}
  };
  const survivor = {
    id: explicitIds ? files[4].id : undefined,
    data: files[4].data,
    partitions: {region: 'keep'}
  };
  const source = new ParquetDatasetSource(
    query => (query.partitions ? [survivor] : [first, survivor]),
    {core: {worker: false}}
  );
  const provider: PartitionedTableScanProps['source'] = {
    async *scan(options) {
      for await (const batch of source.scan(options)) {
        expect(batch).toBeInstanceOf(arrow.RecordBatch);
        expect(batch.schema).toBeInstanceOf(arrow.Schema);
        expect(batch.data).toBeInstanceOf(arrow.Data);
        expect(batch.metadata.has('loaders.gl.parquetProvenance')).toBe(true);
        yield batch;
      }
    }
  };
  const {device} = makeTrackedDevice();
  const readSurvivor = async (filtered: boolean) => {
    const result = await new PartitionedTableScan({
      columns: {measurement: 'float32'},
      source: provider,
      query: filtered ? {partitions: {region: 'keep'}} : undefined
    }).upload(device);
    try {
      const chunkIndex = result.chunks.findIndex(chunk => chunk.partitions?.['region'] === 'keep');
      expect(chunkIndex).toBeGreaterThanOrEqual(0);
      const rowData = result.sourceRows.data[chunkIndex];
      const valueData = result.columns.measurement.data[chunkIndex];
      const rowBytes = await rowData.buffer.readAsync(rowData.byteOffset, 8);
      const valueBytes = await valueData.buffer.readAsync(valueData.byteOffset, 4);
      const rowView = new DataView(rowBytes.buffer, rowBytes.byteOffset, rowBytes.byteLength);
      const valueView = new DataView(
        valueBytes.buffer,
        valueBytes.byteOffset,
        valueBytes.byteLength
      );
      return {
        scope: result.sourceIdentityScope,
        fileId: result.chunks[chunkIndex].datasetFileId,
        sourceRow: [rowView.getUint32(0, true), rowView.getUint32(4, true)],
        value: valueView.getFloat32(0, true)
      };
    } finally {
      result.destroy();
    }
  };
  try {
    const full = await readSurvivor(false);
    const filtered = await readSurvivor(true);
    expect(full).toEqual({
      scope: 'scan-local',
      fileId: explicitIds ? 'a-last' : 'blob-1',
      sourceRow: [0, 0],
      value: 0.5
    });
    expect(filtered).toEqual({...full, fileId: explicitIds ? 'a-last' : 'blob-0'});
  } finally {
    await source.close();
    device.destroy();
  }
}, 30000);

it('checks the full fixture and filtered row identities independently with DuckDB SQL', async () => {
  const files = await makePartitionedFixtureFiles();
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
  await database.instantiate();
  try {
    database.open({});
    for (const file of files) {
      database.registerFileBuffer(file.filename, new Uint8Array(await file.data.arrayBuffer()));
    }
    const connection = database.connect();
    try {
      connection.insertArrowFromIPCStream(
        arrow.tableToIPC(makeDuckDBDescriptorTable(files), 'stream'),
        {name: 'descriptors', create: true}
      );
      const filenames = files.map(file => `'${file.filename}'`).join(', ');
      connection.query(`CREATE VIEW observations AS
        SELECT descriptor.*, observation.file_row_number::INTEGER AS file_row,
          observation.measurement, observation.selected
        FROM read_parquet([${filenames}], filename = true, file_row_number = true) AS observation
        JOIN descriptors AS descriptor ON descriptor.file_path = observation.filename`);
      const where = `WHERE (west IS NULL OR (west <= 10 AND east >= 0 AND south <= 10 AND north >= 0))
        AND (NOT region_present OR region IN ('keep', 'also-kept')) AND selected = 1`;
      const aggregate = (clause: string) => {
        const result =
          connection.query(`SELECT COUNT(*) AS row_count, COUNT(measurement) AS valid_count,
          SUM(measurement) AS total, MIN(measurement) AS smallest, MAX(measurement) AS largest
          FROM observations ${clause}`);
        return {
          rowCount: Number(result.getChild('row_count')?.get(0)),
          validCount: Number(result.getChild('valid_count')?.get(0)),
          sum: Number(result.getChild('total')?.get(0)),
          minimum: Number(result.getChild('smallest')?.get(0)),
          maximum: Number(result.getChild('largest')?.get(0))
        };
      };
      expect(aggregate('')).toEqual(EXPECTED_FULL_AGGREGATES);
      expect(aggregate(where)).toEqual(EXPECTED_FILTERED_AGGREGATES);
      const ordered = connection.query<{
        file_id: arrow.Utf8;
        file_row: arrow.Int32;
        measurement: arrow.Float32;
      }>(
        `SELECT file_id, file_row, measurement FROM observations
        ${where} ORDER BY file_order, file_row`
      );
      const orderedRows = ordered
        .toArray()
        .map(row => [row.file_id, row.file_row, row.measurement]);
      expect(orderedRows).toEqual(EXPECTED_FILTERED_ROWS);

      const source = new ParquetDatasetSource(files, {core: {worker: false}});
      try {
        const scannedRows: [string, number, number | null][] = [];
        for await (const batch of source.scan({...FIXTURE_QUERY, columns: ['measurement']})) {
          if (batch.numRows === 0) continue;
          const {chunk, sourceRows} = readPartitionedTableChunk(
            'partitioned-table',
            batch,
            scannedRows.length
          );
          const measurements = batch.getChild('measurement');
          if (!measurements) throw new Error('Parquet scan did not project measurement');
          for (let rowIndex = 0; rowIndex < batch.numRows; rowIndex++) {
            expect(sourceRows[2 * rowIndex + 1]).toBe(0);
            scannedRows.push([
              chunk.datasetFileId,
              sourceRows[2 * rowIndex],
              measurements.get(rowIndex)
            ]);
          }
        }
        expect(scannedRows).toEqual(orderedRows);
      } finally {
        await source.close();
      }
    } finally {
      connection.close();
    }
  } finally {
    database.reset();
  }
}, 30000);

it('limits the filtered scan before uploading and retains the final partial batch', async () => {
  const files = await makePartitionedFixtureFiles();
  const source = new ParquetDatasetSource(() => files, {core: {worker: false}});
  const {device} = makeTrackedDevice();
  try {
    const result = await new PartitionedTableScan({
      ...PROPS,
      source,
      query: {...FIXTURE_QUERY, limit: 3},
      maximumResidentBytes: 48
    }).upload(device);
    try {
      expect(result.rowCount).toBe(3);
      expect(result.dataFrame.numRows).toBe(3);
      expect(result.dataFrame.table.batches.map(batch => batch.numRows)).toEqual(
        result.chunks.map(chunk => chunk.rowCount)
      );
      expect(result.chunks.at(-1)?.rowCount).toBe(1);
    } finally {
      result.destroy();
    }
  } finally {
    await source.close();
    device.destroy();
  }
});
