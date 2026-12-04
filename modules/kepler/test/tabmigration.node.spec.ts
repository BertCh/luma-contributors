// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {ParquetWriter} from '@loaders.gl/tables/parquet/bundled';
import * as arrow from 'apache-arrow';
import {expect, it, vi} from 'vitest';
import {parseCsvRows} from '../../../examples/deck/kepler-compute/src/csv-rows.mjs';
import {prepareNativeGeoArrowSource} from '../../../examples/deck/kepler-compute/src/geometry-preparation/geometry-native-geoarrow';
import {loadResumableRemoteSource} from '../../../examples/deck/kepler-compute/src/remote-resumable-source';
import {
  decodeCsvToArrowTable,
  decodeParquetToArrowTable,
  makeSourceCandidateFromBytes
} from '../../../examples/deck/kepler-compute/src/remote-source-loader';
import {
  getByteHex,
  getColumnValidityBits,
  getColumnValueBytes,
  getLegacyCommaColumnParquetBytes,
  getLegacyDurationParquetBytes,
  getLegacyGeoParquetBytes,
  getLegacyInterleavedPointParquetBytes,
  getLegacyPathCollisionParquetBytes,
  LEGACY_GEO,
  LEGACY_LABELS,
  LEGACY_MEASUREMENTS,
  LEGACY_NUMERIC_BUFFERS,
  LEGACY_POINTS,
  LEGACY_POPULATIONS,
  LEGACY_TRACK_IDS,
  LEGACY_UNSIGNED_IDS,
  LEGACY_WKB_HEX
} from './tabmigration-legacy-fixture';

it.each([',', ';', '\t', '|'])('keeps raw headerless cells for delimiter %j', delimiter => {
  const text = `0007${delimiter}"line one\r\nline two${delimiter}""quoted"""\r-2${delimiter}\n\n`;
  expect(parseCsvRows(text)).toEqual([
    ['0007', `line one\r\nline two${delimiter}"quoted"`],
    ['-2', ''],
    ['']
  ]);
});

it('retains the CSV header rules, lexemes, ragged rows and Arrow value bytes', async () => {
  const bytes = new TextEncoder().encode(
    '\uFEFFid; id ; ;value;note\r\n0007;true;1;1.25;"line one\r\nline two; ""quoted"""\r-2;false;;-0;\n3\n'
  );
  const candidate = await makeSourceCandidateFromBytes(bytes, 'legacy.csv');
  const table = await decodeCsvToArrowTable(bytes);
  expect(table.schema.fields.map(field => [field.name, String(field.type)])).toEqual([
    ['id', 'Int32'],
    ['id_2', 'Bool'],
    ['column_2', 'Int32'],
    ['value', 'Float64'],
    ['note', 'Utf8']
  ]);
  expect(table.toArray().map(row => row.toJSON())).toEqual([
    {id: 7, id_2: true, column_2: 1, value: 1.25, note: 'line one\r\nline two; "quoted"'},
    {id: -2, id_2: false, column_2: null, value: -0, note: null},
    {id: 3, id_2: null, column_2: null, value: null, note: null}
  ]);
  expect(Array.from(candidate.readCsvTextColumn!('id')!)).toEqual(['0007', '-2', '3']);
  expect(getColumnValueBytes(table, 'id', 4)).toEqual(
    new Uint8Array(new Int32Array([7, -2, 3]).buffer)
  );
  expect(getColumnValueBytes(table, 'value', 8)).toEqual(
    new Uint8Array(new Float64Array([1.25, -0, 0]).buffer)
  );
  expect(getColumnValidityBits(table, 'value')).toEqual(new Uint8Array([0b011]));
});

it('refuses an empty CSV and accepts a header with no data rows', async () => {
  await expect(decodeCsvToArrowTable(new Uint8Array())).rejects.toThrow('CSV has no header row');
  const table = await decodeCsvToArrowTable(new TextEncoder().encode('id,note\r\n'));
  expect(table.numRows).toBe(0);
  expect(table.schema.fields.map(field => field.name)).toEqual(['id', 'note']);
});

it('decodes the pinned legacy GeoParquet across row groups and preserves the exact input view', async () => {
  const legacy = getLegacyGeoParquetBytes();
  const padded = new Uint8Array(legacy.length + 9).fill(255);
  padded.set(legacy, 4);
  const bytes = padded.subarray(4, 4 + legacy.length);
  const table = await decodeParquetToArrowTable(bytes);
  expect(table.batches.map(batch => batch.numRows)).toEqual([2, 2]);
  expect(table.schema.metadata.get('geo')).toBe(LEGACY_GEO);
  expect(table.schema.metadata.get('fixture')).toBe('tabmigration-legacy');
  expect(table.getChild('track_id')!.type.toString()).toBe('Int64');
  expect(table.getChild('unsigned_id')!.type.toString()).toBe('Uint64');
  expect(Array.from(table.getChild('track_id')!)).toEqual(LEGACY_TRACK_IDS);
  expect(Array.from(table.getChild('unsigned_id')!)).toEqual(LEGACY_UNSIGNED_IDS);
  expect(Array.from(table.getChild('population')!)).toEqual(LEGACY_POPULATIONS);
  expect(Array.from(table.getChild('measurement')!)).toEqual(LEGACY_MEASUREMENTS);
  expect(Array.from(table.getChild('label')!)).toEqual(LEGACY_LABELS);
  expect(
    Array.from(table.getChild('shape')!, value =>
      value === null
        ? null
        : Array.from(value as Uint8Array, byte => byte.toString(16).padStart(2, '0')).join('')
    )
  ).toEqual(LEGACY_WKB_HEX);
  for (const [name, byteWidth, valueHex, validity] of LEGACY_NUMERIC_BUFFERS) {
    expect(getByteHex(getColumnValueBytes(table, name, byteWidth)), name).toBe(valueHex);
    expect(getColumnValidityBits(table, name), name).toEqual(new Uint8Array([validity]));
  }

  const candidate = await makeSourceCandidateFromBytes(bytes, 'legacy.geoparquet');
  expect(candidate.parquetSource?.bytes).toBe(bytes);
  expect(candidate.suggestedGeometryColumn).toBe('shape_geojson');
  expect(candidate.parquetSource?.pointGeometryColumns.get('shape_geojson')).toBe('shape');
  expect(Array.from(candidate.table.getChild('track_id')!)).toEqual(
    LEGACY_TRACK_IDS.map(value => (value === null ? null : String(value)))
  );
  expect(
    Array.from(candidate.table.getChild('shape_geojson')!, value =>
      value === null ? null : JSON.parse(value)
    )
  ).toEqual(LEGACY_POINTS);
});

it('preserves the caller abort reason when a Parquet read is in flight', async () => {
  const reason = new Error('Preview cancelled');
  const controller = new AbortController();
  const read = Blob.prototype.arrayBuffer;
  const readSpy = vi.spyOn(Blob.prototype, 'arrayBuffer').mockImplementationOnce(function (
    this: Blob
  ) {
    const result = read.call(this);
    controller.abort(reason);
    return result;
  });
  try {
    await expect(
      makeSourceCandidateFromBytes(getLegacyGeoParquetBytes(), 'legacy.parquet', null, {
        signal: controller.signal
      })
    ).rejects.toBe(reason);
    expect(readSpy).toHaveBeenCalled();
  } finally {
    readSpy.mockRestore();
  }
});

it('restores an embedded Arrow duration and publishes seconds', async () => {
  const candidate = await makeSourceCandidateFromBytes(
    getLegacyDurationParquetBytes(),
    'duration.parquet'
  );
  const elapsed = candidate.originalTable!.getChild('elapsed')!;
  expect(elapsed.type).toMatchObject({
    typeId: arrow.Type.Duration,
    unit: arrow.TimeUnit.MILLISECOND
  });
  expect(Array.from(elapsed)).toEqual([1500n, null, -250n]);
  expect(Array.from(candidate.table.getChild('elapsed')!)).toEqual([1.5, null, -0.25]);
  expect(candidate.originalTable!.getChild('ticks')!.type).toBeInstanceOf(arrow.Int64);
  expect(Array.from(candidate.table.getChild('ticks')!)).toEqual(['1500', null, '-250']);
});

it('decodes a literal comma in a top-level Parquet column name', async () => {
  const candidate = await makeSourceCandidateFromBytes(
    getLegacyCommaColumnParquetBytes(),
    'stations.parquet'
  );
  expect(candidate.originalTable!.getChild('station,id')!.get(0)).toBe(42);
  expect(candidate.table.getChild('station,id')!.get(0)).toBe(42);
});

it('distinguishes a literal comma field from a nested field with the same joined path', async () => {
  const candidate = await makeSourceCandidateFromBytes(
    getLegacyPathCollisionParquetBytes(),
    'paths.parquet'
  );
  expect(Array.from(candidate.table.getChild('a,b')!)).toEqual([42, -5]);
  expect(Array.from(candidate.originalTable!.getChild('a')!.getChild('b')!)).toEqual([123, 9]);
});

it('restores nullable interleaved XY and prepares native GeoArrow coordinates', async () => {
  const candidate = await makeSourceCandidateFromBytes(
    getLegacyInterleavedPointParquetBytes(),
    'points.parquet'
  );
  const field = candidate.originalTable!.schema.fields.find(field => field.name === 'position')!;
  expect(field.metadata.get('ARROW:extension:name')).toBe('geoarrow.point');
  expect(field.type).toMatchObject({
    typeId: arrow.Type.FixedSizeList,
    listSize: 2,
    valueType: {typeId: arrow.Type.Float, precision: arrow.Precision.DOUBLE}
  });
  const original = candidate.originalTable!.getChild('position')!;
  expect(Array.from(original, point => (point === null ? null : Array.from(point)))).toEqual([
    [14.25, -7.5],
    null,
    [-4.5, 13.75]
  ]);
  const prepared = prepareNativeGeoArrowSource(candidate.table.getChild('position')!, {
    encoding: 'geoarrow.point',
    dimension: 'xy'
  });
  expect(prepared?.metadata.bounds).toEqual([-4.5, -7.5, 14.25, 13.75]);
  expect(prepared?.batches[0].points.positions).toEqual(
    new Float32Array([14.25, -7.5, 0, -4.5, 13.75, 0])
  );
  expect(prepared?.batches[0].points.sourceRows).toEqual(new Uint32Array([0, 2]));
});

it('keeps the physical list when a point row contradicts the fixed-size hint', async () => {
  const coordinate = new arrow.Field('xy', new arrow.Float64(), false);
  const point = new arrow.Field(
    'position',
    new arrow.FixedSizeList(2, coordinate),
    true,
    new Map([['ARROW:extension:name', 'geoarrow.point']])
  );
  const embedded = arrow.tableToIPC(new arrow.Table(new arrow.Schema([point])));
  const bytes = new Uint8Array(
    await ParquetWriter.encode({
      shape: 'object-row-table',
      data: [{position: [1, 2, 3]}],
      schema: {
        fields: [
          {
            name: 'position',
            type: {type: 'list', children: [{name: 'xy', type: 'float64', nullable: false}]},
            nullable: true
          }
        ],
        metadata: {'ARROW:schema': btoa(String.fromCharCode(...embedded))}
      }
    })
  );
  const decoded = await decodeParquetToArrowTable(bytes);
  const column = decoded.getChild('position')!;
  expect(decoded.schema.fields[0].metadata.get('ARROW:extension:name')).toBe('geoarrow.point');
  expect(column.type).toBeInstanceOf(arrow.List);
  expect(Array.from(column.get(0)!)).toEqual([1, 2, 3]);
});

it('suggests coordinate columns for plain Parquet', async () => {
  const table = new arrow.Table({
    lon: arrow.vectorFromArray([-4.5, null], new arrow.Float64()),
    lat: arrow.vectorFromArray([13.75, 1.25], new arrow.Float64())
  });
  const bytes = new Uint8Array(await ParquetWriter.encode(table, {parquet: {dictionary: false}}));
  const candidate = await makeSourceCandidateFromBytes(bytes, 'coordinates.parquet');
  expect(candidate.suggestedCoordinates).toEqual({longitude: 'lon', latitude: 'lat'});
  expect(candidate.table.schema.metadata.has('geo')).toBe(false);
  expect(Array.from(candidate.table.getChild('lon')!)).toEqual([-4.5, null]);
});

it('decodes the same legacy GeoParquet after an interrupted remote download resumes', async () => {
  const bytes = getLegacyGeoParquetBytes();
  const cut = 37;
  const requests: (string | null)[] = [];
  const candidate = await loadResumableRemoteSource('https://example.test/data.parquet', {
    maximumResumes: 1,
    maximumRestarts: 0,
    fetchFunction: async (_url, init) => {
      const range = new Headers(init?.headers).get('Range');
      requests.push(range);
      const headers = new Headers({etag: '"legacy"', 'accept-ranges': 'bytes'});
      if (range) {
        headers.set('content-range', `bytes ${cut}-${bytes.length - 1}/${bytes.length}`);
        return new Response(bytes.subarray(cut), {status: 206, headers});
      }
      headers.set('content-length', String(bytes.length));
      let delivered = false;
      const body = new ReadableStream<Uint8Array>({
        pull(controller) {
          if (delivered) controller.error(new TypeError('network error'));
          else controller.enqueue(bytes.subarray(0, cut));
          delivered = true;
        }
      });
      return new Response(body, {headers});
    }
  });
  expect(requests).toEqual([null, `bytes=${cut}-`]);
  expect(candidate.parquetSource?.bytes).toEqual(bytes);
  expect(candidate.table.schema.metadata.get('geo')).toBe(LEGACY_GEO);
  expect(Array.from(candidate.originalTable!.getChild('track_id')!)).toEqual(LEGACY_TRACK_IDS);
});
