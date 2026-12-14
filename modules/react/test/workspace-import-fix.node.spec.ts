// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {convertGeometryToWKB} from '@loaders.gl/core/wkt';
import * as arrow from 'apache-arrow';
import {expect, test, vi} from 'vitest';
import {exportMapFeatures} from '../src/map/features';
import {readImport} from '../src/workspace/import-file';
import {prepareImport, previewImport} from '../src/workspace/import-preview';
import {temporalTools} from '../src/workspace/processing/motion-time';
import {getToolDefaults, getToolIssue} from '../src/workspace/processing/parameters';
import {createLayer, filterRows} from '../src/workspace/session';

function readFile(name: string, data: string | Uint8Array<ArrayBuffer>) {
  return readImport({file: new File([data], name), mapping: {}}, () => {});
}

function readArrow(table: arrow.Table) {
  return readFile('observations.arrow', new Uint8Array(arrow.tableToIPC(table)));
}

test('oversized files are rejected before any bytes are read', async () => {
  const file = new File([], 'oversized.csv');
  Object.defineProperty(file, 'size', {value: 128 * 1024 * 1024 + 1});
  const read = vi.spyOn(file, 'arrayBuffer');
  await expect(readImport({file, mapping: {}}, () => {})).rejects.toThrow(/128 MiB/);
  expect(read).not.toHaveBeenCalled();
});

function makeSparseRecords(rows: number, columns: number) {
  return Array.from({length: rows}, (_, row) => ({
    lon: 1,
    lat: 2,
    ['field' + (row % columns)]: row
  }));
}

test('NDJSON stops before expanding excessive distinct keys or a sparse row-by-column product', async () => {
  const jsonLines = (rows: number, columns: number) =>
    makeSparseRecords(rows, columns)
      .map(record => JSON.stringify(record))
      .join('\n');
  await expect(readFile('wide.ndjson', jsonLines(513, 513))).rejects.toThrow(/distinct columns/);
  await expect(readFile('sparse.ndjson', jsonLines(9_000, 500))).rejects.toThrow(/row-by-column/);
  const valid = await readFile('small.ndjson', jsonLines(3, 3));
  expect(valid.features).toHaveLength(3);
});

test('sparse GeoJSON stops before the imported features reach dense layer construction', async () => {
  const point = {
    type: 'Feature',
    geometry: {type: 'Point', coordinates: [1, 2]}
  };
  // The row-by-column product alone fits, but the workspace also stores each row.
  const features = makeSparseRecords(7_966, 500).map(properties => ({...point, properties}));
  const preview = await readFile(
    'sparse.geojson',
    JSON.stringify({type: 'FeatureCollection', features})
  );
  expect(preview.error).toMatch(/row-by-column/);
  expect(preview.features).toEqual([]);
  expect(prepareImport('sparse.geojson', 'Wide', preview, true)).toBeUndefined();
});

test('already decoded tables are capped before producing point properties', () => {
  const columns = ['lon', 'lat'];
  const data = [columns, ...Array<string[]>(250_001).fill(['1', '2'])];
  const preview = previewImport({columns, data, longitude: 'lon', latitude: 'lat'});
  expect(preview.error).toMatch(/250,000 rows/);
  expect(preview.features).toEqual([]);
  expect(preview.table).toBeUndefined();
});

const FIRST_TIME = Date.UTC(2024, 0, 1);
const SECOND_TIME = FIRST_TIME + 10_000;

test.each([
  {unit: 'seconds', type: new arrow.TimestampSecond('UTC')},
  {unit: 'milliseconds', type: new arrow.TimestampMillisecond('UTC')},
  {unit: 'microseconds', type: new arrow.TimestampMicrosecond('UTC')},
  {unit: 'nanoseconds', type: new arrow.TimestampNanosecond('UTC')}
])('Arrow timestamps in $unit use UTC dates through timeline filtering and rolling analysis', async ({
  type
}) => {
  const table = new arrow.Table({
    lon: arrow.vectorFromArray([1, 2]),
    lat: arrow.vectorFromArray([2, 3]),
    Time: arrow.vectorFromArray([FIRST_TIME, SECOND_TIME], type),
    Reading: arrow.vectorFromArray([8, 10])
  });
  const imported = await readArrow(table);
  const layer = createLayer({name: 'Observations', features: imported.features}, 'observations');
  expect(layer.dates).toContainEqual({key: 'Time', values: [FIRST_TIME, SECOND_TIME]});
  expect(layer.columns.map(({key}) => key)).not.toContain('Time');
  expect(filterRows(layer, {timeField: 'Time', time: [SECOND_TIME, SECOND_TIME]})).toEqual([1]);
  expect(exportMapFeatures(layer.features, 'geojson')).toContain('2024-01-01T00:00:10.000Z');

  const tool = temporalTools.find(({id}) => id === 'rolling-window')!;
  const input = {layer, layers: [layer], kind: layer.kind, rows: [0, 1]};
  const values = getToolDefaults(tool, input);
  expect(getToolIssue(tool, input, values)).toBeUndefined();
  const result = await tool.run({...input, values, signal: new AbortController().signal});
  expect(result.features.map(feature => feature.properties['windowMean'])).toEqual([8, 9]);
});

function makeGeometryTable({
  time = arrow.vectorFromArray([FIRST_TIME, SECOND_TIME], new arrow.TimestampMillisecond('UTC')),
  schemaCrs,
  extensionCrs
}: {
  time?: arrow.Vector;
  schemaCrs?: unknown;
  extensionCrs?: unknown;
} = {}) {
  const rows = Array.from({length: time.length}, (_, row) => row);
  const table = new arrow.Table({
    geometry: arrow.vectorFromArray(
      rows.map(
        row =>
          new Uint8Array(convertGeometryToWKB({type: 'Point', coordinates: [10 + row, 50 + row]}))
      ),
      new arrow.Binary()
    ),
    Day: arrow.vectorFromArray(
      rows.map(row => (row === 0 ? FIRST_TIME : null)),
      new arrow.DateDay()
    ),
    Time: time,
    Reading: arrow.vectorFromArray(
      rows.map(row => 8 + row * 2),
      new arrow.Int32()
    )
  });
  const metadata = JSON.stringify({
    version: '1.1.0',
    primary_column: 'geometry',
    columns: {geometry: {encoding: 'WKB', geometry_types: ['Point'], crs: schemaCrs}}
  });
  const [geometry, ...attributes] = table.schema.fields;
  if (extensionCrs !== undefined) {
    geometry.metadata.set('ARROW:extension:name', 'geoarrow.wkb');
    geometry.metadata.set('ARROW:extension:metadata', JSON.stringify({crs: extensionCrs}));
  }
  return new arrow.Table(
    new arrow.Schema([geometry, ...attributes], new Map([['geo', metadata]])),
    table.batches
  );
}

test('geometry-bearing Arrow keeps typed dates and timestamps in UTC while retaining missing dates and numeric properties', async () => {
  const preview = await readArrow(makeGeometryTable());
  expect(preview.features.map(feature => feature.properties)).toEqual([
    {Day: '2024-01-01T00:00:00.000Z', Time: '2024-01-01T00:00:00.000Z', Reading: 8},
    {Day: null, Time: '2024-01-01T00:00:10.000Z', Reading: 10}
  ]);
});

function geographicCrs(unit: unknown, name = 'WGS 84') {
  return {
    type: 'GeographicCRS',
    name,
    datum: {
      type: 'GeodeticReferenceFrame',
      name,
      ellipsoid: {name: 'WGS 84', semi_major_axis: 6378137, inverse_flattening: 298.257223563}
    },
    coordinate_system: {
      subtype: 'ellipsoidal',
      axis: [
        {name: 'Longitude', abbreviation: 'Lon', direction: 'east', unit},
        {name: 'Latitude', abbreviation: 'Lat', direction: 'north', unit}
      ]
    }
  };
}

const GRADS = geographicCrs({type: 'AngularUnit', name: 'grad', conversion_factor: Math.PI / 200});

test('geographic Arrow accepts degree axes and rejects grad axes even when coordinates fit degree bounds', async () => {
  const degrees = await readArrow(makeGeometryTable({schemaCrs: geographicCrs('degree')}));
  expect(degrees.features[0].geometry.coordinates).toEqual([10, 50]);
  await expect(readArrow(makeGeometryTable({schemaCrs: GRADS}))).rejects.toThrow(
    /longitude and latitude in degrees/
  );
});

test('geographic Arrow validates both CRS declarations, including when the schema omits the CRS', async () => {
  for (const metadata of [
    {extensionCrs: GRADS},
    {schemaCrs: 'OGC:CRS84', extensionCrs: GRADS},
    {schemaCrs: GRADS, extensionCrs: 'EPSG:4326'}
  ]) {
    await expect(readArrow(makeGeometryTable(metadata))).rejects.toThrow(
      /longitude and latitude in degrees/
    );
  }
  await expect(
    readArrow(
      makeGeometryTable({
        schemaCrs: geographicCrs('degree'),
        extensionCrs: geographicCrs('degree', 'Custom reference frame')
      })
    )
  ).rejects.toThrow(/conflicting geometry CRS/i);
  const degreesCrs = geographicCrs('degree');
  await expect(
    readArrow(
      makeGeometryTable({
        schemaCrs: {...degreesCrs, id: {authority: 'EPSG', code: 4326}},
        extensionCrs: {...degreesCrs, id: {authority: 'EPSG', code: 4269}}
      })
    )
  ).rejects.toThrow(/conflicting geometry CRS/i);
  const degrees = await readArrow(
    makeGeometryTable({
      schemaCrs: 'OGC:CRS84',
      extensionCrs: 'EPSG:4326'
    })
  );
  expect(degrees.features[0].geometry.coordinates).toEqual([10, 50]);
});

test.each([
  'plain',
  'geometry-bearing',
  'dictionary'
])('%s Arrow floors raw nanoseconds at calendar and negative epoch boundaries', async format => {
  const type = new arrow.TimestampNanosecond('UTC');
  const storage = arrow.makeVector(
    arrow.makeData({
      type,
      data: BigInt64Array.of(1704067199999999999n, 1704067200000000000n, -1n, 0n, 50n),
      length: 5,
      nullCount: 1,
      nullBitmap: new Uint8Array([0b01111])
    })
  );
  const time =
    format === 'dictionary'
      ? arrow.makeVector(
          arrow.makeData({
            type: new arrow.Dictionary(type, new arrow.Int8()),
            data: Int8Array.of(0, 1, 2, 3, 4),
            length: 5,
            dictionary: storage
          })
        )
      : storage;
  const table =
    format === 'geometry-bearing'
      ? makeGeometryTable({time})
      : new arrow.Table({
          lon: arrow.vectorFromArray(Array<number>(5).fill(1)),
          lat: arrow.vectorFromArray(Array<number>(5).fill(2)),
          Time: time
        });
  const preview = await readArrow(table);
  expect(preview.features.map(feature => feature.properties['Time'])).toEqual([
    '2023-12-31T23:59:59.999Z',
    '2024-01-01T00:00:00.000Z',
    '1969-12-31T23:59:59.999Z',
    '1970-01-01T00:00:00.000Z',
    format === 'geometry-bearing' ? null : ''
  ]);
});
