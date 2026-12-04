// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {luma, type Device} from '@luma.gl/core';
import {webgpuAdapter} from '@luma.gl/core/webgpu';
import * as arrow from 'apache-arrow';
import {afterAll, beforeAll, expect, it, vi} from 'vitest';
import {publishKeplerGeoParquetUpload} from '../../../examples/deck/kepler-compute/src/geoparquet-upload';
import {
  loadLocalSource,
  loadRemoteSource
} from '../../../examples/deck/kepler-compute/src/remote-source-loader';
import {preparePublishedGeometry} from '../../../examples/deck/kepler-compute/src/source-publication';
import {makeGeoParquetTestFile} from '../../analysis/test/geospatial-analysis/geoparquet-file-reference';
import {requireTestDevice} from '../../analysis/test/utils/require-test-device';
import {
  getByteHex,
  getColumnValidityBits,
  getColumnValueBytes,
  getLegacyGeoParquetBytes,
  LEGACY_GEO,
  LEGACY_LABELS,
  LEGACY_MEASUREMENTS,
  LEGACY_POINTS,
  LEGACY_TRACK_IDS
} from './tabmigration-legacy-fixture';

let device: Device | undefined;

function makePointFooter(crs?: unknown): string {
  return JSON.stringify({
    version: '1.1.0',
    primary_column: 'shape',
    columns: {shape: {encoding: 'WKB', geometry_types: ['Point'], crs}}
  });
}

const GEOGRAPHIC_GEO = makePointFooter();
const SCALAR_COLUMNS = ['population', 'measurement'];

beforeAll(async () => {
  device = await luma.createDevice({
    id: 'kepler-geoparquet-test-device',
    type: 'webgpu',
    adapters: [webgpuAdapter],
    featureLevel: 'core-max',
    debug: true
  });
});
afterAll(() => device?.destroy());

it('publishes certified GPU values from a local GeoParquet file after role selection', async () => {
  const activeDevice = device;
  requireTestDevice(activeDevice);
  const bytes = await makeGeoParquetTestFile({geo: GEOGRAPHIC_GEO});
  const source = await loadLocalSource(new File([bytes], 'points.parquet'));
  expect(source.table.numRows).toBe(6);
  expect(source.parquetSource?.bytes).toEqual(bytes);
  const geometryRole = source.suggestedGeometryColumn!;
  expect(geometryRole).toBe('shape_geojson');
  // The file and all preview roles stay the same. Only the preview scalar buffers are poisoned.
  const previewBatches = source.table.batches.map(batch => {
    const children = batch.schema.fields.map((field, index) => {
      if (field.name === 'population') {
        return arrow.makeVector(new Int32Array(batch.numRows).fill(999)).data[0];
      }
      if (field.name === 'measurement') {
        return arrow.makeVector(new Float32Array(batch.numRows).fill(123.5)).data[0];
      }
      return batch.data.children[index];
    });
    const data = arrow.makeData({type: batch.data.type, length: batch.numRows, children});
    return new arrow.RecordBatch(batch.schema, data);
  });
  const candidate = {...source, table: new arrow.Table(source.table.schema, previewBatches)};
  expect(candidate.table.getChild('population')!.get(0)).toBe(999);
  expect(candidate.table.getChild('measurement')!.get(0)).toBe(123.5);
  const prepared = await publishKeplerGeoParquetUpload(
    activeDevice,
    candidate,
    geometryRole,
    SCALAR_COLUMNS,
    result => result
  );
  expect(prepared.route).toBe('gpu');
  expect(prepared.table.batches.map(batch => batch.numRows)).toEqual([3, 3]);
  expect(prepared.table.schema.metadata.get('geo')).toBe(source.table.schema.metadata.get('geo'));
  expect(Array.from(prepared.table.getChild('population')!)).toEqual([
    -17,
    0,
    null,
    4001,
    null,
    -9
  ]);
  expect(Array.from(prepared.table.getChild('measurement')!)).toEqual([
    null,
    -0.5,
    0,
    7.25,
    null,
    -13.5
  ]);
  expect(getColumnValueBytes(prepared.table, 'population', 4)).toEqual(
    new Uint8Array(new Int32Array([-17, 0, 0, 4001, 0, -9]).buffer)
  );
  expect(getColumnValueBytes(prepared.table, 'measurement', 4)).toEqual(
    new Uint8Array(new Float32Array([0, -0.5, 0, 7.25, 0, -13.5]).buffer)
  );
  expect(getColumnValidityBits(prepared.table, 'population')).toEqual(new Uint8Array([0b101011]));
  expect(getColumnValidityBits(prepared.table, 'measurement')).toEqual(new Uint8Array([0b101110]));
  expect(
    Array.from(prepared.table.getChild(geometryRole)!, value =>
      value === null ? null : JSON.parse(value)
    )
  ).toEqual([
    {type: 'Point', coordinates: [14.25, -7.5]},
    null,
    {type: 'Point', coordinates: [1 / 3, 26.125]},
    {type: 'Point', coordinates: []},
    {type: 'Point', coordinates: [-4.5, 13.75]},
    null
  ]);
});

it('publishes the loaders.gl whole-file fallback for unsupported geometry pages loaded by URL', async () => {
  const activeDevice = device;
  requireTestDevice(activeDevice);
  const bytes = await makeGeoParquetTestFile({
    geometryEncoding: 'DELTA_BYTE_ARRAY',
    geo: GEOGRAPHIC_GEO
  });
  const source = await loadRemoteSource('https://example.invalid/points.parquet', {
    fetchFunction: async () =>
      new Response(bytes, {headers: {'Content-Type': 'application/octet-stream'}})
  });
  expect(source.parquetSource?.bytes).toEqual(bytes);
  const prepared = await publishKeplerGeoParquetUpload(
    activeDevice,
    source,
    source.suggestedGeometryColumn,
    ['population', 'measurement'],
    result => result
  );
  expect(prepared.route).toBe('cpu');
  expect(prepared.table.numRows).toBe(6);
  expect(Array.from(prepared.table.getChild('population')!)).toEqual([
    -17,
    0,
    null,
    4001,
    null,
    -9
  ]);
  expect(Array.from(prepared.table.getChild('measurement')!)).toEqual([
    null,
    -0.5,
    0,
    7.25,
    null,
    -13.5
  ]);
});

it('publishes the pinned legacy GeoParquet with its exact Int64 labels and map coordinates', async () => {
  const activeDevice = device;
  requireTestDevice(activeDevice);
  const source = await loadLocalSource(new File([getLegacyGeoParquetBytes()], 'legacy.geoparquet'));
  const prepared = await publishKeplerGeoParquetUpload(
    activeDevice,
    source,
    source.suggestedGeometryColumn,
    ['track_id', 'measurement', 'label'],
    result => result
  );
  expect(prepared.route).toBe('cpu');
  expect(prepared.table.schema.metadata.get('geo')).toBe(LEGACY_GEO);
  expect(Array.from(prepared.table.getChild('track_id')!)).toEqual(
    LEGACY_TRACK_IDS.map(value => (value === null ? null : String(value)))
  );
  expect(Array.from(prepared.table.getChild('label')!)).toEqual(LEGACY_LABELS);
  expect(Array.from(prepared.table.getChild('measurement')!)).toEqual(LEGACY_MEASUREMENTS);
  expect(getByteHex(getColumnValueBytes(prepared.table, 'measurement', 4))).toBe(
    '000000bf000000bf0000e840000058c1'
  );
  expect(getColumnValidityBits(prepared.table, 'measurement')).toEqual(new Uint8Array([0x0e]));
  expect(
    Array.from(prepared.table.getChild(prepared.geometryRole!)!, value =>
      value === null ? null : JSON.parse(value)
    )
  ).toEqual(LEGACY_POINTS);
});

it('withholds publication when the second group fails its geometry certificate', async () => {
  const activeDevice = device;
  requireTestDevice(activeDevice);
  const bytes = await makeGeoParquetTestFile({invalidLastPoint: true, geo: GEOGRAPHIC_GEO});
  const source = await loadLocalSource(new File([bytes], 'invalid.parquet'));
  const publish = vi.fn();
  await expect(
    publishKeplerGeoParquetUpload(
      activeDevice,
      source,
      source.suggestedGeometryColumn,
      ['population', 'measurement'],
      publish
    )
  ).rejects.toThrow(
    /^GPUGeoParquetTable row group 1 did not certify geometry and selected scalar output/
  );
  expect(publish).not.toHaveBeenCalled();
});

it('prepares projected GeoParquet map geometry in longitude and latitude on both routes', async () => {
  const activeDevice = device;
  requireTestDevice(activeDevice);
  const geo = makePointFooter({type: 'ProjectedCRS', id: {authority: 'EPSG', code: 3857}});
  const bytes = await makeGeoParquetTestFile({geo, firstPoint: [10, 20]});
  const source = await loadLocalSource(new File([bytes], 'mercator.parquet'));
  // Independently invert Web Mercator using the spherical latitude formula.
  const longitude = (10 / 6378137) * (180 / Math.PI);
  const latitude = Math.atan(Math.sinh(20 / 6378137)) * (180 / Math.PI);
  for (const [route, columns] of [
    ['gpu', SCALAR_COLUMNS],
    ['cpu', [...SCALAR_COLUMNS, 'label']]
  ] as const) {
    const result = await publishKeplerGeoParquetUpload(
      activeDevice,
      source,
      source.suggestedGeometryColumn,
      columns,
      result => result
    );
    expect(result.route).toBe(route);
    expect(result.geometryRole).toBe('shape_geojson');
    const prepared = preparePublishedGeometry(result.table, result.geometryRole!);
    expect(prepared.metadata.crs).toBe('OGC:CRS84');
    expect(Array.from(prepared.batches[0].points.positions.slice(0, 3))).toEqual([
      Math.fround(longitude),
      Math.fround(latitude),
      0
    ]);
    const original = result.table.getChild('shape')!.get(0) as Uint8Array;
    const raw = new DataView(original.buffer, original.byteOffset, original.byteLength);
    expect([raw.getFloat64(5, true), raw.getFloat64(13, true)]).toEqual([10, 20]);
    expect(result.table.schema.metadata.get('geo')).toBe(geo);
  }
});

it.each([
  null,
  {type: 'ProjectedCRS', id: {authority: 'EPSG', code: 27700}}
])('retains GeoParquet rows without a geographic layer for CRS %j', async crs => {
  const activeDevice = device;
  requireTestDevice(activeDevice);
  const geo = makePointFooter(crs);
  const bytes = await makeGeoParquetTestFile({geo});
  const source = await loadLocalSource(new File([bytes], 'unsupported-crs.parquet'));
  expect(source.suggestedGeometryColumn).toBeUndefined();
  expect(source.suggestedCoordinates).toBeUndefined();
  const result = await publishKeplerGeoParquetUpload(
    activeDevice,
    source,
    'shape',
    SCALAR_COLUMNS,
    result => result
  );
  expect(result.geometryRole).toBeUndefined();
  expect(result.table.numRows).toBe(6);
  expect(result.table.getChild('shape')!.get(0)).toBeInstanceOf(Uint8Array);
  expect(result.table.getChild('shape_geojson')).toBeNull();
  expect(result.table.schema.metadata.get('geo')).toBe(geo);
});

it('retains identical binary64 map geometry when the scalar projection changes routes', async () => {
  const activeDevice = device;
  requireTestDevice(activeDevice);
  const bytes = await makeGeoParquetTestFile({geo: GEOGRAPHIC_GEO});
  const source = await loadLocalSource(new File([bytes], 'precision.parquet'));
  const geometryRole = source.suggestedGeometryColumn!;
  const gpu = await publishKeplerGeoParquetUpload(
    activeDevice,
    source,
    geometryRole,
    SCALAR_COLUMNS,
    result => result
  );
  const cpu = await publishKeplerGeoParquetUpload(
    activeDevice,
    source,
    geometryRole,
    [...SCALAR_COLUMNS, 'label'],
    result => result
  );
  expect([gpu.route, cpu.route]).toEqual(['gpu', 'cpu']);
  const gpuGeometry = Array.from(gpu.table.getChild(geometryRole)!);
  const cpuGeometry = Array.from(cpu.table.getChild(geometryRole)!);
  expect(gpuGeometry).toEqual(cpuGeometry);
  for (const result of [gpu, cpu]) {
    const point = preparePublishedGeometry(result.table.slice(2, 3), geometryRole);
    expect(point.metadata.bounds).toEqual([1 / 3, 26.125, 1 / 3, 26.125]);
  }
  // The point renderer packs only high words. Feed the same retained coordinates into the
  // flat-map path preparer, which exposes the rendered low words.
  const prepareLowWords = (geometry: typeof gpuGeometry) => {
    const coordinates = [geometry[0], geometry[2]].map(row => JSON.parse(row).coordinates);
    return preparePublishedGeometry(
      new arrow.Table({
        path: arrow.vectorFromArray(
          [JSON.stringify({type: 'LineString', coordinates})],
          new arrow.Utf8()
        )
      }),
      'path'
    ).batches[0].paths.positionsLow;
  };
  const gpuLow = prepareLowWords(gpuGeometry);
  expect(gpuLow).toEqual(prepareLowWords(cpuGeometry));
  expect(gpuLow).toEqual(new Float32Array([0, 0, Math.fround(1 / 3 - Math.fround(1 / 3)), 0]));
});
