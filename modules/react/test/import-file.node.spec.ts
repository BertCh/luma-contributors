// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readFile} from 'node:fs/promises';
import {convertGeometryToWKB} from '@loaders.gl/core/wkt';
import {GeoTIFFRasterLoaderWithParser} from '@loaders.gl/raster/geotiff/raster-parser';
import {ParquetWriter} from '@loaders.gl/tables/parquet/bundled';
import * as arrow from 'apache-arrow';
import {test, expect, vi, onTestFinished} from 'vitest';
import {getFeatureBounds} from '../src/map/features';
import {readImport, type ImportMapping} from '../src/workspace/import-file';
import {prepareImport} from '../src/workspace/import-preview';
import {previewRaster} from '../src/workspace/import-raster';
import {getGrid} from '../src/workspace/processing/raster-grid';
import {zonesTool} from '../src/workspace/processing/raster-zones';
import {createLayer, layerDocument, loadLayers} from '../src/workspace/session';

function decode(
  name: string,
  data: string | ArrayBuffer | Uint8Array<ArrayBuffer>,
  mapping: ImportMapping = {}
) {
  return readImport({file: new File([data], name), mapping}, () => {});
}

test('remapping preserves coordinate choices and explicit rejection decisions', async () => {
  const data = 'east\tnorth\tcode\n-71\t42\t007\n-72\t99\t010';
  expect((await decode('test.tsv', data)).error).toMatch(/longitude/);
  const preview = await decode('test.tsv', data, {longitude: 'east', latitude: 'north'});
  expect(preview.features[0].properties).toEqual({code: '007'});
  expect(preview.rejected).toBe(1);
  expect(prepareImport('test.tsv', 'Layer', preview, false)).toBeUndefined();
});

test('XYZ accepts irregular whitespace and headerless rows, preserving heights', async () => {
  const input = await decode('cloud.xyz', '-71  42\t10\n-72  43 8\n');
  expect(input.features.map(item => item.properties['Elevation'])).toEqual(['10', '8']);
  expect(input.features[0].geometry.coordinates).toEqual([-71, 42]);
  const header = await decode('cloud.xyz', 'x,y,z,identifier\n10,20,30,047');
  expect(header.features[0].properties).toEqual({Elevation: '30', identifier: '047'});
});

test('comma-delimited XYZ blocks malformed quotes instead of merging points', async () => {
  await expect(decode('cloud.xyz', 'x,y,z,name\n1,2,3,"bad"tail\n4,5,6,end')).rejects.toThrow(
    /closing quote/
  );
});

test('comma-delimited XYZ rejects mixed record line endings and preserves embedded newlines', async () => {
  await expect(decode('cloud.xyz', 'x,y,z,name\r\n1,2,3,"bad"\n4,5,6,end')).rejects.toThrow(
    /mixed record endings/i
  );
  const valid = await decode('cloud.xyz', 'x,y,z,name\r\n1,2,3,"first\nsecond"\r\n4,5,6,end');
  expect(valid.features.map(feature => feature.properties['name'])).toEqual([
    'first\nsecond',
    'end'
  ]);
});

test('XYZ rejects an unexpected quote inside an unquoted field', async () => {
  await expect(decode('cloud.xyz', 'x,y,z,name\n1,2,3,ab"cd')).rejects.toThrow(/unexpected quote/i);
});

test('read geographic PLY vertices and WKT geometry with loaders.gl', async () => {
  const text =
    'ply\nformat ascii 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\nend_header\n-71 42 8\n-72 43 9\n';
  const input = await decode('cloud.ply', text);
  expect(input.features[0].properties['Elevation']).toBe(8);
  expect(input.features[1].geometry.coordinates).toEqual([-72, 43]);
  expect((await decode('path.wkt', 'LINESTRING(0 0, 1 1)')).features[0].geometry.type).toBe(
    'LineString'
  );
  await expect(decode('wrong.wkt', 'SRID=3857;POINT(1 2)')).rejects.toThrow(/EPSG/);
});

test.each([
  'SRID = 4326;POINT(1 2)',
  'SRID=4326 ;POINT(1 2)'
])('WKT honors the decoded SRID in %s', async text => {
  const input = await decode('place.wkt', text);
  expect(input.features[0].geometry).toEqual({type: 'Point', coordinates: [1, 2]});
});

test('Arrow IPC preserves identifier strings and 64-bit values', async () => {
  const table = arrow.tableFromArrays({
    lon: [-71, -72],
    lat: [42, 43],
    code: ['007', '099'],
    origin: [9007199254740993n, 9007199254740994n]
  });
  const input = await decode('observations.arrow', new Uint8Array(arrow.tableToIPC(table)));
  expect(input.features[0].properties).toEqual({code: '007', origin: '9007199254740993'});
});

test('GeoParquet decodes primary WKB geometry, reports null geometries and rejects projected input', async () => {
  const rows = new arrow.Table({
    shape: arrow.vectorFromArray(
      [new Uint8Array(convertGeometryToWKB({type: 'Point', coordinates: [12, 33]})), null],
      new arrow.Binary()
    ),
    value: arrow.vectorFromArray([123, 456], new arrow.Int32())
  });
  async function load(crs?: string) {
    const metadata = JSON.stringify({
      version: '1.1.0',
      primary_column: 'shape',
      columns: {shape: {encoding: 'WKB', geometry_types: ['Point'], crs}}
    });
    const schema = new arrow.Schema(rows.schema.fields, new Map([['geo', metadata]]));
    return decode(
      'places.parquet',
      await ParquetWriter.encode(new arrow.Table(schema, rows.batches), {
        parquet: {dictionary: false}
      })
    );
  }
  const input = await load();
  expect(input.features[0].geometry.coordinates).toEqual([12, 33]);
  expect(input.features[0].properties).toEqual({value: 123});
  expect(input.rejected).toBe(1);
  await expect(load('EPSG:3857')).rejects.toThrow(/geographic/);
});

test('native raster preserves masks before scaling, corrects point registration and rejects missing CRS', async () => {
  const image = {
    width: 2,
    height: 2,
    index: 0,
    noData: -1,
    crs: 'EPSG:4326',
    metadata: null,
    geoKeys: {GTRasterTypeGeoKey: 2},
    fileDirectory: {ModelTiepoint: [0, 0, 0, 2, 5, 0], ModelPixelScale: [1, 1, 0]},
    bands: [{index: 0, data: new Int16Array([2, 3, -1, 0]), metadata: {SCALE: '2', OFFSET: '5'}}]
  };
  const result = await previewRaster(image);
  expect(result.features.map(feature => feature.properties['Band 1'])).toEqual([9, 11, null, 5]);
  expect(getFeatureBounds(result.features)).toEqual([1.5, 3.5, 3.5, 5.5]);
  expect(result.confirmation).toBeUndefined();
  await expect(previewRaster({...image, crs: undefined})).rejects.toThrow(/EPSG/);
});

function makeFloat32GeoTiff(noData: string) {
  const encodedNoData = new TextEncoder().encode(noData + '\0');
  const tagCount = 14;
  const scaleOffset = 8 + 2 + tagCount * 12 + 4;
  const tieOffset = scaleOffset + 3 * 8;
  const keysOffset = tieOffset + 6 * 8;
  const samplesOffset = keysOffset + 8 * 2;
  const noDataOffset = samplesOffset + 2 * 4;
  const buffer = new ArrayBuffer(noDataOffset + encodedNoData.length);
  const view = new DataView(buffer);
  view.setUint16(0, 0x4949, true);
  view.setUint16(2, 42, true);
  view.setUint32(4, 8, true);
  view.setUint16(8, tagCount, true);
  [
    [256, 4, 1, 2], // ImageWidth
    [257, 4, 1, 1], // ImageLength
    [258, 3, 1, 32], // BitsPerSample
    [259, 3, 1, 1], // Compression
    [262, 3, 1, 1], // PhotometricInterpretation
    [273, 4, 1, samplesOffset], // StripOffsets
    [277, 3, 1, 1], // SamplesPerPixel
    [278, 4, 1, 1], // RowsPerStrip
    [279, 4, 1, 8], // StripByteCounts
    [339, 3, 1, 3], // SampleFormat
    [33550, 12, 3, scaleOffset], // ModelPixelScale
    [33922, 12, 6, tieOffset], // ModelTiepoint
    [34735, 3, 8, keysOffset], // GeoKeyDirectory
    [42113, 2, encodedNoData.length, noDataOffset] // GDAL_NODATA
  ].forEach(([tag, type, count, value], index) => {
    const offset = 10 + index * 12;
    view.setUint16(offset, tag, true);
    view.setUint16(offset + 2, type, true);
    view.setUint32(offset + 4, count, true);
    view.setUint32(offset + 8, value, true);
  });
  view.setFloat64(scaleOffset, 1, true);
  view.setFloat64(scaleOffset + 8, 1, true);
  [1, 1, 0, 1, 2048, 0, 1, 4326].forEach((value, index) =>
    view.setUint16(keysOffset + index * 2, value, true)
  );
  view.setFloat32(samplesOffset, Number(noData), true);
  view.setFloat32(samplesOffset + 4, 5, true);
  new Uint8Array(buffer).set(encodedNoData, noDataOffset);
  return buffer;
}

test('binary Float32 GeoTIFF masks the rounded GDAL NoData sentinel', async () => {
  const input = await decode('float.tif', makeFloat32GeoTiff('-3.4028235e38'));
  expect(input.features.map(feature => feature.properties['Band 1'])).toEqual([null, 5]);
  expect(input.details).toContain('1 missing values');
});

test('raster masks honor each band precision before scaling and preserve nonfinite handling', async () => {
  const noData = -3.4028235e38;
  const metadata = {SCALE: '2', OFFSET: '1'};
  const image = {
    width: 4,
    height: 1,
    index: 0,
    crs: 'EPSG:4326',
    metadata: null,
    geoKeys: null,
    fileDirectory: {ModelTiepoint: [0, 0, 0, 2, 5, 0], ModelPixelScale: [1, 1, 0]},
    bands: [
      {index: 0, data: Float32Array.of(noData, 2, NaN, Infinity), metadata},
      {index: 1, data: Float64Array.of(noData, Math.fround(noData), NaN, 4), metadata}
    ]
  };
  const input = await previewRaster({...image, noData});
  expect(input.features.map(feature => feature.properties)).toEqual([
    {'Band 1': null, 'Band 2': null},
    {'Band 1': 5, 'Band 2': Math.fround(noData) * 2 + 1},
    {'Band 1': null, 'Band 2': null},
    {'Band 1': null, 'Band 2': 9}
  ]);
  const nan = await previewRaster({...image, noData: NaN});
  expect(nan.features[0].properties['Band 1']).toBe(Math.fround(noData) * 2 + 1);
  expect(nan.features[2].properties).toEqual({'Band 1': null, 'Band 2': null});
});

test('imported GeoTIFF describes band precision and applies exposure to equal values consistently', async () => {
  const threshold = 0.7;
  const sample = Math.fround(threshold);
  const preview = await previewRaster({
    width: 2,
    height: 2,
    index: 0,
    noData: null,
    crs: 'EPSG:4326',
    metadata: null,
    geoKeys: {GTRasterTypeGeoKey: 2},
    fileDirectory: {ModelTiepoint: [0, 0, 0, 2, 5, 0], ModelPixelScale: [1, 1, 0]},
    bands: [
      {index: 0, data: new Float32Array(4).fill(sample), metadata: {SCALE: '1', OFFSET: '0'}},
      {index: 1, data: new Float64Array(4).fill(sample), metadata: null},
      {index: 2, data: new Float32Array(4).fill(sample / 2), metadata: {SCALE: '2'}},
      {index: 3, data: new Float32Array(4).fill(-sample), metadata: {OFFSET: String(2 * sample)}}
    ]
  });
  const dataset = prepareImport('mixed.tif', 'Measurements', structuredClone(preview), false)!;
  const [layer] = loadLayers(JSON.stringify(layerDocument([createLayer(dataset, 'raster')])));
  const feature = layer.features[3];
  expect(Object.values(feature.properties)).toEqual([sample, sample, sample, sample]);
  const zone = createLayer({name: 'Zone', features: [feature]}, 'zone');
  const input = {layer, kind: layer.kind, rows: [3], layers: [layer, zone]};
  const grid = getGrid(input);
  expect(grid).toMatchObject({
    width: 2,
    height: 2,
    spacing: [1, 1],
    firstCenter: [2, 5],
    float32Bands: ['Band 1']
  });
  expect([...grid.rows]).toEqual([-1, -1, -1, 3]);
  for (const [field, count] of Object.entries({
    'Band 1': 1,
    'Band 2': 1,
    'Band 3': 1,
    'Band 4': 1
  })) {
    const result = await zonesTool.run({
      ...input,
      signal: new AbortController().signal,
      values: {field, threshold, zones: zone.id}
    });
    expect(result.features[0].properties['Above threshold']).toBe(count);
  }
});

test('reprojects actual GeoTIFF and requires confirmation before importing resampled polygons', async () => {
  const data = await readFile(
    new URL(
      '../../../examples/deck/spatial-analysis-showcase/src/scenes/change-journey/change-journey-west.tif',
      import.meta.url
    )
  );
  const bytes = new Uint8Array(data);
  await expect(
    GeoTIFFRasterLoaderWithParser.parse(bytes.buffer, {geotiff: {decoder: 'native'}})
  ).rejects.toThrow(/compatibility decoder/);
  const input = await decode('sample.tif', bytes);
  expect(input.features).toHaveLength(24);
  expect(Object.keys(input.features[0].properties)).toHaveLength(7);
  expect(getFeatureBounds(input.features)[0]).toBeCloseTo(-123, 4);
  expect(getFeatureBounds(input.features)[3]).toBeCloseTo(37.94759, 4);
  expect(prepareImport('sample.tif', 'Sample', input, true)).toBeUndefined();
  const dataset = prepareImport('sample.tif', 'Sample', input, true, true)!;
  expect(dataset.source).toMatch(/EPSG:32610/);
  const layer = createLayer(dataset, 'projected');
  const grid = getGrid({layer, kind: layer.kind, rows: [23], layers: [layer]});
  expect(grid.width * grid.height).toBe(24);
  expect(grid.rows[23]).toBe(23);
  const [west, south, east, north] = getFeatureBounds(input.features);
  expect(grid.spacing).toEqual([(east - west) / grid.width, (north - south) / grid.height]);
});

test('GeoTIFF import calls loaders.gl in automatic mode and explains a missing compatibility peer', async () => {
  const parse = vi
    .spyOn(GeoTIFFRasterLoaderWithParser, 'parse')
    .mockRejectedValueOnce(
      new Error("Cannot find package 'geotiff' imported from the loaders.gl adapter")
    );
  onTestFinished(() => parse.mockRestore());
  await expect(decode('sample.tif', new ArrayBuffer(0))).rejects.toThrow(
    /loaders\.gl geotiff compatibility peer/
  );
  expect(parse).toHaveBeenCalledWith(expect.any(ArrayBuffer), {
    geotiff: expect.objectContaining({decoder: 'auto'})
  });
});

test('table reprojection retains the source preview and records the declared EPSG code', async () => {
  const mapping = {longitude: 'east', latitude: 'north', epsg: '32610'};
  const input = await decode(
    'sites.csv',
    'east,north,name\n500000,4200000,Station\n,4200000,Unknown',
    mapping
  );
  expect(input.features[0].geometry.coordinates[0]).toBeCloseTo(-123, 5);
  expect(input.features[0].geometry.coordinates[1]).toBeCloseTo(37.94759, 5);
  expect(input.details).toContain('EPSG:32610');
  expect(input.table?.data[1]).toEqual(['500000', '4200000', 'Station']);
  expect(input.rejected).toBe(1);
});

test('LAS preserves source height and classification while transforming a compound horizontal CRS', async () => {
  const data = await readFile(
    new URL('../../analysis/test/oracles/upstream-golden/PDAL/autzen-bmx-2010.las', import.meta.url)
  );
  const input = await decode('returns.las', new Uint8Array(data));
  expect(input.features).toHaveLength(829);
  expect(input.features[0].geometry.coordinates[0]).toBeCloseTo(-123.0654, 4);
  expect(input.features[0].geometry.coordinates[1]).toBeCloseTo(44.0544, 4);
  expect(input.features[0].properties['Elevation']).toBeCloseTo(426.54, 2);
  expect(input.features[0].properties['Classification']).toEqual(expect.any(Number));
});

test('GeoJSON Lines and JSON Lines retain source identifiers and invalid row counts', async () => {
  const records = await decode(
    'obs.jsonl',
    '{"longitude":1,"latitude":2,"id":"007"}\n{"longitude":3,"latitude":91,"id":"008"}'
  );
  expect(records.rejected).toBe(1);
  expect(records.features[0].properties).toEqual({id: '007'});
  const features = await decode(
    'sample.geojsonl',
    '{"type":"Feature","geometry":{"type":"Point","coordinates":[3,4]},"properties":{}}\n{"type":"Feature","geometry":null,"properties":{}}'
  );
  expect(features.features[0].geometry.coordinates).toEqual([3, 4]);
  expect(features.rejected).toBe(1);
});

test('GeoJSON Lines validates decoded attributes before an overflow can be converted to null', async () => {
  const preview = await decode(
    'attributes.geojsonl',
    '{"type":"Feature","geometry":{"type":"Point","coordinates":[3,4]},"properties":{"height":1e400}}\n' +
      '{"type":"Feature","geometry":{"type":"Point","coordinates":[5,6]},"properties":{"height":4}}'
  );
  expect(preview.rejected).toBe(1);
  expect(preview.issues).toEqual(['Nonfinite property number in feature 1.']);
  expect(prepareImport('attributes.geojsonl', 'Places', preview, false)).toBeUndefined();
  expect(prepareImport('attributes.geojsonl', 'Places', preview, true)?.features).toEqual([
    {type: 'Feature', geometry: {type: 'Point', coordinates: [5, 6]}, properties: {height: 4}}
  ]);
});
