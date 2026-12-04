// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {GeoArrowBuilder} from '@math.gl/core/arrow';
import keplerPackage from '../package.json';
import {
  makeGeoArrowColumnFromCatalogGeometries,
  readGeoArrowMultiPoint
} from '../src/analysis/catalog-geoarrow';
import {
  getCatalogFloat32CoordinateDiagnostic,
  getFeatureIdentity,
  parseCatalogFeatureCollection
} from '../src/analysis/catalog-geojson';
import {runGeometryMeasures} from '../src/analysis/catalog-geometry';
import {
  packCatalogLines,
  packCatalogPoints,
  packCatalogPolygons
} from '../src/analysis/catalog-gpu-pack';
import {INGRESS_FEATURES, INGRESS_MEASURES} from './keplergeo-ingress-reference';

test('declares its loaders.gl runtime dependencies and packs a bare point through the public adapter', () => {
  expect(keplerPackage.dependencies).toMatchObject({
    '@loaders.gl/core': '~5.0.3',
    '@loaders.gl/tables': '~5.0.3'
  });

  const {features} = parseCatalogFeatureCollection('{"type":"Point","coordinates":[7,2]}');
  const packed = packCatalogPoints(features);
  expect(Array.from(packed.positions)).toEqual([7, 2]);
  expect(Array.from(packed.featureOffsets)).toEqual([0, 1]);
});

test('loads collections in source order and keeps feature IDs, properties and raw XYZ', () => {
  const collection = parseCatalogFeatureCollection(JSON.stringify(INGRESS_FEATURES));
  expect(collection).toEqual(INGRESS_FEATURES);
  expect(collection.features.map(getFeatureIdentity)).toEqual(INGRESS_MEASURES.source_id);
  const {columns} = runGeometryMeasures(collection, 'planar').tables[0];
  for (const [name, expected] of Object.entries(INGRESS_MEASURES)) {
    expect(columns[name], name).toEqual(expected);
  }
});

test('keeps bare geometries, single features and an empty FeatureCollection synchronous', () => {
  const geometry = {type: 'Point', coordinates: [1.25, -2.5, 8], bbox: [1.25, -2.5, 1.25, -2.5]};
  expect(parseCatalogFeatureCollection(` \n${JSON.stringify(geometry)}\t`)).toEqual({
    type: 'FeatureCollection',
    features: [{geometry, properties: {}}]
  });
  const feature = {type: 'Feature', id: 0, properties: null, geometry: null};
  expect(parseCatalogFeatureCollection(JSON.stringify(feature))).toEqual({
    type: 'FeatureCollection',
    features: [feature]
  });
  expect(parseCatalogFeatureCollection('{"type":"FeatureCollection","features":[]}')).toEqual({
    type: 'FeatureCollection',
    features: []
  });
});

test('retains syntax errors and raw coordinate diagnostics at the catalog boundary', () => {
  for (const text of ['', '{', '{"type":"Point"},{"type":"Point"}', '{"type":"Point"},']) {
    expect(() => parseCatalogFeatureCollection(text), text).toThrow(SyntaxError);
  }
  expect(() => parseCatalogFeatureCollection('{"features":[]}')).toThrow('Invalid GeoJSON');
  expect(() => parseCatalogFeatureCollection('[{"type":"Point"}]')).toThrow('Invalid GeoJSON');

  const [overflow] = parseCatalogFeatureCollection(
    '{"type":"Point","coordinates":[-0,1e400]}'
  ).features;
  expect(overflow.geometry?.coordinates).toEqual([-0, Infinity]);
  expect(getCatalogFloat32CoordinateDiagnostic(overflow.geometry)).toBe('non-finite-coordinate');
  const [malformed] = parseCatalogFeatureCollection(
    '{"type":"Point","coordinates":[0,"bad"]}'
  ).features;
  expect(() => getCatalogFloat32CoordinateDiagnostic(malformed.geometry)).toThrow(
    'geometry-input: input coordinates require numeric XY positions before projection and float32 conversion'
  );
});

test('packs the decoded polygon, line and point hierarchies in source order', () => {
  const {features} = parseCatalogFeatureCollection(JSON.stringify(INGRESS_FEATURES));
  const polygons = packCatalogPolygons(features, {closing: 'keep'});
  expect(polygons.sourceIndices).toEqual([0, 4]);
  expect(Array.from(polygons.featureOffsets)).toEqual([0, 2, 3]);
  expect(Array.from(polygons.polygonOffsets)).toEqual([0, 2, 3, 4]);
  expect(Array.from(polygons.ringOffsets)).toEqual([0, 5, 10, 14, 18]);
  expect(Array.from(polygons.positions)).toEqual([
    0, 0, 8, 0, 8, 6, 0, 6, 0, 0, 2, 2, 2, 4, 4, 4, 4, 2, 2, 2, 10, 0, 14, 0, 10, 3, 10, 0, -3, 0,
    0, 0, 0, 4, -3, 0
  ]);

  const lines = packCatalogLines(features);
  expect(lines.sourceIndices).toEqual([2]);
  expect(lines.lineSourceIndices).toEqual([2, 2]);
  expect(lines.linePartIndices).toEqual([0, 1]);
  expect(Array.from(lines.featureOffsets)).toEqual([0, 2]);
  expect(Array.from(lines.lineOffsets)).toEqual([0, 2, 5]);
  expect(Array.from(lines.positions)).toEqual([-3, 0, 0, 4, 10, 10, 10, 12, 7, 12]);

  const points = packCatalogPoints(features);
  expect(points.sourceIndices).toEqual([5]);
  expect(Array.from(points.featureOffsets)).toEqual([0, 2]);
  expect(Array.from(points.positions)).toEqual([-3, 0, 5, -2]);
});

test('keeps null and empty rows across Arrow chunks and skips empty point members', () => {
  const first = makeGeoArrowColumnFromCatalogGeometries(
    [
      {type: 'MultiPoint', coordinates: [[], [10, 20], []]},
      {type: 'MultiPoint', coordinates: [[100, 200]]}
    ],
    'geoarrow.multipoint'
  );
  const second = makeGeoArrowColumnFromCatalogGeometries(
    [
      {type: 'MultiPoint', coordinates: []},
      {type: 'MultiPoint', coordinates: [[30, 40]]}
    ],
    'geoarrow.multipoint'
  );
  // The null row physically owns a coordinate. Its validity bit must take precedence over offsets.
  const firstChunk = {...first.chunks[0], validity: {values: Uint8Array.of(0b01)}};
  const packed = readGeoArrowMultiPoint({...first, chunks: [firstChunk, ...second.chunks]});
  expect(Array.from(packed.featureOffsets)).toEqual([0, 1, 1, 1, 2]);
  expect(Array.from(packed.positions)).toEqual([10, 20, 30, 40]);
});

test('packs separate X and Y buffers and checks the declared coordinateLayout', () => {
  const column = GeoArrowBuilder.build(
    [
      {
        type: 'MultiPoint',
        coordinates: [
          [1, 2.5],
          [3, -4]
        ]
      }
    ],
    {
      encoding: 'geoarrow.multipoint',
      dimension: 'xy',
      coordinateType: 'float64',
      coordinateLayout: 'separated',
      offsetType: 'int32'
    }
  );
  const packed = readGeoArrowMultiPoint(column);
  expect(Array.from(packed.featureOffsets)).toEqual([0, 2]);
  expect(Array.from(packed.positions)).toEqual([1, 2.5, 3, -4]);
  expect(() => readGeoArrowMultiPoint({...column, coordinateLayout: 'interleaved'})).toThrow(
    'catalog-geoarrow.multipoint coordinateLayout must match the Arrow physical type'
  );
});

test('refuses an XYZ second chunk under an XY MultiPoint descriptor', () => {
  const first = makeGeoArrowColumnFromCatalogGeometries(
    [{type: 'MultiPoint', coordinates: [[1, 2]]}],
    'geoarrow.multipoint'
  );
  const second = GeoArrowBuilder.build(
    [
      {
        type: 'MultiPoint',
        coordinates: [
          [10, 20, 30],
          [40, 50, 60]
        ]
      }
    ],
    {
      encoding: 'geoarrow.multipoint',
      dimension: 'xyz',
      coordinateLayout: 'interleaved',
      coordinateType: 'float32',
      offsetType: 'int32'
    }
  );
  expect(() =>
    readGeoArrowMultiPoint({...first, chunks: [...first.chunks, ...second.chunks]})
  ).toThrow('catalog-geoarrow.multipoint geometry chunk 1 must use physical XY coordinates');
});

test.each([
  {coordinates: [[0.1, 0]], diagnostic: 'positions lose float64 precision at (0.1, 0)'},
  {
    coordinates: [
      [0.1, 0],
      [Number.NaN, 1]
    ],
    diagnostic: 'positions lose float64 precision at (0.1, 0)'
  },
  {
    coordinates: [
      [Number.NaN, 1],
      [0.1, 0]
    ],
    diagnostic: 'positions must be finite'
  }
])('reports the first coordinate failure in source order ($diagnostic)', ({
  coordinates,
  diagnostic
}) => {
  const column = GeoArrowBuilder.build([{type: 'MultiPoint', coordinates}], {
    encoding: 'geoarrow.multipoint',
    dimension: 'xy',
    coordinateLayout: 'interleaved',
    coordinateType: 'float64',
    offsetType: 'int32'
  });
  expect(() => readGeoArrowMultiPoint(column)).toThrow(diagnostic);
});
