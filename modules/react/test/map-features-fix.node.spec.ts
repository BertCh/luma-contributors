// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {bufferFeatures} from '../src/map/buffer';
import {
  aggregateGrid,
  assignGridCell,
  countWithinDistance,
  exportMapFeatures,
  formatAttributeValue,
  joinPointCounts,
  joinPointStatistics,
  matchesAttributeQuery,
  measureFeature,
  type MapFeature,
  parseMapFeatures,
  readNumericAttribute,
  validateMapFeatures
} from '../src/map/features';
import {packMapPolygons} from '../src/map/polygons';
import {type Bounds, measureArea, measureDistance} from '../src/map/projection';
import {rankValues} from '../src/statistics/descriptive';
import {compileAttributeQuery} from '../src/workspace/attributes';
import {prepareImport, previewImport} from '../src/workspace/import-preview';
import {createLayer} from '../src/workspace/session';

function feature(geometry: MapFeature['geometry'], properties = {}): MapFeature {
  return {type: 'Feature', geometry, properties};
}

function point(longitude: number, latitude: number, properties = {}) {
  return feature({type: 'Point', coordinates: [longitude, latitude]}, properties);
}

function rectangle(west: number, east: number) {
  return feature({
    type: 'Polygon',
    coordinates: [
      [
        [west, 0],
        [east, 0],
        [east, 1],
        [west, 1],
        [west, 0]
      ]
    ]
  });
}

test('rejects buffers and imported planar join areas that cross the antimeridian', () => {
  for (const origin of [point(179.999, 60), point(0, 89.999)]) {
    expect(() => bufferFeatures([origin], 1000)).toThrow(
      /buffer for feature 1 crosses the antimeridian/
    );
  }
  const area = rectangle(179.99, -179.99);
  for (const origin of [point(0, 0.5), point(179.999, 0.5)]) {
    expect(() => joinPointCounts([area], [origin])).toThrow(/Area 1 crosses the antimeridian/);
  }
});

test('buffer uses actual coordinates even when host geometries supply stale or 3D bounds', () => {
  const geometry = {type: 'Point' as const, coordinates: [0, 0, 300]};
  const expected = bufferFeatures([feature(geometry)], 1000);
  for (const bbox of [[20, 10, 30, 15] as const, [0, 0, 300, 0, 0, 300] as const]) {
    const cached = {...geometry, bbox: [...bbox] as GeoJSON.BBox};
    expect(bufferFeatures([feature(cached)], 1000)).toEqual(expected);
    expect(cached.bbox).toEqual(bbox);
  }
});

test('integrates longitude-latitude edges independently of subdivision or contained holes', () => {
  const shell = [
    [0, 60],
    [10, 60],
    [10, 80],
    [0, 60]
  ];
  const split = [
    [0, 60],
    [10, 60],
    [10, 80],
    [5, 70],
    [0, 60]
  ];
  const hole = [
    [0.1, 60.01],
    [5, 69.98],
    [9.99, 79.96],
    [9.99, 60.01],
    [0.1, 60.01]
  ];
  // Integral in km² of sin(latitude) along the sloping edge minus the base at 60°.
  expect(measureArea(shell) / 1e6).toBeCloseTo(488130.9158737604, 6);
  expect(measureArea(split) / 1e6).toBeCloseTo(488130.9158737604, 6);
  expect(
    measureFeature(feature({type: 'Polygon', coordinates: [shell, hole]})).areaSquareMeters
  ).toBeGreaterThan(0);
});

test('formats arbitrary JSON attributes without coercing objects or evaluating toJSON', () => {
  const value = {toString: 0, names: ['Meadow', {code: '007'}]};
  expect(formatAttributeValue(value)).toBe('{"toString":0,"names":["Meadow",{"code":"007"}]}');
  expect(
    formatAttributeValue({
      ...value,
      toJSON() {
        throw new Error('Unexpected');
      }
    })
  ).toBe(formatAttributeValue(value));
  const settings = {wide: 'x'.repeat(20_000), entries: Array.from({length: 500}, () => ({}))};
  const result = formatAttributeValue(settings);
  expect(result.length).toBeLessThanOrEqual(2048);
  expect(result).toContain('…');
});

test('attribute search uses the full primitive string without matching display ellipses', () => {
  const value = 'a'.repeat(2300) + 'Needle';
  const display = formatAttributeValue(value);
  expect(display).toContain('…');
  expect(display).not.toContain('Needle');
  expect(matchesAttributeQuery(value, 'needle')).toBe(true);
  expect(matchesAttributeQuery(value, '…')).toBe(false);
  expect(matchesAttributeQuery({toString: 0, value: 'Needle'}, 'needle')).toBe(true);
});

test('rejects malformed CSV quoting while accepting multiline fields and bracketed headers', () => {
  for (const data of ['"bad"tail\n3,4,end', '"bad\n3,4,oops"tail\n5,6,ok']) {
    expect(() => parseMapFeatures('lon,lat,name\n1,2,' + data)).toThrow(/closing quote/);
  }
  expect(parseMapFeatures('[id],lon,lat,note\n007,1,2,"Line, ""A""\nNorth"')).toEqual([
    point(1, 2, {'[id]': '007', note: 'Line, "A"\nNorth'})
  ]);
});

test.each([
  ['closing quote', 'lon,lat,name\n1,2,"a\nb" \n3,4,end\n5,6,ok', /closing quote/],
  ['mixed endings', 'lon,lat,name\r\n1,2,"good"\n3,4,end\r\n5,6,ok', /record (?:line )?endings/]
])('rejects CSV with %s before import can swallow rows', (_name, text, error) => {
  expect(() => parseMapFeatures(text)).toThrow(error);
  const preview = previewImport(text);
  expect(preview.error).toMatch(error);
  expect(preview.features).toEqual([]);
  expect(prepareImport('points.csv', 'Points', preview, true, true)).toBeUndefined();
});

test('CSV newline checks ignore quoted line breaks and accept consistent record endings', () => {
  for (const ending of ['\r\n', '\r', '\n']) {
    const text = ['lon,lat,name', '1,2,"a\n""b"""', '3,4,end', '5,6,ok'].join(ending);
    expect(parseMapFeatures(text)).toEqual([
      point(1, 2, {name: 'a\n"b"'}),
      point(3, 4, {name: 'end'}),
      point(5, 6, {name: 'ok'})
    ]);
  }
});

test('diagnoses lossy numeric feature IDs and overflowing nested property values', () => {
  const geometry = '{"type":"Point","coordinates":[0,0]}';
  const document = (id: string, properties: string) =>
    `{"type":"Feature","geometry":${geometry},"id":${id},"properties":${properties}}`;
  expect(() => parseMapFeatures(document('9007199254740993', '{}'))).toThrow(/string identifier/);
  expect(() => parseMapFeatures(document('1', '{"items":[{"total":1e999}]}'))).toThrow(
    /Nonfinite property number in feature 1/
  );
  expect(parseMapFeatures(document('"9007199254740993"', '{}'))[0].id).toBe('9007199254740993');
});

test('compiled numeric filters and ranks skip unsafe integer strings without changing text rules', () => {
  const values = [
    '9007199254740992',
    '9007199254740993',
    '9007199254740991',
    ' 2.5 ',
    9007199254740992
  ];
  const features = values.map(value => point(0, 0, {value}));
  const layer = createLayer({name: 'Values', features}, 'precision');
  const above = compileAttributeQuery(layer, {
    match: 'all',
    rules: [{field: 'value', operator: 'above', value: 2}]
  });
  const text = compileAttributeQuery(layer, {
    match: 'all',
    rules: [{field: 'value', operator: 'equals', value: '9007199254740993'}]
  });
  expect(values.map((_, row) => above(row))).toEqual([false, false, true, true, true]);
  expect(values.map((_, row) => text(row))).toEqual([false, true, false, false, false]);
  expect([...rankValues(values.map(readNumericAttribute))]).toEqual([NaN, NaN, 2, 1, 3]);
  expect(readNumericAttribute('-9.007199254740993e15')).toBeNaN();
});

test('materialized GeoJSON validation collects row diagnostics without mutating decoded geometry', () => {
  const geometry = Object.freeze({type: 'Point' as const, coordinates: [0, 0], bbox: [4, 4, 5, 5]});
  const properties = {nested: ['literal', {value: 3}]};
  const messages: string[] = [];
  const decoded = {type: 'Feature', id: '007', geometry, properties};
  expect(
    validateMapFeatures([decoded, {...decoded, geometry: null}], message => messages.push(message))
  ).toEqual([{...point(0, 0, properties), id: '007'}]);
  expect(messages).toEqual([expect.stringContaining('feature 2')]);
  expect(geometry.bbox).toEqual([4, 4, 5, 5]);
});

test('CSV neutralizes formula headers, string cells and leading controls by default', () => {
  const values = {
    '=script': '=1+1',
    "'=script": '  @SUM(A1)',
    text: '\tdata',
    signed: '-27',
    numeric: -42
  };
  const features = [point(-1, 2, values)];
  expect(exportMapFeatures(features, 'csv')).toBe(
    "lon,lat,'=script,property.'=script,text,signed,numeric\n-1,2,'=1+1,'  @SUM(A1),'\tdata,'-27,-42"
  );
  expect(exportMapFeatures(features, 'csv', 'raw')).toBe(
    "lon,lat,=script,'=script,text,signed,numeric\n-1,2,=1+1,  @SUM(A1),\tdata,-27,-42"
  );
});

test('a sparse CSV over the dense cell limit fails before materializing its rows', () => {
  const features = Array.from(
    {length: 2_000},
    (_, index): MapFeature => ({
      type: 'Feature',
      get geometry(): never {
        throw new Error('CSV visited geometry before checking the cell limit.');
      },
      properties: {[`attribute-${index}`]: index}
    })
  );
  for (const mode of ['spreadsheet-safe', 'raw'] as const) {
    expect(() => exportMapFeatures(features, 'csv', mode)).toThrow(/4,000,000 cell limit/);
  }
});

test('packing diagnoses distinct polygon vertices that collapse together in float32', () => {
  expect(() => packMapPolygons([rectangle(149.99, 150), rectangle(150.000005, 150.01)])).toThrow(
    /Float32 coordinate collision in feature 2/
  );
  const adjacent = packMapPolygons([rectangle(149.99, 150), rectangle(150, 150.01)]);
  expect(adjacent.vertices).toBeInstanceOf(Float32Array);
  expect([...adjacent.featureOffsets]).toEqual([0, 1, 2]);
});

test('a repeated count-only join diagnoses stale derived fields even after exchange', () => {
  const [summary] = joinPointStatistics([rectangle(0, 1)], [point(0.5, 0.5, {value: 10})], 'value');
  const previous = parseMapFeatures(exportMapFeatures([summary], 'geojson'));
  expect(() => joinPointCounts(previous, [point(1.5, 0.5)])).toThrow(/summary field/);
  expect(previous[0].properties).toMatchObject({count: 1, mean: 10});
});

test('direct polygon joins enforce a cumulative candidate cap across overlapping areas', () => {
  const area = rectangle(0, 1);
  const points = [feature({type: 'MultiPoint', coordinates: Array(10_000).fill([0.5, 0.5])})];
  const areas = Array<MapFeature>(501).fill(area);
  expect(() => joinPointCounts(areas, points)).toThrow(/five million potential point matches/);
});

test('the occupied meter grid polygon contains the decimal point it counted', () => {
  const points = [point(18, 49)];
  const cells = aggregateGrid(points, 1000);
  expect(joinPointCounts(cells, points)[0].properties.count).toBe(1);
});

test('grid boundaries own exact edges and distinguish adjacent float64 positions', () => {
  const bounds: Bounds = [0, 10, 1, 10.4];
  const east = 0.58;
  const south = 10.3;
  const eastUlp = Number.EPSILON / 2;
  const southUlp = Number.EPSILON * 8;
  const atEdge = assignGridCell([east, south], bounds, 50, 4);
  expect(atEdge).toMatchObject({column: 29, row: 1});
  expect(atEdge.bounds[0]).toBe(east);
  expect(atEdge.bounds[3]).toBe(south);
  expect(assignGridCell(79, bounds, 50, 4)).toEqual(atEdge);
  expect(assignGridCell([east - eastUlp, south + southUlp], bounds, 50, 4)).toMatchObject({
    column: 28,
    row: 0
  });
  expect(assignGridCell([east + eastUlp, south - southUlp], bounds, 50, 4)).toEqual(atEdge);
  expect(assignGridCell([1, 10], bounds, 50, 4)).toMatchObject({column: 49, row: 3});
  expect(assignGridCell([10.1, 0.5], [10, 0, 10.4, 1], 4, 1).column).toBe(1);
});

test('great-circle counts include the exact radius, self and individual MultiPoint positions', () => {
  const origin = point(0, 0);
  const positions = feature({
    type: 'MultiPoint',
    coordinates: [
      [0.00893199910583217, 0.0008797251267183468],
      [0.01, 0],
      [1, 1]
    ]
  });
  expect(countWithinDistance([origin], [origin, positions], 1000)[0].properties.count).toBe(2);
  const boundary = point(1, 0);
  const meters = measureDistance([
    [0, 0],
    [1, 0]
  ]);
  expect(countWithinDistance([origin], [boundary], meters)[0].properties.count).toBe(1);
  expect(countWithinDistance([origin], [boundary], meters - 1e-8)[0].properties.count).toBe(0);
  expect(
    countWithinDistance([point(179.999, 60)], [point(-179.999, 60), origin], 1000)[0].properties
      .count
  ).toBe(1);
  const overlapping = feature({
    type: 'MultiPoint',
    coordinates: [
      [0, 0],
      [0.001, 0]
    ]
  });
  expect(countWithinDistance([overlapping], [overlapping], 1000)[0].properties.count).toBe(2);
});
