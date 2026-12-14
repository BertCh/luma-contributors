// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {parseMapFeatures} from '../src/map/features';
import {prepareImport, previewImport} from '../src/workspace/import-preview';

test('import maps arbitrary coordinate names without changing quoted values or identifiers', () => {
  const input = '\uFEFF"code,,,number";north;east;name\r\n007;42;-71;"Park; ""A""\r\nNorth"\r\n';
  const initial = previewImport(input);
  expect(initial.delimiter).toBe(';');
  expect(initial.table?.columns).toEqual(['code,,,number', 'north', 'east', 'name']);
  expect(initial.error).toMatch(/longitude and latitude/);
  expect(prepareImport('data.csv', 'Sites', initial, true)).toBeUndefined();
  const duplicate = previewImport({...initial.table!, longitude: 'east', latitude: 'east'}, ';');
  expect(duplicate.error).toMatch(/separate/);
  const mapped = previewImport({...initial.table!, longitude: 'east', latitude: 'north'}, ';');
  expect(mapped.rejected).toBe(0);
  expect(prepareImport('data.csv', ' Sites ', mapped, false)).toEqual({
    name: 'Sites',
    source: 'Local file · data.csv · east / north',
    features: [
      {
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [-71, 42]},
        properties: {'code,,,number': '007', name: 'Park; "A"\r\nNorth'}
      }
    ]
  });
});

test.each([
  ',',
  '\t',
  '|',
  ';'
])('import detects %j and supports deliberate overrides', delimiter => {
  const input =
    ['Lng', 'LAT', 'station'].join(delimiter) + '\n' + ['1.5e2', '-90', '0003'].join(delimiter);
  const preview = previewImport(input);
  expect(preview.delimiter).toBe(delimiter);
  expect(preview.features).toEqual(parseMapFeatures('lon,lat,station\n150,-90,0003'));
  expect(previewImport(input, delimiter === ',' ? ';' : ',').error).toBeTruthy();
});

test('invalid CSV records require explicit consent, keeping counts and bounded diagnostics', () => {
  const text = 'lon,lat,id\n1,2,0001\n,4,2\n1,91,3\n1,2\n0x10,8,5\n181,9,6\n1,Infinity,7';
  const preview = previewImport(text);
  expect(preview.rejected).toBe(6);
  expect(preview.issues).toHaveLength(4);
  expect(preview.issues[0]).toMatch(/Missing .*row 3/);
  expect(preview.issues[1]).toMatch(/Invalid .*row 4/);
  expect(preview.issues[2]).toMatch(/row 5.*Expected 3, found 2/);
  expect(prepareImport('sites.csv', 'Sites', preview, false)).toBeUndefined();
  expect(prepareImport('sites.csv', '  ', preview, true)).toBeUndefined();
  const accepted = prepareImport('sites.csv', 'Sites', preview, true);
  expect(accepted?.source).toMatch(/6 skipped/);
  expect(accepted?.features).toEqual(parseMapFeatures('lon,lat,id\n1,2,0001'));
  expect(() => parseMapFeatures(text)).toThrow(/row 3/);
});

test('malformed CSV quotes block import instead of swallowing a subsequent valid record', () => {
  const malformed = 'lon,lat,name\n1,2,"bad"tail\n3,4,end';
  const preview = previewImport(malformed);
  expect(preview.error).toMatch(/closing quote/);
  expect(preview.rejected).toBe(0);
  expect(preview.features).toEqual([]);
  expect(prepareImport('sites.csv', 'Sites', preview, true)).toBeUndefined();
});

test('CSV rejects mixed record line endings but preserves different line endings inside a field', () => {
  const malformed = previewImport('lon,lat,name\r\n1,2,"bad"\n3,4,end');
  expect(malformed.error).toMatch(/mixed record endings/i);
  expect(malformed.features).toEqual([]);
  expect(prepareImport('mixed.csv', 'Mixed', malformed, true)).toBeUndefined();

  const valid = previewImport('lon,lat,name\r\n1,2,"first\nsecond"\r\n3,4,end');
  expect(valid.error).toBeUndefined();
  expect(valid.features.map(feature => feature.properties['name'])).toEqual([
    'first\nsecond',
    'end'
  ]);
});

test('CSV can start with a bracketed column name', () => {
  const preview = previewImport('[id],lon,lat\n007,1,2');
  expect(preview.error).toBeUndefined();
  expect(preview.table?.columns).toEqual(['[id]', 'lon', 'lat']);
  expect(prepareImport('bracketed.csv', 'Places', preview, false)?.features).toEqual([
    {type: 'Feature', geometry: {type: 'Point', coordinates: [1, 2]}, properties: {'[id]': '007'}}
  ]);
});

test('skip does not bypass empty files, invalid headers or missing coordinates', () => {
  for (const input of [
    '',
    'lon,lat,name\n1,2,"open',
    'lon,lat,lat\n1,2,3',
    '\tlon\tlat\nid\t1\t2',
    'lon,lat\n181,-90',
    'lon,lat',
    '{}',
    '{"type":"FeatureCollection","features":[]}'
  ]) {
    const preview = previewImport(input);
    expect(preview.error).toBeTruthy();
    expect(prepareImport('file', 'Layer', preview, true)).toBeUndefined();
  }
});

test('GeoJSON collections keep valid features only after explicit consent, preserving strict parsing', () => {
  const point = {
    type: 'Feature',
    geometry: {type: 'Point', coordinates: [1, 2]},
    id: '008',
    properties: {name: 'Lake'}
  };
  const input = JSON.stringify({
    type: 'FeatureCollection',
    features: [point, {...point, geometry: null}, {...point, properties: 'invalid'}]
  });
  expect(() => parseMapFeatures(input)).toThrow(/feature 2/);
  const preview = previewImport(input);
  expect(preview.rejected).toBe(2);
  expect(preview.issues[1]).toMatch(/feature 3/);
  expect(prepareImport('lake.geojson', 'Lake', preview, false)).toBeUndefined();
  expect(prepareImport('lake.geojson', 'Lake', preview, true)?.features).toEqual([point]);
  expect(previewImport(JSON.stringify(point)).features).toEqual([point]);
});

test('GeoJSON reports unnamed fields and keeps their values available in the imported data', () => {
  const feature = {
    type: 'Feature',
    geometry: {type: 'Point', coordinates: [1, 2]},
    properties: {'': 17, height: 3}
  };
  const preview = previewImport(JSON.stringify(feature));
  expect(preview.hasUnnamedFields).toBe(true);
  expect(preview.rejected).toBe(0);
  expect(prepareImport('property.geojson', 'Places', preview, false)?.features).toEqual([feature]);
});
