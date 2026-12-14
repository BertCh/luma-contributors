// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {bufferFeatures} from '../src/map/buffer';
import {
  aggregateGrid,
  exportMapFeatures,
  getFeatureBounds,
  getFeatureCenter,
  joinPointCounts,
  joinPointStatistics,
  measureFeature,
  type MapFeature,
  parseMapFeatures
} from '../src/map/features';
import {measureArea, measureDistance} from '../src/map/projection';

function feature(geometry: MapFeature['geometry']): MapFeature {
  return {type: 'Feature', geometry, properties: {}};
}

const outline = [
  [0, 0],
  [4, 0],
  [4, 4],
  [0, 4],
  [0, 0]
];
const hole = [
  [1, 1],
  [1, 2],
  [2, 2],
  [2, 1],
  [1, 1]
];
const island = [
  [8, 1],
  [9, 1],
  [9, 2],
  [8, 1]
];
const polygon = feature({type: 'Polygon', coordinates: [outline, hole]});
const multipart = feature({type: 'MultiPolygon', coordinates: [[outline, hole], [island]]});
const line = feature({
  type: 'LineString',
  coordinates: [
    [-2, 3],
    [0, 5]
  ]
});
const point = feature({type: 'Point', coordinates: [-73.98, 40.75, 12]});

test('GeoJSON preserves all six geometry types, ids, elevation and structured properties', () => {
  const features = [
    {...point, id: 0, properties: {details: {label: 'A'}}},
    line,
    polygon,
    feature({
      type: 'MultiPoint',
      coordinates: [
        [0, 1],
        [1, 0]
      ]
    }),
    feature({type: 'MultiLineString', coordinates: [outline, island]}),
    multipart
  ];
  const text = exportMapFeatures(features, 'geojson');
  expect(JSON.parse(text)).toEqual({type: 'FeatureCollection', features});
  expect(parseMapFeatures(text)).toEqual(features);
  expect(parseMapFeatures(JSON.stringify({...point, properties: null}))).toEqual([point]);
  expect(getFeatureBounds(features)).toEqual([-73.98, 0, 9, 40.75]);
  expect(getFeatureCenter(multipart)).toEqual([4.5, 2]);
  expect(getFeatureCenter(line)).toEqual([-1, 4]);
  expect(() => getFeatureBounds([])).toThrow(/coordinates/);
});

test('CSV handles mixed-case headers, escaped quotes, embedded newlines and string identifiers', () => {
  const text =
    '\uFEFFLatitude,code, Longitude ,name\r\n40.75,007,-73.98,"Park, ""A""\r\nNorth"\r\n';
  const features = parseMapFeatures(text);
  expect(features).toEqual([
    {
      type: 'Feature',
      geometry: {type: 'Point', coordinates: [-73.98, 40.75]},
      properties: {code: '007', name: 'Park, "A"\r\nNorth'}
    }
  ]);
  expect(parseMapFeatures(exportMapFeatures(features, 'csv'))).toEqual(features);
  expect(() => parseMapFeatures('lon,lat,name\n1,2,"open\n3,4,lost')).toThrow(/quote/);
});

test('CSV uses geometry centers and combines attributes without overwriting coordinate names', () => {
  const csv = exportMapFeatures(
    [
      {...line, properties: {lon: 'old'}},
      {...polygon, properties: {count: 3}}
    ],
    'csv'
  );
  expect(csv).toBe('lon,lat,property.lon,count\n-1,4,old,\n2,2,,3');
  expect(parseMapFeatures(csv).map(getFeatureCenter)).toEqual([
    [-1, 4],
    [2, 2]
  ]);
});

test('rejects malformed geometry and invalid coordinates without silently dropping rows', () => {
  for (const geometry of [
    null,
    {type: 'GeometryCollection', geometries: []},
    {type: 'Point', coordinates: ['1', 2]},
    {type: 'Point', coordinates: [181, 0]},
    {type: 'MultiPoint', coordinates: [[1, -91]]},
    {type: 'LineString', coordinates: [[0, 0]]},
    {type: 'MultiLineString', coordinates: [[]]},
    {type: 'Polygon', coordinates: [outline.slice(0, 4)]},
    {type: 'MultiPolygon', coordinates: [[outline, []]]}
  ]) {
    const features = [point, {...line, geometry}];
    expect(() => parseMapFeatures(JSON.stringify({type: 'FeatureCollection', features}))).toThrow(
      /feature 2/
    );
  }
  for (const text of ['', '{}', 'x,y\n1,2', 'lon,lat,lat\n1,2,3', 'lon,lat\n1,2,3']) {
    expect(() => parseMapFeatures(text)).toThrow();
  }
  for (const row of [' ,1', '0,', '181,1', '0,-91', '0x10,2', 'Infinity,0']) {
    expect(() => parseMapFeatures(`lon,lat\n0,0\n${row}`)).toThrow(/row 3/);
  }
});

test('joins include boundaries and separate islands, exclude holes and preserve unmatched areas', () => {
  const points = [
    feature({
      type: 'MultiPoint',
      coordinates: [
        [0, 2],
        [1.5, 1.5],
        [8.75, 1.25]
      ]
    }),
    ...parseMapFeatures('lon,lat\n3,3\n6,1')
  ];
  const area = {...polygon, id: 'park', properties: {name: 'Park', count: -1}};
  const joined = joinPointCounts([area, multipart], points);
  expect(joined[0]).toEqual({...area, properties: {name: 'Park', count: 2}});
  expect(joined[1].properties).toEqual({count: 3});
  expect(area.properties.count).toBe(-1);
  expect(joinPointCounts([polygon], [point])[0].properties).toEqual({count: 0});
  expect(joinPointCounts([polygon], [])[0].properties).toEqual({count: 0});
  const stale = {...polygon, geometry: {...polygon.geometry, bbox: [10, 10, 12, 12]}};
  expect(joinPointCounts(parseMapFeatures(JSON.stringify(stale)), points)[0].properties).toEqual({
    count: 2
  });
  expect(() => joinPointCounts([line], points)).toThrow(/Polygon/);
});

test('point statistics separate missing values from zero and weight each position once', () => {
  const area: MapFeature = {
    ...polygon,
    id: 'a',
    geometry: {...polygon.geometry, bbox: [10, 10, 12, 12]},
    properties: {name: 'Park', sum: -1}
  };
  const observations = [
    ...parseMapFeatures('lon,lat,value\n1,1,0\n3,2,-2.5e1\n3,2,\n0,2,bad\n1.5,1.5,90\n9,1,5'),
    {
      ...feature({
        type: 'MultiPoint',
        coordinates: [
          [3, 2],
          [4, 1],
          [8, 1]
        ]
      }),
      properties: {value: 10}
    }
  ];
  const joined = joinPointStatistics([area, multipart], observations, 'value');
  expect(joined[0]).toEqual({
    ...area,
    properties: {name: 'Park', count: 6, validCount: 4, sum: -5, mean: -1.25, min: -25, max: 10}
  });
  expect(joined[1].properties).toEqual({
    count: 8,
    validCount: 6,
    sum: 10,
    mean: 10 / 6,
    min: -25,
    max: 10
  });
  expect(area.properties['sum']).toBe(-1);
  expect(() => joinPointCounts([area], observations)).toThrow(/"sum" summary field/);
  expect(area.properties.sum).toBe(-1);
});

test('unmatched or nonnumeric samples produce null statistics without losing areas', () => {
  const empty = {validCount: 0, sum: null, mean: null, min: null, max: null};
  const samples = [null, false, [], Infinity, NaN, ' ', '0x10', '1e999'].map(value => ({
    ...feature({type: 'Point', coordinates: [3, 3]}),
    properties: {value}
  }));
  expect(joinPointStatistics([polygon], samples, 'value')[0].properties).toEqual({
    count: samples.length,
    ...empty
  });
  expect(joinPointStatistics([polygon], [], 'value')[0].properties).toEqual({count: 0, ...empty});
  expect(() => joinPointStatistics([polygon], [line], 'value')).toThrow(/Point/);
  expect(() => joinPointStatistics([line], [], 'value')).toThrow(/Polygon/);
  expect(() => joinPointStatistics([polygon], [], ' ')).toThrow(/field/);
});

test('signed observations retain small contributions and reject overflowing totals', () => {
  const pointsWithValues = (values: number[]) =>
    values.map(value => ({
      ...feature({type: 'Point', coordinates: [3, 3]}),
      properties: {value}
    }));
  const samples = pointsWithValues([1e20, 1, -1e20]);
  expect(joinPointStatistics([polygon], samples, 'value')[0].properties).toMatchObject({
    validCount: 3,
    sum: 1
  });
  const overflow = pointsWithValues([1e308, 1e308]);
  expect(() => joinPointStatistics([polygon], overflow, 'value')).toThrow(RangeError);
});

test('spherical measures skip gaps, ignore elevation and subtract holes regardless of winding', () => {
  expect(measureFeature(point)).toEqual({lengthMeters: null, areaSquareMeters: null});
  const routes = feature({
    type: 'MultiLineString',
    coordinates: [
      [
        [179.5, 0, 400],
        [-179.5, 0, 0]
      ],
      [
        [0, 0],
        [0, 1]
      ]
    ]
  });
  expect(measureFeature(routes).lengthMeters).toBeCloseTo(222390.16, 1);
  expect(measureFeature(routes).areaSquareMeters).toBeNull();
  const reversed = feature({type: 'Polygon', coordinates: [outline, [...hole].reverse()]});
  expect(measureFeature(reversed).lengthMeters).toBeCloseTo(
    measureFeature(polygon).lengthMeters!,
    6
  );
  expect(measureFeature(reversed).areaSquareMeters).toBe(measureFeature(polygon).areaSquareMeters);
  expect(measureFeature(multipart)).toEqual({
    lengthMeters: measureDistance(outline) + measureDistance(hole) + measureDistance(island),
    areaSquareMeters: measureArea(outline) - measureArea(hole) + measureArea(island)
  });
});

test('spherical area handles the dateline, exact half turns, polar caps and full-width grids', () => {
  const radius = 6371008.8;
  const band = [
    [179, 0],
    [-179, 0],
    [-179, 1],
    [179, 1]
  ];
  expect(measureArea(band) / 1e6).toBeCloseTo(24727.4, 1);
  const hemisphere = [
    [0, -90],
    [180, -90],
    [180, 90],
    [0, 90]
  ];
  expect(measureArea(hemisphere) / radius ** 2).toBeCloseTo(2 * Math.PI, 10);
  const cap = [
    [-180, 80],
    [-90, 80],
    [0, 80],
    [90, 80],
    [180, 80]
  ];
  expect(measureArea(cap) / radius ** 2).toBeCloseTo(
    2 * Math.PI * (1 - Math.sin((80 * Math.PI) / 180)),
    10
  );
  const globe = aggregateGrid([point], 50000000);
  expect(measureFeature(globe[0]).areaSquareMeters! / radius ** 2).toBeCloseTo(4 * Math.PI, 10);
});

test('grid counts every point once and uses approximately meter-sized widths at high latitude', () => {
  const points = [
    feature({
      type: 'MultiPoint',
      coordinates: [
        [1, 60],
        [1, 60],
        [1.1, 60]
      ]
    }),
    ...parseMapFeatures('lon,lat\n180,90\n-180,-90')
  ];
  const cells = aggregateGrid(points, 1000);
  expect(cells.map(cell => cell.properties['count'])).toEqual([2, 1, 1, 1]);
  const [west, south, east, north] = getFeatureBounds([cells[0]]);
  expect((east - west) * 111195 * 0.5).toBeCloseTo(1000, 0);
  expect((north - south) * 111195).toBeCloseTo(1000, 0);
  expect(getFeatureBounds(cells)).toEqual([-180, -90, 180, 90]);
  expect(parseMapFeatures(exportMapFeatures(cells, 'geojson'))).toEqual(cells);
  expect(aggregateGrid([], 1000)).toEqual([]);
  expect(() => aggregateGrid([line], 1000)).toThrow(/Point/);
});

test('buffers actual points, lines and polygons in meters and retains ids and attributes', () => {
  const source = {...point, id: 'station', properties: {name: 'Central'}};
  const buffers = bufferFeatures([source, line, polygon], 1000);
  expect(buffers.map(result => result.geometry.type)).toEqual(['Polygon', 'Polygon', 'Polygon']);
  expect(buffers[0]).toMatchObject({id: source.id, properties: source.properties});
  expect(getFeatureBounds([buffers[0]])[3]).toBeCloseTo(40.75899, 5);
  expect(getFeatureBounds([buffers[1]])[0]).toBeLessThan(-2);
  expect(getFeatureBounds([buffers[2]])[2]).toBeGreaterThan(4);
  expect(source.geometry.type).toBe('Point');
  for (const meters of [0, -1, NaN, Infinity]) {
    expect(() => bufferFeatures([point], meters)).toThrow(/positive/);
    expect(() => aggregateGrid([point], meters)).toThrow(/positive/);
  }
});
