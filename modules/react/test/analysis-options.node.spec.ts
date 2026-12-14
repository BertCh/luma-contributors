// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {parseMapFeatures} from '../src/map';
import {createMapLayer, type MapLayer, type MapOperation, runMapAnalysis} from '../src/workspace';
import {getAnalysisInput, getAnalysisOptions} from '../src/workspace/analysis-options';

const sites = createMapLayer(
  {
    name: 'Sites',
    features: parseMapFeatures('lon,lat,rain,wind,snow\n0,0,1,3,\n1,1,1,,\n2,2,2,4,5')
  },
  'sites'
);
const areas = createMapLayer(
  {
    name: 'Area',
    features: [
      {
        type: 'Feature',
        geometry: {
          type: 'Polygon',
          coordinates: [
            [
              [-1, -1],
              [3, -1],
              [3, 3],
              [-1, 3],
              [-1, -1]
            ]
          ]
        },
        properties: {}
      }
    ]
  },
  'areas'
);

function choices(layer: MapLayer, rows: number[], layers = [layer]) {
  const options = getAnalysisOptions(layer, layers, getAnalysisInput(layer, rows));
  return (type: MapOperation['type']) => options.find(option => option.type === type)!;
}

test('field choices follow finite filtered rows, variation and existing output fields', async () => {
  const all = choices(sites, [0, 1, 2]);
  expect(all('standardize').fields.map(field => field.key)).toEqual(['rain', 'wind']);
  expect(all('suitability').reason).toBeUndefined();
  const subset = choices(sites, [1, 0]);
  expect(subset('rank').fields).toEqual([
    {key: 'rain', count: 2, varies: false},
    {key: 'wind', count: 1, varies: false}
  ]);
  expect(subset('lag').fields.map(field => field.key)).toEqual(['rain']);
  expect(subset('standardize').reason).toBeTruthy();
  expect(subset('suitability').reason).toBeTruthy();
  const ranked = createMapLayer(
    await runMapAnalysis(sites, {type: 'rank', field: 'rain'}),
    'ranked'
  );
  expect(choices(ranked, [0, 1, 2])('rank').fields.map(field => field.key)).not.toContain('rain');
  expect(
    getAnalysisOptions(sites, [sites, areas], getAnalysisInput(sites, [])).every(
      option => option.reason
    )
  ).toBe(true);
});

test('use the active subset for same-layer searches and all features of other layers', async () => {
  const single = choices(sites, [0]);
  expect(single('nearest').reason).toBeTruthy();
  expect(single('join').reason).toMatch(/polygon/);
  expect(single('lag').reason).toBeTruthy();
  const stack = [areas, sites];
  expect(choices(sites, [0, 1], stack)('nearest').targets).toEqual([sites, areas]);
  expect(choices(sites, [0], stack)('nearest').targets).toEqual([areas]);
  expect(choices(areas, [0], stack)('join').targets).toEqual([sites]);
  const nearest = createMapLayer(
    await runMapAnalysis(sites, {type: 'nearest', target: sites}),
    'nearest'
  );
  expect(choices(nearest, [0, 1])('nearest').reason).toMatch(/nearestIndex/);
});

test('a filtered mixed layer uses the same geometry for discovery and execution', async () => {
  const mixed = createMapLayer(
    {
      name: 'Mixed',
      features: [
        ...areas.features,
        ...sites.features,
        {
          type: 'Feature',
          geometry: {
            type: 'LineString',
            coordinates: [
              [0, 0],
              [1, 1]
            ]
          },
          properties: {}
        }
      ]
    },
    'mixed'
  );
  const stack = [sites, areas, mixed];
  const points = choices(mixed, [3, 1], stack);
  expect(points('grid').reason).toBeUndefined();
  expect(points('measure').reason).toBeTruthy();
  expect(points('join').targets).toEqual([areas]);
  const joined = await runMapAnalysis(mixed, {type: 'join', target: areas, field: 'rain'}, [3, 1]);
  expect(joined.features[0].properties).toMatchObject({count: 2, sum: 3});
  expect(choices(mixed, [0], stack)('join').targets).toEqual([sites]);
  expect((await runMapAnalysis(mixed, {type: 'measure'}, [0])).style?.field).toBe(
    'areaSquareMeters'
  );
  expect(choices(mixed, [0, 1], stack)('join').reason).toBeTruthy();
  const lines = choices(mixed, [4], stack);
  expect(lines('join').reason).toBeTruthy();
  expect(lines('measure').label).toBe('Measure length');
  expect(lines('grid').reason).toBeTruthy();
  expect(lines('rank').reason).toBeTruthy();
});

test('join defaults prefer potential matches, retain zero-count options and allow boundary points', () => {
  const places = createMapLayer(
    {
      name: 'Places',
      features: parseMapFeatures('lon,lat,name\n10,12,Remote\n3,3,Boundary')
    },
    'places'
  );
  const distant = createMapLayer(
    {
      name: 'Other area',
      features: [
        {
          type: 'Feature',
          geometry: {
            type: 'Polygon',
            coordinates: [
              [
                [9, 11],
                [11, 11],
                [11, 13],
                [9, 13],
                [9, 11]
              ]
            ]
          },
          properties: {}
        }
      ]
    },
    'other'
  );
  const layers = [places, distant, areas];
  const boundary = choices(places, [1], layers)('join');
  expect(boundary.targets).toEqual([areas, distant]);
  expect(boundary.disjoint).toEqual(new Set(['other']));
  expect(choices(places, [0], layers)('join').disjoint).toEqual(new Set(['areas']));
  expect(choices(places, [0, 1], layers)('join').disjoint?.size).toBe(0);
});
