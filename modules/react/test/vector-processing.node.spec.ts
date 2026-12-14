// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {test, expect} from 'vitest';
import {parseMapFeatures, type MapFeature, getFeatureBounds} from '../src/map/features';
import {createLayer, getInputKind, type MapLayer, type MapDataset} from '../src/workspace/session';
import {getToolDefaults, getToolIssue} from '../src/workspace/processing/parameters';
import {vectorTools} from '../src/workspace/processing/vector';
import type {ToolValues} from '../src/workspace/processing/types';

function polygon(west: number, east: number, value = 10): MapFeature {
  return {
    type: 'Feature',
    geometry: {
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
    },
    properties: {value, region: 'shared'}
  };
}

function layer(name: string, features: readonly MapFeature[]) {
  return createLayer({name, features}, name);
}

const sites = layer(
  'sites',
  parseMapFeatures('lon,lat,value,score\n0,0,1,1\n1,1,3,2\n2,0,10,4\n1,0,,5')
);
const zones = layer('zones', [polygon(0, 1), polygon(1, 2, 30)]);
const study = layer('study', [polygon(0, 2, 40)]);
const density = layer('density', [polygon(0, 1, 1), polygon(1, 2, 3)]);

async function execute(
  id: string,
  source: MapLayer,
  values: ToolValues = {},
  rows = source.features.map((_, row) => row),
  targets: MapLayer[] = [],
  signal = new AbortController().signal
) {
  const tool = vectorTools.find(item => item.id === id)!;
  const input = {
    layer: source,
    layers: [source, ...targets],
    rows,
    kind: getInputKind(source, rows)
  };
  const parameters = {...getToolDefaults(tool, input), ...values};
  const issue = getToolIssue(tool, input, parameters);
  if (issue) throw new Error(issue);
  const result = await tool.run({...input, values: parameters, signal});
  expect(result.features.length).toBeGreaterThan(0);
  expect(
    parseMapFeatures(JSON.stringify({type: 'FeatureCollection', features: result.features}))
  ).toHaveLength(result.features.length);
  return result;
}

function column(dataset: MapDataset, key: string) {
  return dataset.features.map(feature => feature.properties[key]);
}

test('map tools preserve selected row order, field semantics and missing values', async () => {
  expect(new Set(vectorTools.map(tool => tool.id)).size).toEqual(vectorTools.length);
  expect(column(await execute('extract', sites, {}, [2, 0]), 'value')).toEqual(['10', '1']);
  expect(column(await execute('rank', sites, {field: 'value'}, [2, 0, 3]), 'Rank · value')).toEqual(
    [2, 1, null]
  );
  expect(
    column(await execute('standardize', sites, {field: 'value'}, [2, 0]), 'Z-score · value')
  ).toEqual([1, -1]);
  expect(
    column(
      await execute('calculate', sites, {
        field: 'ratio',
        operator: 'divide',
        left: 'value',
        right: 'score'
      }),
      'ratio'
    )
  ).toEqual([1, 1.5, 2.5, null]);
  expect(
    column(
      await execute('filter', sites, {field: 'value', operator: 'atLeast', value: '2'}),
      'value'
    )
  ).toEqual(['3', '10']);
  expect(
    column(
      await execute('suitability', sites, {first: 'value', second: 'score'}, [0, 2, 3]),
      'suitabilityScore'
    )
  ).toEqual([0, 100, null]);
  expect(
    column(
      await execute('lag', sites, {field: 'value', meters: 300000}, [0, 1]),
      'Neighbor mean (300000 m) · value'
    )
  ).toEqual([3, 1]);
  await expect(execute('standardize', sites, {field: 'value'}, [0, 3])).rejects.toThrow(
    /different/
  );
  await expect(execute('filter', sites, {operator: 'above', value: 'two'})).rejects.toThrow(
    /numeric/
  );
  expect(sites.features[0].properties).toEqual({value: '1', score: '1'});
});

test('map geometry operations use filtered geometry on mixed layers', async () => {
  const mixed = layer('mixed', [...sites.features, ...zones.features]);
  expect((await execute('centers', mixed, {}, [4])).features[0].geometry).toEqual({
    type: 'Point',
    coordinates: [0.5, 0.5]
  });
  expect((await execute('buffer', mixed, {meters: 100}, [1])).features[0].geometry.type).toBe(
    'Polygon'
  );
  expect(column(await execute('measure', mixed, {}, [4]), 'areaSquareMeters')[0]).toBeGreaterThan(
    1e10
  );
  expect(column(await execute('grid', mixed, {meters: 100}, [0, 1]), 'count')).toEqual([1, 1]);
  expect(
    column(
      await execute('join-areas', mixed, {target: 'zones', field: 'value'}, [0, 1], [zones]),
      'mean'
    )
  ).toEqual([2, 3]);
  expect(column(await execute('join', mixed, {target: 'sites'}, [4], [sites]), 'count')).toEqual([
    3
  ]);
  expect(
    column(await execute('nearest', mixed, {target: 'mixed'}, [0, 2]), 'nearestIndex')
  ).toEqual([2, 0]);
  expect(
    column(
      await execute('catchment', mixed, {target: 'mixed', meters: 500000}, [0, 2]),
      'nearbyCount'
    )
  ).toEqual([1, 1]);
  expect(
    column(
      await execute('catchment', mixed, {target: 'sites', meters: 500000}, [0, 2], [sites]),
      'nearbyCount'
    )
  ).toEqual([4, 4]);
});

test('zonal percentiles exclude missing values and include shared boundary hits', async () => {
  const result = await execute(
    'distribution-by-zone',
    zones,
    {target: 'sites', field: 'value'},
    [1, 0],
    [sites]
  );
  expect(result.features[0].properties).toMatchObject({
    count: 3,
    validCount: 2,
    median: 6.5,
    lowerQuantile: 4.75,
    upperQuantile: 8.25
  });
  expect(result.features[1].properties).toMatchObject({count: 3, validCount: 2, median: 2});
});

test('cell allocation honors seed order and averages cells equally', async () => {
  const facilities = layer('facilities', parseMapFeatures('lon,lat\n0,0\n2,0\n0,0'));
  const observations = layer(
    'demand',
    parseMapFeatures('lon,lat,value\n0,0,3\n0,0,1\n1,0.1,10\n2,0,12')
  );
  const settings = {target: 'demand', field: 'value', resolution: 3};
  const result = await execute(
    'straight-line-catchments',
    facilities,
    settings,
    [0, 1, 2],
    [observations]
  );
  expect(column(result, 'allocatedCells')).toEqual([2, 1, 0]);
  expect(column(result, 'occupiedMean')).toEqual([6, 12, null]);
  const grid = await execute(
    'straight-line-catchments',
    facilities,
    {...settings, surface: true},
    [0, 1, 2],
    [observations]
  );
  expect(column(grid, 'facilityNumber')).toEqual([1, 1, 2]);
});

test('planar overlays preserve input dimension and avoid duplicate area in a mask', async () => {
  const mask = layer('mask', [polygon(0.5, 1), polygon(0.75, 1.5)]);
  const clipped = await execute('clip', study, {target: 'mask'}, [0], [mask]);
  expect(getFeatureBounds(clipped.features)).toEqual([0.5, 0, 1.5, 1]);
  const erased = await execute('difference', study, {target: 'mask'}, [0], [mask]);
  expect(erased.features[0].geometry.type).toEqual('MultiPolygon');
  const paired = await execute('intersection', study, {target: 'zones'}, [0], [zones]);
  expect(column(paired, 'overlay.value')).toEqual([10, 30]);
  const touching = layer('touching', [polygon(2, 3)]);
  await expect(execute('clip', study, {target: 'touching'}, [0], [touching])).rejects.toThrow(
    /No features/
  );
  const selected = await execute(
    'select-intersecting',
    study,
    {target: 'touching'},
    [0],
    [touching]
  );
  expect(selected.features).toEqual(study.features);
  const dissolved = await execute('dissolve', zones, {field: 'region'});
  expect(dissolved.features[0].properties).toMatchObject({featureCount: 2, region: 'shared'});
  expect(dissolved.features[0].geometry.type).toBe('Polygon');
});

test('hulls, point placement, simplification, and invalid polygon repair return mappable geometries', async () => {
  expect((await execute('convex-hull', sites)).features[0].geometry.type).toBe('Polygon');
  for (const tool of ['centroid', 'interior-point']) {
    expect((await execute(tool, study)).features[0].geometry).toEqual({
      type: 'Point',
      coordinates: [1, 0.5]
    });
  }
  const route = layer('route', [
    {
      type: 'Feature',
      properties: {},
      geometry: {
        type: 'LineString',
        coordinates: [
          [0, 0],
          [1, 0.01],
          [2, 0]
        ]
      }
    }
  ]);
  expect(
    (await execute('simplify', route, {tolerance: 0.1})).features[0].geometry.coordinates
  ).toHaveLength(2);
  const invalid = layer('crossing', [
    {
      type: 'Feature',
      properties: {},
      geometry: {
        type: 'Polygon',
        coordinates: [
          [
            [0, 0],
            [1, 1],
            [0, 1],
            [1, 0],
            [0, 0]
          ]
        ]
      }
    }
  ]);
  expect(column(await execute('check-validity', invalid), 'invalid')).toEqual([1]);
  const repaired = await execute('repair', invalid);
  expect(
    column(await execute('check-validity', layer('clean', repaired.features)), 'invalid')
  ).toEqual([0]);
  const signal = AbortSignal.abort();
  await expect(execute('repair', invalid, {}, [0], [], signal)).rejects.toMatchObject({
    name: 'AbortError'
  });
});

test('transfers preserve covered totals, track unallocated mass and average rates', async () => {
  const split = await execute(
    'change-of-support',
    study,
    {target: 'zones', field: 'value'},
    [0],
    [zones]
  );
  expect(column(split, 'transferred')).toEqual([20, 20]);
  expect(column(split, 'coverage')).toEqual([1, 1]);
  const partial = layer('partial', [polygon(0, 1)]);
  const ledger = await execute(
    'change-of-support',
    study,
    {target: 'partial', field: 'value', ledger: true},
    [0],
    [partial]
  );
  expect(ledger.features[0].properties).toMatchObject({
    allocated: 20,
    unallocated: 20,
    coverage: 0.5
  });
  const combined = await execute(
    'change-of-support',
    zones,
    {target: 'study', field: 'value', mode: 'rate'},
    [0, 1],
    [study]
  );
  expect(column(combined, 'transferred')).toEqual([20]);
  const overlaps = layer('overlaps', [polygon(0, 1), polygon(0.5, 2)]);
  await expect(
    execute('change-of-support', study, {target: 'overlaps'}, [0], [overlaps])
  ).rejects.toThrow(/Overlapping/);
});

test('density-weighted transfers retain uncovered cells, respect fractional coverage and reject incomplete evidence', async () => {
  const values = {field: 'value', target: 'zones', ancillary: 'density', density: 'value'};
  const weighted = await execute('dasymetric-redistribution', study, values, [0], [zones, density]);
  expect(column(weighted, 'transferred')).toEqual([10, 30]);
  const partial = layer('partial', [polygon(0, 1)]);
  const ledger = await execute(
    'dasymetric-redistribution',
    study,
    {...values, target: 'partial', ledger: true},
    [0],
    [partial, density]
  );
  expect(column(ledger, 'unallocated')).toEqual([30]);
  const narrow = layer('narrow', [polygon(0.5, 2, 70)]);
  const fractional = await execute(
    'dasymetric-redistribution',
    narrow,
    values,
    [0],
    [zones, density]
  );
  expect(column(fractional, 'transferred')).toEqual([
    expect.closeTo(10, 10),
    expect.closeTo(60, 10)
  ]);
  const missing = layer('density', [polygon(0, 1, 1), polygon(1, 2, NaN)]);
  await expect(
    execute('dasymetric-redistribution', study, values, [0], [zones, missing])
  ).rejects.toThrow(/nonnegative/);
});

test('multipart handling preserves holes while appending records keeps source row references', async () => {
  const islands = layer('islands', [
    {
      type: 'Feature',
      id: 'islands',
      properties: {region: 'Bay', 'part.id': 'original'},
      geometry: {
        type: 'MultiPolygon',
        coordinates: [
          [
            [
              [0, 0],
              [2, 0],
              [2, 2],
              [0, 2],
              [0, 0]
            ],
            [
              [0.2, 0.2],
              [0.2, 0.4],
              [0.4, 0.4],
              [0.4, 0.2],
              [0.2, 0.2]
            ]
          ],
          [
            [
              [3, 0],
              [4, 0],
              [4, 1],
              [3, 1],
              [3, 0]
            ]
          ]
        ]
      }
    }
  ]);
  const split = await execute('explode', islands);
  expect(column(split, 'part.part.number')).toEqual([1, 2]);
  expect(column(split, 'part.id')).toEqual(['original', 'original']);
  expect(split.features[0].geometry.coordinates).toHaveLength(2);
  const lines = await execute('boundaries', islands);
  expect(lines.features[0].geometry.type).toBe('MultiLineString');
  expect(lines.features[0].geometry.coordinates).toHaveLength(3);
  const merged = await execute('merge-layers', sites, {target: 'islands'}, [2], [islands]);
  expect(column(merged, 'source.row')).toEqual([3, 1]);
  expect(column(merged, 'source.id')).toEqual([null, 'islands']);
  expect(layer('merged', merged.features).kind).toBe('mixed');
});

test('attribute joins preserve text identifiers, handle missing rows and control repeats', async () => {
  const records = layer('records', parseMapFeatures('lon,lat,code\n1,1,01\n2,2,A\n3,3,'));
  const labels = layer(
    'labels',
    parseMapFeatures(
      'lon,lat,key,name\n0,1,1,Wrong\n1,1,01,First\n2,2,a,Second\n3,3,a,Third\n4,4,,Blank'
    )
  );
  const values = {field: 'code', target: 'labels', foreign: 'key'};
  await expect(execute('join-attributes', records, values, [0, 1, 2], [labels])).rejects.toThrow(
    /unique/
  );
  const enriched = await execute(
    'join-attributes',
    records,
    {...values, duplicates: 'all', ignoreCase: true},
    [0, 1, 2],
    [labels]
  );
  expect(column(enriched, 'joined.name')).toEqual(['First', 'Second', 'Third', null]);
  const inner = await execute(
    'join-attributes',
    records,
    {...values, duplicates: 'first', mode: 'inner'},
    [0, 1, 2],
    [labels]
  );
  expect(column(inner, 'joined.name')).toEqual(['First']);
  const unmatched = await execute(
    'join-attributes',
    records,
    {...values, duplicates: 'first', mode: 'unmatched'},
    [2, 1],
    [labels]
  );
  expect(column(unmatched, 'code')).toEqual(['', 'A']);
});
