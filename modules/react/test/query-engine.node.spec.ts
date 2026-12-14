// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {parseMapFeatures} from '../src/map/features';
import {createLayer} from '../src/workspace/session';
import {runQuery} from '../src/workspace/processing/query-engine';
import {
  parseQueries,
  createFilter,
  quoteField,
  querySchema
} from '../src/workspace/processing/query-schema';

const layer = createLayer(
  {
    name: 'Sites',
    features: parseMapFeatures(
      'lon,lat,Area name,code,reading\n0,0,North,001,2\n1,0,South,002,4\n2,0,North,003,8\n3,0,South,004,\n4,0,West,005,100'
    )
  },
  'sites'
);
const rows = [3, 1, 0, 2];
const execute = (query: string) => runQuery({layer, rows, query});

test('SQL preserves source identity through filtering, computed projections, ranking and limits', () => {
  const top = execute(
    'SELECT "code", POWER(reading, 2) AS squared FROM active WHERE reading > 2 ORDER BY squared DESC LIMIT 1'
  );
  expect(top.features).toHaveLength(1);
  expect(top.features[0].geometry).toBe(layer.features[2].geometry);
  expect(top.features[0].properties).toEqual({code: '003', squared: 64});
  expect(execute('SELECT * FROM active WHERE reading IS NULL').features).toEqual([
    layer.features[3]
  ]);
  expect(execute("SELECT * FROM active WHERE code = '001'").features[0]).toBe(layer.features[0]);
  expect(layer.features[2].properties).not.toHaveProperty('squared');
});

test('SQL summary contains one record per group, with corresponding member geometries only', () => {
  const result = execute(
    'SELECT "Area name",COUNT(*) AS frequency, AVG(reading) AS average FROM active GROUP BY "Area name" HAVING AVG(reading)>4 ORDER BY average DESC LIMIT 1'
  );
  expect(result.table).toEqual([{'Area name': 'North', frequency: 2, average: 5}]);
  expect(result.features.map(feature => feature.geometry)).toEqual([
    layer.features[0].geometry,
    layer.features[2].geometry
  ]);
  expect(result.features[1].properties).toEqual(result.table![0]);
  const single = execute('SELECT SUM(reading) AS total,COUNT(reading) AS measured FROM active');
  expect(single.table).toEqual([{total: 14, measured: 3}]);
  expect(single.features).toHaveLength(4);
});

test('SQL spatial functions use only the active subset, inclusive boundaries and metric distances', () => {
  const result = execute(
    'SELECT ROUND(DISTANCE_M(_row, 0, 0)) AS meters FROM active WHERE WITHIN_RADIUS(_row, 0, 0, 112000) ORDER BY meters'
  );
  expect(result.features.map(feature => feature.properties['meters'])).toEqual([0, 111195]);
  const box = execute('SELECT * FROM active WHERE INTERSECTS_BOX(_row, 0, -1, 1, 1)');
  expect(box.features).toEqual([layer.features[1], layer.features[0]]);
  const zones = createLayer(
    {
      name: 'Areas',
      features: [
        {
          type: 'Feature',
          properties: {},
          geometry: {
            type: 'Polygon',
            coordinates: [
              [
                [0, -2],
                [4, -2],
                [4, 2],
                [0, 2],
                [0, -2]
              ],
              [
                [1.5, -1],
                [1.5, 1],
                [2.5, 1],
                [2.5, -1],
                [1.5, -1]
              ]
            ]
          }
        }
      ]
    },
    'zones'
  );
  const zoneResult = runQuery({
    layer,
    rows,
    zones,
    query: 'SELECT * FROM active WHERE IN_ZONE(_row)'
  });
  expect(zoneResult.features).toEqual([layer.features[3], layer.features[1], layer.features[0]]);
  expect(() => execute('SELECT * FROM active WHERE IN_ZONE(_row)')).toThrow(/polygon layer/);
  const area = runQuery({
    layer: zones,
    rows: [0],
    query: 'SELECT AREA_M2(_row) AS area, LENGTH_M(_row) AS length FROM active'
  });
  expect(area.features[0].properties['area']).toBeGreaterThan(0);
  expect(area.features[0].properties['length']).toBeGreaterThan(0);
});

test('SQL rejects writes, joins, hidden input access and ambiguous lineage', () => {
  for (const query of [
    'DELETE FROM active',
    'SELECT * FROM active; SELECT * FROM active',
    'SELECT * FROM other',
    'SELECT * FROM active CROSS JOIN active',
    'SELECT * FROM active UNION ALL SELECT * FROM active',
    'SELECT * FROM active WHERE LAT(4) = 0',
    'SELECT 1 AS __luma_members FROM active',
    'SELECT 1 AS "__proto__" FROM active',
    'SELECT * FROM active WHERE reading > 1000'
  ])
    expect(() => execute(query), query).toThrow();
  expect(
    querySchema({...layer, keys: ['_row', 'data__row', '__proto__']}).map(item => item.name)
  ).toEqual(['data_data__row', 'data__row', 'data___proto__']);
});

test('Query helpers quote user identifiers and literals, validate numbers and limit saved text', () => {
  expect(quoteField('a"b')).toBe('"a""b"');
  expect(createFilter('site', false, '=', "O'Brien")).toBe("\"site\" = 'O''Brien'");
  expect(() => createFilter('amount', true, '=', '1 OR 1')).toThrow(/numeric/);
  expect(() => parseQueries('[{"name":"ok","query":null}]')).toThrow(/invalid/);
  expect(parseQueries('[{"name":"ok","query":"SELECT * FROM active"}]')).toHaveLength(1);
});

test('SQL geometry identity survives numeric attribute names and colliding user fields', () => {
  const layer = createLayer(
    {
      name: 'Annual series',
      features: [
        {
          type: 'Feature',
          properties: {'2024': 8, _row: 'A'},
          geometry: {type: 'Point', coordinates: [0, 0]}
        }
      ]
    },
    'series'
  );
  const result = runQuery({
    layer,
    rows: [0],
    query: 'SELECT * FROM active WHERE "data__row" = \'A\''
  });
  expect(result.features[0]).toBe(layer.features[0]);
  const projected = runQuery({
    layer,
    rows: [0],
    query: 'SELECT "2024" AS "2025", _row AS index_value FROM active'
  });
  expect(projected.features[0].properties).toEqual({'2025': 8, index_value: 0});
});

test('SQL materializes only projection, filter and ordering dependencies while keeping geometry identity', () => {
  const source = {
    name: 'Wide table',
    keys: ['unused', 'measurement', 'rank', 'enabled'],
    features: [2, 1, 3].map((rank, index) => ({
      ...layer.features[index],
      properties: {
        measurement: index + 1,
        rank,
        enabled: index !== 2,
        get unused(): number {
          throw new Error('unrelated column accessed');
        }
      }
    }))
  };
  const result = runQuery({
    layer: source,
    rows: [0, 1, 2],
    query: 'SELECT measurement * 2 AS doubled FROM active WHERE enabled ORDER BY rank'
  });
  expect(result.features.map(feature => feature.properties)).toEqual([{doubled: 4}, {doubled: 2}]);
  expect(result.features[0].geometry).toBe(source.features[1].geometry);
});
