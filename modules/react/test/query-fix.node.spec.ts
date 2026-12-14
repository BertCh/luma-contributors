// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as arrow from 'apache-arrow';
import {expect, test} from 'vitest';
import {parseMapFeatures, type MapFeature} from '../src/map/features';
import {compileAttributeQuery} from '../src/workspace/attributes';
import {readImport} from '../src/workspace/import-file';
import {runMapAnalysis} from '../src/workspace/operations';
import {runProjectedQuery, runQuery} from '../src/workspace/processing/query-engine';
import {
  createFilter,
  getLegacyFilterProblem,
  parseQueries,
  projectQueryRequest,
  QUERY_LENGTH_LIMIT,
  querySchema,
  recoverQueries,
  serializeQueries,
  type QueryRequest,
  type QuerySource
} from '../src/workspace/processing/query-schema';
import {getGrid, getRasterBandPrecision} from '../src/workspace/processing/raster-grid';
import {createLayer} from '../src/workspace/session';

function sourceFromRows(properties: Record<string, unknown>[]): QuerySource {
  const features = properties.map(
    (values, index): MapFeature => ({
      type: 'Feature',
      geometry: {type: 'Point', coordinates: [index, 0]},
      properties: values
    })
  );
  return {name: 'Sites', keys: Object.keys(properties[0]), features};
}

test('SQL preserves large CSV identifiers in projection, equality, ordering and grouping', () => {
  const features = parseMapFeatures(
    'lon,lat,id,code,decimal\n0,0,9007199254740993,001,9007199254740992.5\n1,0,9007199254740992,002,9007199254740992.6'
  );
  const layer = {name: 'Parcels', keys: ['id', 'code', 'decimal'], features};
  const execute = (query: string) => runQuery({layer, query, rows: [0, 1]});
  expect(querySchema(layer).map(column => column.type)).toEqual(['Text', 'Text', 'Text']);
  const projected = execute('SELECT id, code, decimal FROM active ORDER BY id');
  expect(projected.features.map(feature => feature.properties)).toEqual([
    {id: '9007199254740992', code: '002', decimal: '9007199254740992.6'},
    {id: '9007199254740993', code: '001', decimal: '9007199254740992.5'}
  ]);
  const condition = createFilter('id', 'Text', '=', '9007199254740993');
  expect(execute(`SELECT * FROM active WHERE ${condition}`).features).toEqual([features[0]]);
  expect(execute('SELECT id, COUNT(*) AS count FROM active GROUP BY id ORDER BY id').table).toEqual(
    [
      {id: '9007199254740992', count: 1},
      {id: '9007199254740993', count: 1}
    ]
  );
  expect(() => createFilter('reading', true, '=', '9007199254740993')).toThrow(/numeric value/);
  expect(createFilter('reading', true, '=', ' -1.25e1 ')).toBe('"reading" = -12.5');
});

test('SQL equality keeps adjacent signed Arrow identifiers distinct after IPC import', async () => {
  const columns = arrow.tableFromArrays({
    lon: [-71, -72],
    lat: [42, 43],
    parcel: [-9007199254740992n, -9007199254740993n]
  });
  const file = new File([new Uint8Array(arrow.tableToIPC(columns))], 'sites.arrow');
  const {features} = await readImport({file, mapping: {}}, () => {});
  const layer = {name: 'Parcels', keys: ['parcel'], features};
  const query = "SELECT parcel FROM active WHERE parcel = '-9007199254740993'";
  expect(runQuery({layer, query, rows: [0, 1]}).features).toEqual([features[1]]);
});

test('missing CSV measurements never change ordering, sums or counts', () => {
  const features = parseMapFeatures(
    'lon,lat,reading\n0,0,2\n1,0,10\n2,0,NaN\n3,0,"  "\n4,0,\n5,0,-Infinity\n6,0,inf\n7,0,+Inf\n8,0,-INF'
  );
  const layer = {name: 'Readings', keys: ['reading'], features};
  const ordered = runQuery({
    layer,
    rows: [0, 1],
    query: 'SELECT reading FROM active ORDER BY reading DESC'
  });
  expect(ordered.features.map(feature => feature.properties.reading)).toEqual([10, 2]);
  const report = runQuery({
    layer,
    rows: features.map((_, index) => index),
    query: 'SELECT SUM(reading) AS total, COUNT(reading) AS measured FROM active'
  });
  expect(report.table).toEqual([{total: 12, measured: 2}]);
});

test('SQL retains booleans and mixed text while normalizing missing observations to null', () => {
  const layer = sourceFromRows([
    {reading: 2, flag: false, mixed: 2, absent: ''},
    {reading: 10, flag: true, mixed: 'unknown', absent: '  '},
    {reading: NaN, flag: null, mixed: Infinity, absent: 'NaN'},
    {reading: -Infinity, flag: null, mixed: 'NaN', absent: null},
    {reading: null, flag: ' ', mixed: 'inf'}
  ]);
  const execute = (query: string) => runQuery({layer, query, rows: [0, 1, 2, 3, 4]});
  expect(querySchema(layer).map(column => column.type)).toEqual([
    'Number',
    'Boolean',
    'Text',
    'Text'
  ]);
  expect(
    execute('SELECT COUNT(reading) AS measured, COUNT(absent) AS present FROM active').table
  ).toEqual([{measured: 2, present: 0}]);
  expect(
    execute('SELECT reading, flag, mixed, absent FROM active WHERE reading IS NULL').features.map(
      feature => feature.properties
    )
  ).toEqual([
    {reading: null, flag: null, mixed: null, absent: null},
    {reading: null, flag: null, mixed: 'NaN', absent: null},
    {reading: null, flag: null, mixed: 'inf', absent: null}
  ]);
  expect(
    execute(
      'SELECT mixed, flag, reading > 3 AS high FROM active WHERE reading IS NOT NULL'
    ).features.map(feature => feature.properties)
  ).toEqual([
    {mixed: '2', flag: false, high: false},
    {mixed: 'unknown', flag: true, high: true}
  ]);
  const condition = createFilter('flag', 'Boolean', '=', 'true');
  expect(execute(`SELECT * FROM active WHERE ${condition}`).features).toEqual([layer.features[1]]);
  const grouped = execute('SELECT BOOL_OR(flag) AS flagged FROM active');
  expect(grouped.features[0].properties.flagged).toBe(true);
  expect(grouped.table).toEqual([{flagged: 'true'}]);
});

test('older generated filters receive a literal diagnostic only for fields that changed type', () => {
  const layer = sourceFromRows([
    {flag: true, 'read"ing': '2', label: "O'Brien"},
    {flag: false, 'read"ing': '10', label: 'North'},
    {flag: null, 'read"ing': 'NaN', label: 'South'}
  ]);
  const schema = querySchema(layer);
  const statement = (condition: string) => `SELECT *\nFROM active\nWHERE ${condition}`;
  expect(getLegacyFilterProblem(statement('"flag" = \'true\''), schema)).toContain(
    '"flag" is a Boolean field. Use TRUE or FALSE without quotes'
  );
  expect(getLegacyFilterProblem(statement('"read""ing" = \'2\''), schema)).toContain(
    '"read""ing" is a Number field. Use a number without quotes'
  );
  expect(getLegacyFilterProblem(statement('"read""ing" LIKE \'2%\''), schema)).toContain(
    'Choose a comparison such as ='
  );
  const text = statement("\"label\" = 'O''Brien'");
  const boolean = statement(createFilter('flag', 'Boolean', '=', 'true'));
  const number = statement(createFilter('read"ing', 'Number', '=', '2'));
  for (const query of [text, boolean, number]) {
    expect(getLegacyFilterProblem(query, schema)).toBeUndefined();
    expect(runQuery({layer, query, rows: [0, 1, 2]}).features).toEqual([layer.features[0]]);
  }
});

test('SQL worker input contains selected rows and referenced attributes with original identities', () => {
  const layer = sourceFromRows([
    {code: 'excluded text', unrelated: 'excluded attribute'},
    {code: '10', unrelated: 'first selected attribute'},
    {code: 'excluded again', unrelated: 'other excluded attribute'},
    {code: '2', unrelated: 'second selected attribute'}
  ]);
  const zones: QuerySource = {
    name: 'Area',
    keys: ['private'],
    features: [
      {
        type: 'Feature',
        properties: {private: 'zone attribute'},
        geometry: {
          type: 'Polygon',
          coordinates: [
            [
              [0, -1],
              [4, -1],
              [4, 1],
              [0, 1],
              [0, -1]
            ]
          ]
        }
      }
    ]
  };
  const query =
    'SELECT _row AS original, code, LON(_row) AS longitude FROM active WHERE IN_ZONE(_row)';
  const request = projectQueryRequest({layer, rows: [3, 1], query, zones}, querySchema(layer));
  const cloned = structuredClone(request);
  expect(cloned.rows).toEqual([3, 1]);
  expect(cloned.features.map(({properties}) => properties)).toEqual([{code: '2'}, {code: '10'}]);
  expect(cloned.fields.map(({name, type}) => [name, type])).toEqual([['code', 'Text']]);
  expect(cloned.zones).toEqual({name: 'Area', geometries: [zones.features[0].geometry]});
  const result = runProjectedQuery(cloned);
  expect(result.features.map(({properties}) => properties)).toEqual([
    {original: 3, code: '2', longitude: 3},
    {original: 1, code: '10', longitude: 1}
  ]);
  expect(result.summary).toContainEqual({label: 'Engine', value: 'CPU'});

  const wildcard = projectQueryRequest({layer, rows: [3], query: 'SELECT * FROM active', zones});
  expect(wildcard.zones?.geometries).toEqual([]);
  expect(runProjectedQuery(structuredClone(wildcard)).features).toEqual([layer.features[3]]);
});

test('SQL rejects over-budget inputs and projections before reading selected rows', () => {
  const layer = sourceFromRows([{reading: 2}]);
  const rows = new Proxy([0], {
    get(_target, key) {
      if (key === 'length') return 2_500_001;
      throw new Error('Read row indices before checking the cell budget.');
    }
  });
  expect(() => projectQueryRequest({layer, rows, query: 'SELECT reading FROM active'})).toThrow(
    /five million cells/
  );
  expect(() =>
    projectQueryRequest({layer, rows, query: 'SELECT reading AS a, reading AS b FROM active'})
  ).toThrow(/Reduce the number of selected columns/);
});

function executeWorkerQuery(request: QueryRequest) {
  return structuredClone(runProjectedQuery(structuredClone(projectQueryRequest(request))));
}

test('explicit SQL fields do not inherit ownership from live or legacy point joins', async () => {
  const area: MapFeature = {
    type: 'Feature',
    properties: {},
    geometry: {
      type: 'Polygon',
      coordinates: [
        [
          [-1, -1],
          [1, -1],
          [1, 1],
          [-1, 1],
          [-1, -1]
        ]
      ]
    }
  };
  const target = createLayer(
    {name: 'Points', features: sourceFromRows([{reading: 2}]).features},
    'points'
  );
  const areas = createLayer({name: 'Areas', features: [area]}, 'areas');
  const join = {type: 'join' as const, target};
  const live = await runMapAnalysis(areas, {...join, field: 'reading'});
  expect(live.features[0]).toHaveProperty('lumaPointJoinFields');
  const legacy = {...area, properties: {count: 1}, lumaPointJoinCount: new Set(['count'])};
  const layer = createLayer({...live, features: [live.features[0], legacy]}, 'joined');
  const rows = [0, 1];

  const wildcard = executeWorkerQuery({layer, rows, query: 'SELECT * FROM active'});
  expect(wildcard.features[0]).toHaveProperty('lumaPointJoinFields');
  expect(wildcard.features[1]).toHaveProperty('lumaPointJoinCount');
  await expect(runMapAnalysis(createLayer(wildcard, 'wildcard'), join)).resolves.toMatchObject({
    name: 'Point count'
  });

  const projected = executeWorkerQuery({layer, rows, query: 'SELECT 42 AS "count" FROM active'});
  for (const feature of projected.features) {
    expect(feature.properties).toEqual({count: 42});
    expect(feature).not.toHaveProperty('lumaPointJoinFields');
    expect(feature).not.toHaveProperty('lumaPointJoinCount');
  }
  await expect(runMapAnalysis(createLayer(projected, 'projected'), join)).rejects.toThrow(
    /already has a "count" summary field/
  );
});

test('SQL results retain lattice metadata and precision only for unchanged attributes', () => {
  const measurement = Math.fround(0.7);
  const features = sourceFromRows(
    Array.from({length: 4}, () => ({declared: measurement, whole: measurement, mixed: measurement}))
  ).features.map(
    (feature, index): MapFeature => ({
      ...feature,
      geometry: {type: 'Point', coordinates: [index % 2, 1 - Math.floor(index / 2)]}
    })
  );
  const summary = [
    {label: 'float32Fields', value: '["declared"]'},
    {
      label: 'grid',
      value: JSON.stringify({
        width: 2,
        height: 2,
        firstCenter: [0, 1],
        spacing: [1, 1],
        float32Bands: ['whole'],
        float32Cells: {mixed: [0, 3]}
      })
    }
  ];
  const layer = createLayer({name: 'Grid', features, summary}, 'grid');
  const rows = [0, 1, 2, 3];
  const reconstruct = (published: ReturnType<typeof createLayer>) =>
    getGrid({layer: published, layers: [published], rows: [0, 1], kind: 'point'});
  const threshold = (published: ReturnType<typeof createLayer>, field: string) =>
    compileAttributeQuery(published, {
      match: 'all',
      rules: [{field, operator: 'atLeast', value: 0.7}]
    })(0);

  const wildcard = executeWorkerQuery({
    layer,
    rows,
    query: 'SELECT * FROM active WHERE LON(_row) = 0 ORDER BY _row DESC'
  });
  expect(wildcard.summary).toContainEqual(summary[1]);
  expect(wildcard.summary).toContainEqual({label: 'float32Fields', value: '["declared","whole"]'});
  const wildcardLayer = createLayer(wildcard, 'filtered-grid');
  const wildcardGrid = reconstruct(wildcardLayer);
  expect([...wildcardGrid.rows]).toEqual([1, -1, 0, -1]);
  expect(getRasterBandPrecision(wildcardGrid, 'mixed')).toEqual(new Set([0, 3]));
  expect(threshold(wildcardLayer, 'declared')).toBe(true);

  const projected = executeWorkerQuery({
    layer,
    rows,
    query: `SELECT declared AS copied, source.whole AS band, mixed AS cells, declared + 0 AS declared, mixed + 0 AS mixed
            FROM active AS source WHERE LON(_row) = 0 ORDER BY _row DESC`
  });
  const projectedLayer = createLayer(projected, 'projected-grid');
  const projectedGrid = reconstruct(projectedLayer);
  expect([...projectedGrid.rows]).toEqual([1, -1, 0, -1]);
  expect(projectedGrid.float32Bands).toEqual(['band', 'copied']);
  expect(projectedGrid.float32Cells).toEqual({cells: [0, 3]});
  expect(threshold(projectedLayer, 'copied')).toBe(true);
  expect(threshold(projectedLayer, 'declared')).toBe(true);

  const grouped = executeWorkerQuery({
    layer,
    rows,
    query: 'SELECT declared AS copied, SUM(declared) AS total FROM active GROUP BY declared'
  });
  expect(grouped.summary).toContainEqual({label: 'float32Fields', value: '["copied"]'});
  expect(grouped.table).toEqual([{copied: measurement, total: 4 * measurement}]);
});

test('the SQL builder recognizes the rounded cutoff while handwritten SQL keeps its literal', () => {
  const boundary = Math.fround(0.05);
  const source = sourceFromRows([{_row: boundary}, {_row: 0.04}, {_row: 0.06}]);
  const layer = createLayer(
    {...source, summary: [{label: 'float32Fields', value: '["_row"]'}]},
    'probabilities'
  );
  const [{key, name, type}] = querySchema(layer);
  const condition = createFilter(name, type, '<=', '0.05', {layer, key});
  expect(condition).toBe(`"data__row" <= FIELD_THRESHOLD(_row, '_row', 0.05)`);
  const rows = [0, 1, 2];
  const execute = (condition: string) =>
    executeWorkerQuery({layer, rows, query: `SELECT * FROM active WHERE ${condition}`}).features;
  expect(execute(condition)).toEqual(layer.features.slice(0, 2));
  expect(execute('"data__row" <= 0.05')).toEqual([layer.features[1]]);
});

test('the SQL builder recognizes rounded cutoffs after worker projection', () => {
  const boundary = Math.fround(0.7);
  const source = sourceFromRows([0.7, boundary, boundary, boundary].map(value => ({_row: value})));
  const layer = createLayer(
    {
      ...source,
      summary: [
        {
          label: 'grid',
          value: JSON.stringify({
            width: 4,
            height: 1,
            firstCenter: [0, 0],
            spacing: [1, 1],
            float32Cells: {_row: [1, 3]}
          })
        }
      ]
    },
    'mixed'
  );
  const [{key, name, type}] = querySchema(layer);
  const condition = createFilter(name, type, '>=', '0.7', {layer, key});
  expect(condition).toBe('"data__row" >= FIELD_THRESHOLD(_row, \'_row\', 0.7)');
  const query = `SELECT * FROM active WHERE ${condition}`;
  expect(executeWorkerQuery({layer, query, rows: [3, 2, 1, 0]}).features).toEqual([
    layer.features[3],
    layer.features[2],
    layer.features[1],
    layer.features[0]
  ]);
  expect(executeWorkerQuery({layer, query, rows: [2, 3]}).features).toEqual([
    layer.features[2],
    layer.features[3]
  ]);
  expect(
    executeWorkerQuery({
      layer,
      rows: [3, 2, 1, 0],
      query: 'SELECT * FROM active WHERE "data__row" >= 0.7'
    }).features
  ).toEqual([layer.features[0]]);
});

test('the saved SQL writer rejects oversized queries and readable neighbors survive recovery', () => {
  const valid = {name: 'All sites', query: 'SELECT * FROM active'};
  const condition = createFilter('label', 'Text', '=', "'".repeat(QUERY_LENGTH_LIMIT / 2));
  const oversized = {name: 'Oversized', query: `SELECT * FROM active WHERE ${condition}`};
  expect(() => serializeQueries([valid, oversized])).toThrow(/16,384/);
  const padded = {...valid, query: valid.query.padEnd(QUERY_LENGTH_LIMIT)};
  expect(parseQueries(serializeQueries([padded]))).toEqual([padded]);
  expect(() => serializeQueries([{...padded, query: padded.query + ' '}])).toThrow(/16,384/);
  const damaged = JSON.stringify([oversized, valid]);
  expect(() => parseQueries(damaged)).toThrow(/invalid/);
  const recovered = recoverQueries(damaged);
  expect(recovered).toEqual({entries: [valid], needsRecovery: true});
  expect(recoverQueries(serializeQueries(recovered.entries))).toEqual({
    entries: [valid],
    needsRecovery: false
  });
  expect(recoverQueries('{broken')).toEqual({entries: [], needsRecovery: true});
});
