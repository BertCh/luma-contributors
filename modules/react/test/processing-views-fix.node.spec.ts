// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {readAssistantData} from '../src/workspace/processing/assistant-tools';
import {describeFindings, describeRun, readRows} from '../src/workspace/processing/findings';
import {
  captureRunInputs,
  getToolInput,
  readProcessing,
  recordRuns,
  saveProcessing,
  type RunRecord
} from '../src/workspace/processing/history';
import {getReportFields} from '../src/workspace/processing/result-data';
import {processingTools} from '../src/workspace/processing/tools';
import {createLayer, type MapDataset} from '../src/workspace/session';
import {parseMapFeatures, type MapFeature} from '../src/map/features';

function point(row: number, properties: MapFeature['properties']): MapFeature {
  return {type: 'Feature', geometry: {type: 'Point', coordinates: [row, 1]}, properties};
}

test('numeric row reads exclude nondecimal cells and keep ties in input order', () => {
  const values = ['', '  ', false, '0x20', '2', null, 'null', '-1', 2, '3e1'];
  const layer = createLayer(
    {
      name: 'Measurements',
      features: [...values.map((value, row) => point(row, {row, value})), point(10, {row: 10})]
    },
    'measurements'
  );
  const input = getToolInput(layer, [layer]);
  expect(readRows(input, {fields: ['row'], sortBy: 'value'})).toMatchObject({
    count: 4,
    rows: [{row: 7}, {row: 4}, {row: 8}, {row: 9}]
  });
  expect(readRows(input, {fields: ['row'], sortBy: 'value', descending: true}).rows).toEqual([
    {row: 9},
    {row: 4},
    {row: 8},
    {row: 7}
  ]);
  expect(readRows(input, {fields: ['row'], filterField: 'value', equals: 'null'}).rows).toEqual([
    {row: 6}
  ]);
  expect(readRows(input, {fields: ['row'], filterField: 'value', equals: ''}).rows).toEqual([
    {row: 0}
  ]);
});

test('numeric feature and report reads exclude integer strings that round to the same number', () => {
  const values = ['9007199254740993', '9007199254740992', '9007199254740991'];
  const layer = createLayer(
    {
      name: 'Large integer text',
      features: values.map((value, row) => point(row, {value})),
      table: values.map(value => ({value}))
    },
    'large-integers'
  );
  const input = getToolInput(layer, [layer]);
  for (const table of [false, true]) {
    const request = {table, fields: ['value'], sortBy: 'value', limit: 1};
    expect(readRows(input, request)).toMatchObject({count: 1, rows: [{value: values[2]}]});
    expect(readRows(input, {...request, descending: true})).toMatchObject({
      count: 1,
      rows: [{value: values[2]}]
    });
    expect(
      readRows(input, {table, fields: ['value'], filterField: 'value', equals: values[0]}).rows
    ).toEqual([{value: values[0]}]);
  }
});

test('exact row filters compare scalar values without coercing arrays or objects', () => {
  const values = [null, 'null', ['null'], [], [null], {toString: 2}, '', false, 1, '1'];
  const features = parseMapFeatures(
    JSON.stringify({
      type: 'FeatureCollection',
      features: values.map((value, row) => point(row, {row, value}))
    })
  );
  const layer = createLayer({name: 'Exact filters', features}, 'exact');
  const input = getToolInput(layer, [layer]);
  const query = (equals: string) =>
    readRows(input, {fields: ['row', 'value'], filterField: 'value', equals}).rows;
  expect(query('null')).toEqual([{row: 1, value: 'null'}]);
  expect(query('')).toEqual([{row: 6, value: ''}]);
  expect(query('false')).toEqual([{row: 7, value: false}]);
  expect(query('1')).toEqual([
    {row: 8, value: 1},
    {row: 9, value: '1'}
  ]);
});

test('an empty field name can be sorted and filtered in features and sparse reports', () => {
  const features = parseMapFeatures(
    JSON.stringify({type: 'FeatureCollection', features: [point(0, {'': 9}), point(1, {'': 1})]})
  );
  const layer = createLayer(
    {name: 'Empty field name', features, table: [{area: 'North'}, {'': 9}, {'': 1}]},
    'empty-name'
  );
  const input = getToolInput(layer, [layer]);
  for (const table of [false, true]) {
    const request = {table, fields: ['']};
    expect(readRows(input, {...request, sortBy: '', limit: 1}).rows).toEqual([{'': 1}]);
    expect(readRows(input, {...request, filterField: '', equals: '1'}).rows).toEqual([{'': 1}]);
    expect(() => readRows(input, {...request, filterField: ''})).toThrow(/schema/);
  }
});

test('sparse report fields can be discovered, projected, filtered and sorted', () => {
  const layer = createLayer(
    {
      name: 'Report',
      features: [point(0, {})],
      table: [{area: 'First'}, {area: 'Second', score: '2e1'}, {score: 3, period: 'May'}]
    },
    'report'
  );
  const input = getToolInput(layer, [layer]);
  const fields = getReportFields(layer.table);
  expect(fields).toEqual(['area', 'score', 'period']);
  expect(getReportFields(layer.table)).toBe(fields);
  expect(readRows(input, {table: true, fields: ['score']}).rows).toEqual([
    {score: null},
    {score: '2e1'},
    {score: 3}
  ]);
  expect(readRows(input, {table: true, fields: ['area', 'score'], sortBy: 'score'}).rows).toEqual([
    {area: null, score: 3},
    {area: 'Second', score: '2e1'}
  ]);
  expect(
    readRows(input, {table: true, fields: ['score'], filterField: 'period', equals: 'May'}).rows
  ).toEqual([{score: 3}]);
});

test('findings use retained run results and reject claims in imported run metadata', () => {
  const output = createLayer(
    {
      name: 'Imported report',
      features: [point(0, {})],
      table: [{name: 'Private', salary: 72345}],
      summary: [{label: 'Private', value: 72345}]
    },
    'output'
  );
  const input = getToolInput(output, [output]);
  const record: RunRecord = {
    id: 'run',
    toolId: 'global-spatial',
    source: 'Source',
    layerId: '0',
    outputId: '0',
    inputCount: 1,
    outputCount: 1,
    date: 1,
    milliseconds: 1,
    values: {}
  };
  const {history} = readProcessing(
    {
      pinned: [],
      history: [
        {
          ...record,
          dataset: output,
          inputVersions: {bindings: {}},
          retainedFindings: {summary: output.summary, tests: output.table, totalTestRows: 1}
        }
      ]
    },
    [output]
  );
  expect(history[0].dataset).toBeUndefined();
  expect(history[0].inputVersions).toBeUndefined();
  expect(history[0].retainedFindings).toBeUndefined();
  expect(describeRun(history[0], input).findings).toBeUndefined();
  expect(describeFindings(output, 'global-spatial')?.tests).toBeUndefined();

  const tests = [{Test: 'Moran’s I', Statistic: 0.6}];
  const summary = [{label: 'Features', value: 1}];
  const dataset = {...output, table: tests, summary};
  expect(describeRun({...record, outputId: output.id, dataset}, input).findings).toEqual({
    summary,
    tests,
    totalTestRows: 1
  });
  expect(
    describeRun({...record, toolId: 'extract', outputId: output.id, dataset}, input).findings?.tests
  ).toBeUndefined();
});

test('findings expose the actual engine and hide raster metadata even after dataset eviction', () => {
  const {record, input} = publishedRegression(6);
  const summary = [
    {label: 'Engine', value: 'CPU'},
    {label: 'R²', value: 1}
  ];
  const metadata = [
    {label: 'grid', value: '{"width":1,"height":1}'},
    {label: 'float32Fields', value: '["value"]'},
    {label: 'float32Rows', value: '{"value":[0]}'}
  ];
  const dataset = {...record.dataset!, summary: [...metadata, ...summary]};
  const run = {...record, dataset, outputId: undefined};
  const history = recordRuns(
    [],
    Array.from({length: 7}, (_, index) => ({...run, id: String(index)}))
  );
  expect(history[6].dataset).toBeUndefined();
  expect(describeRun(history[6], input)).toMatchObject({engine: 'CPU', findings: {summary}});
  expect(describeFindings(dataset)?.summary).toEqual(summary);
  expect(dataset.summary.slice(0, metadata.length)).toEqual(metadata);
});

function publishedRegression(featureCount: number) {
  const tool = processingTools.find(item => item.id === 'regression')!;
  const table = [
    {Term: 'Intercept', Estimate: 3},
    {Term: 'x', Estimate: 2}
  ];
  const summary = [
    {label: 'Engine', value: 'CPU'},
    {label: 'R²', value: 1}
  ];
  const dataset: MapDataset = {
    name: 'Regression result',
    features: Array<MapFeature>(featureCount).fill(point(0, {})),
    table,
    summary
  };
  const source = createLayer({name: 'Observations', features: [point(0, {})]}, 'source');
  const output = createLayer(dataset, 'output');
  const layers = [source, output];
  const record: RunRecord = {
    id: 'regression-run',
    toolId: tool.id,
    source: source.name,
    layerId: source.id,
    outputId: output.id,
    engine: 'CPU',
    inputVersions: captureRunInputs(tool, source, {}, () => undefined),
    dataset,
    inputCount: source.count,
    outputCount: output.count,
    date: 1,
    milliseconds: 1,
    values: {}
  };
  return {record, input: getToolInput(output, layers), layers, findings: {summary, tests: table}};
}

test('both findings requests still see a published result after six newer runs', () => {
  const {record, input, layers, findings} = publishedRegression(6);
  const newer = Array.from({length: 6}, (_, index) => ({
    ...record,
    id: 'newer-' + index,
    outputId: undefined,
    date: record.date + index + 1
  }));
  const history = recordRuns(recordRuns([], [record]), newer);
  expect(history).toHaveLength(7);
  expect(history[6].dataset).toBeUndefined();
  for (const args of [{}, {runId: record.id}]) {
    expect(readAssistantData('read_analysis_findings', input, args, history, true)).toMatchObject({
      engine: 'CPU',
      findings
    });
  }

  const sourceOnly = getToolInput(layers[0], [layers[0]]);
  expect(
    readAssistantData('read_analysis_findings', sourceOnly, {runId: record.id}, history, true)
  ).toMatchObject({engine: 'CPU', findings});

  const saved = saveProcessing({pinned: [], history}, layers);
  expect(saved.history[6]).not.toHaveProperty('dataset');
  expect(saved.history[6]).not.toHaveProperty('inputVersions');
  expect(saved.history[6]).not.toHaveProperty('retainedFindings');
  const restored = readProcessing(JSON.parse(JSON.stringify(saved)), layers).history;
  expect(
    readAssistantData('read_analysis_findings', input, {runId: record.id}, restored, true)
  ).toHaveProperty('findings', undefined);
});

test.each([
  180000, 180001
])('published findings survive the result retention budget (%i features)', featureCount => {
  const {record, input, findings} = publishedRegression(featureCount);
  const history = recordRuns([], [record]);
  expect(Boolean(history[0].dataset)).toBe(featureCount === 180000);
  expect(readAssistantData('read_analysis_findings', input, {}, history, true)).toMatchObject({
    findings
  });
});
