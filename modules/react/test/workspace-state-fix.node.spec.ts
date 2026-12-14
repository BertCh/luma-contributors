// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as arrow from 'apache-arrow';
import {expect, test} from 'vitest';
import {parseGeoJsonFeatures, type MapFeature} from '../src/map/features';
import {
  createWorkspaceState,
  indexWorkspaceTimeRows,
  reduceWorkspace
} from '../src/workspace/controller';
import {readImport} from '../src/workspace/import-file';
import {runMapAnalysis} from '../src/workspace/operations';
import {loadMapProject, saveMapProject, type MapViewSettings} from '../src/workspace/project';
import {
  createLayer,
  DEFAULT_FILTERS,
  filterRows,
  loadLayers,
  saveLayers,
  type Filters
} from '../src/workspace/session';
import type {RunRecord} from '../src/workspace/processing/history';

const view: MapViewSettings = {
  camera: {longitude: 0, latitude: 0, zoom: 4},
  basemap: 'Light',
  showLabels: true,
  showGrid: false,
  comparison: '',
  split: 0.5
};

function point(properties: MapFeature['properties'] = {}): MapFeature {
  return {type: 'Feature', properties, geometry: {type: 'Point', coordinates: [0, 0]}};
}

test('structured attributes survive feature labels and reducer search', () => {
  const features = parseGeoJsonFeatures(
    JSON.stringify({
      type: 'FeatureCollection',
      features: [
        point({name: {toString: null, nested: [{constructor: 'label text'}]}}),
        point({name: 'Ordinary label', notes: {toString: null, valueOf: 'nested text'}})
      ]
    })
  );
  const state = createWorkspaceState([{name: 'Structured', features}]);
  expect(state.present.layers[0].labels[0]).toContain('label text');
  const search = (query: string) =>
    reduceWorkspace(state, {type: 'filter', id: '1', change: {query}}).present.rows;
  expect(search('nested text')).toEqual([1]);
  expect(search('no match')).toEqual([]);
});

test('free-text search preserves long property and feature ID suffixes through restore', () => {
  const {present} = createWorkspaceState([
    {
      name: 'Descriptions',
      features: [
        point({notes: 'a'.repeat(2048) + 'tail'}),
        {...point({name: 'Main'}), id: 'b'.repeat(2048) + 'tail'}
      ]
    }
  ]);
  const filters = {...DEFAULT_FILTERS, query: 'tail'};
  expect(filterRows(present.layers[0], filters)).toEqual([0, 1]);
  const restored = loadMapProject(saveMapProject({...present, filters, selected: 0}, view));
  expect(restored.rows).toEqual([0, 1]);
  expect(restored.selected).toBe(0);
});

test('a project rejects extraneous and incorrectly typed attribute operands', () => {
  const {present} = createWorkspaceState([{name: 'Places', features: [point({notes: 'site'})]}]);
  const document = JSON.parse(saveMapProject(present, view));
  for (const rule of [
    {field: 'notes', operator: 'missing', value: {toString: null}},
    {field: 'notes', operator: 'present', value: null},
    {field: 'notes', operator: 'equals', value: 1},
    {field: 'notes', operator: 'present', unexpected: 1}
  ]) {
    document.filters.attributes = {match: 'all', rules: [rule]};
    expect(() => loadMapProject(JSON.stringify(document))).toThrow('Invalid project filters.');
  }
});

function sparseFeatures(count: number) {
  return Array.from({length: count}, (_, index) => point({[`attribute${index}`]: index}));
}

test('layer creation and both document types reject sparse cross-products', () => {
  const features = sparseFeatures(2100);
  const name = 'Sparse survey';
  const {present} = createWorkspaceState([{name, features: [point()]}]);
  const project = JSON.parse(saveMapProject(present, view));
  project.map.layers[0].features = features;
  expect(() => createLayer({name, features}, 'sparse')).toThrow(/Sparse survey.*8,000,000-cell/);
  expect(() => loadLayers(JSON.stringify(project.map))).toThrow(/Sparse survey.*8,000,000-cell/);
  expect(() => loadMapProject(JSON.stringify(project))).toThrow(/Sparse survey.*8,000,000-cell/);
});

test('project restore checks the aggregate cell budget before building any layer', () => {
  const {present} = createWorkspaceState([{name: 'Survey', features: [point()]}]);
  const document = JSON.parse(saveMapProject(present, view));
  const features = sparseFeatures(1700);
  document.map.layers = Array.from({length: 3}, (_, index) => ({
    ...document.map.layers[0],
    name: `Survey ${index}`,
    features
  }));
  const allocateId = () => {
    throw new Error('Layers were constructed before preflight.');
  };
  expect(() => loadMapProject(JSON.stringify(document), allocateId)).toThrow(/16,000,000-cell/);
});

test('the writers refuse individually valid layers that exceed the document cell budget together', () => {
  const layer = createLayer({name: 'Sparse survey', features: sparseFeatures(1700)}, 'source');
  expect(loadLayers(saveLayers([layer]))[0].count).toBe(layer.count);
  const layers = [layer, {...layer, id: 'copy-1'}, {...layer, id: 'copy-2'}];
  expect(() => saveLayers(layers)).toThrow(/16,000,000-cell/);
  expect(() =>
    saveMapProject({layers, active: layer.id, filters: DEFAULT_FILTERS, selected: null}, view)
  ).toThrow(/16,000,000-cell/);
});

test('both writers check UTF-8 size before returning a document', () => {
  const notes = 'é'.repeat(32 * 1024 * 1024);
  const {present} = createWorkspaceState([{name: 'Notes', features: [point({notes})]}]);
  expect(() => saveLayers(present.layers)).toThrow(/64 MiB/);
  expect(() => saveMapProject(present, view)).toThrow(/64 MiB/);
});

test('adjacent Arrow identifier strings stay distinct and ordinary decimals stay numeric', async () => {
  const arrowTable = arrow.tableFromArrays({
    lon: [0, 1, 2, 3, 4, 5],
    lat: [0, 1, 2, 3, 4, 5],
    identifier: [
      9007199254740992n,
      9007199254740993n,
      -9007199254740992n,
      -9007199254740993n,
      7n,
      -2n
    ],
    measurement: ['1.1', '1.25', '1.1', '1.25', '1.1', '1.25']
  });
  const file = new File([new Uint8Array(arrow.tableToIPC(arrowTable))], 'survey.arrow');
  const {features} = await readImport({file, mapping: {}}, () => {});
  const unsafeOnly = createLayer({name: 'Survey', features: features.slice(0, 4)}, 'unsafe');
  expect(unsafeOnly.columns).toEqual([{key: 'measurement', values: [1.1, 1.25, 1.1, 1.25]}]);
  expect(filterRows(unsafeOnly, {query: '-9007199254740993'})).toEqual([3]);
  await expect(runMapAnalysis(unsafeOnly, {type: 'rank', field: 'identifier'})).rejects.toThrow(
    /Unknown numeric field/
  );
  const mixed = createLayer({name: 'Survey', features}, 'survey');
  const field = 'identifier';
  expect(mixed.columns.find(column => column.key === field)?.values).toEqual([
    NaN,
    NaN,
    NaN,
    NaN,
    7,
    -2
  ]);
  expect(
    filterRows(mixed, {
      attributes: {match: 'all', rules: [{field, operator: 'atMost', value: 9007199254740992}]}
    })
  ).toEqual([4, 5]);
  expect(
    filterRows(mixed, {
      attributes: {match: 'all', rules: [{field, operator: 'atLeast', value: -9007199254740992}]}
    })
  ).toEqual([4, 5]);
  expect(
    filterRows(mixed, {
      attributes: {
        match: 'any',
        rules: [
          {field, operator: 'between', value: [-2, 0]},
          {field, operator: 'equals', value: '9007199254740993'}
        ]
      }
    })
  ).toEqual([1, 5]);
});

test('reducer snapshots own filter sets, bounds and rule operands through undo and save', () => {
  let state = createWorkspaceState([
    {name: 'Places', features: [point({year: 1}), point({year: 2})]}
  ]);
  const spatial = new Set([0]);
  const focus = {label: 'Original focus', indices: new Set([0])};
  const range: [number, number] = [1, 1];
  const time: [number, number] = [1, 1];
  const rule = {field: 'year', operator: 'between' as const, value: [1, 1] as [number, number]};
  const rules = [rule];
  state = reduceWorkspace(state, {
    type: 'filter',
    id: '1',
    change: {
      spatial,
      focus,
      time,
      timeField: 'year',
      range,
      attributes: {rules, match: 'all'}
    }
  });
  state = reduceWorkspace(state, {type: 'select', id: '1', row: 0});
  state = reduceWorkspace(state, {type: 'rename', id: '1', name: 'Renamed'});
  spatial.clear();
  focus.label = 'Changed';
  focus.indices.clear();
  range[0] = 2;
  time[0] = 2;
  rule.field = 'changed';
  rule.value[0] = 2;
  rules.length = 0;
  state = reduceWorkspace(state, {type: 'undo'});
  const restored = loadMapProject(saveMapProject(state.present, view));
  expect(restored.rows).toEqual([0]);
  expect(restored.selected).toBe(0);
  expect(restored.filters.focus?.label).toBe('Original focus');
  expect(restored.filters.attributes?.rules).toEqual([
    {field: 'year', operator: 'between', value: [1, 1]}
  ]);
});

test('missing saved style fields are rejected and extracts with missing values use solid color', async () => {
  const state = createWorkspaceState([
    {
      name: 'Census',
      features: [point({income: 3, population: 5}), point({income: null, population: 42})]
    }
  ]);
  const {present} = state;
  const source = present.layers[0];
  expect(source.style.field).toBe('income');
  const rejected = reduceWorkspace(state, {
    type: 'style',
    id: source.id,
    style: {...source.style, field: 'missing income'}
  });
  expect(rejected.present).toBe(state.present);
  expect(rejected.styleError).toMatch(/missing income/);
  const subset = createLayer(await runMapAnalysis(source, {type: 'extract'}, [1]), 'subset');
  expect(subset.style.field).toBe('');
  expect(subset.encoding.classes).toMatchObject([{label: 'All features', count: 1}]);
  const document = JSON.parse(saveMapProject(present, view));
  document.map.layers[0].style.field = 'missing income';
  document.filters.range = [0, 10];
  expect(() => loadMapProject(JSON.stringify(document))).toThrow(/Census.*missing income/);
});

test('unnamed numeric fields remain available for analysis but never become the default style', () => {
  const mixed = createLayer({name: 'Mixed fields', features: [point({'': 2, score: 3})]}, 'mixed');
  expect(mixed.columns.map(column => column.key)).toEqual(['', 'score']);
  expect(mixed.style.field).toBe('score');

  const unnamed = createLayer({name: 'Unnamed fields', features: [point({'': 2})]}, 'unnamed');
  expect(unnamed.style.field).toBe('');
  expect(unnamed.encoding.classes).toMatchObject([{label: 'All features', count: 1}]);
});

test('project style restore requires every key and reports the shared style limit', () => {
  const {present} = createWorkspaceState([{name: 'Places', features: [point({score: 1})]}]);
  const document = JSON.parse(saveMapProject(present, view));
  const style = document.map.layers[0].style;
  style.classes = 10;
  expect(() => loadMapProject(JSON.stringify(document))).toThrow(
    /Classes must be an integer from 2 to 9/
  );
  style.classes = 7;
  delete style.outline;
  expect(() => loadMapProject(JSON.stringify(document))).toThrow('Invalid map style.');
});

test('a host style with over-budget natural breaks keeps the working encoding and history', () => {
  const initial = createWorkspaceState([{name: 'Places', features: [point({score: 1})]}]);
  const [layer] = initial.present.layers;
  // Use a dense classification input without constructing a feature object for every value.
  const costly = {key: 'costly', values: Array.from({length: 1_000_001}, (_, row) => row)};
  const withCandidate = {
    ...initial,
    present: {...initial.present, layers: [{...layer, columns: [...layer.columns, costly]}]}
  };
  const renamed = reduceWorkspace(withCandidate, {type: 'rename', id: layer.id, name: 'Renamed'});
  const state = reduceWorkspace(renamed, {type: 'undo'});
  const rejected = reduceWorkspace(state, {
    type: 'style',
    id: layer.id,
    style: {...layer.style, field: costly.key, method: 'natural', classes: 9}
  });
  expect(rejected.styleError).toMatch(/Natural breaks exceed/);
  expect(rejected.present).toBe(state.present);
  expect(rejected.past).toBe(state.past);
  expect(rejected.future).toBe(state.future);
  const resized = reduceWorkspace(rejected, {
    type: 'style',
    id: layer.id,
    style: {...layer.style, size: 8}
  });
  expect(resized.present.layers[0].style.size).toBe(8);
  expect(resized.styleError).toBeUndefined();
});

test('CPU time brushes reuse predicates and timestamps while preserving original row order', () => {
  let predicateReads = 0;
  let timeReads = 0;
  const times = [3, 1, 3, NaN, 2, 2, ...Array<number>(100).fill(10)];
  const features = times.map((time, row) =>
    point({
      observed: time,
      get notes() {
        predicateReads++;
        return row === 4 ? 'omit' : 'retain';
      }
    })
  );
  const layer = createLayer({name: 'Observations', features}, 'source');
  const values = new Proxy(layer.columns[0].values, {
    get(target, key, receiver) {
      if (typeof key === 'string' && /^\d+$/.test(key)) timeReads++;
      return Reflect.get(target, key, receiver);
    }
  });
  let state = reduceWorkspace(createWorkspaceState([]), {
    type: 'add',
    layer: {...layer, columns: [{key: 'observed', values}]}
  });
  predicateReads = 0;
  const apply = (change: Partial<Filters>) => {
    state = reduceWorkspace(state, {type: 'filter', id: layer.id, change});
    return state.present.rows;
  };
  expect(apply({query: 'retain', timeField: 'observed', time: [2, 3]})).toEqual([0, 2, 5]);
  expect(predicateReads).toBe(times.length);
  expect(timeReads).toBe(times.length - 1);
  expect(apply({time: [1, 1]})).toEqual([1]);
  expect(apply({time: [3, 3]})).toEqual([0, 2]);
  expect(predicateReads).toBe(times.length);
  expect(timeReads).toBe(times.length - 1);
  expect(apply({query: 'omit', time: [2, 2]})).toEqual([4]);
  expect(predicateReads).toBe(2 * times.length);
  expect(timeReads).toBe(times.length);
});

test('saved time filters honor the explicitly chosen numeric field', () => {
  const {present} = createWorkspaceState([
    {
      name: 'Survey',
      features: [point({t: 1, year: 2025}), point({t: 2, year: 2024})]
    }
  ]);
  const filters = {...DEFAULT_FILTERS, timeField: 't', time: [1, 1] as const};
  const restored = loadMapProject(saveMapProject({...present, filters, selected: 0}, view));
  expect(restored.filters.timeField).toBe('t');
  expect(restored.rows).toEqual([0]);
  expect(restored.selected).toBe(0);
});

test('marked ranges share inclusive attribute membership and survive restoring their original bounds', () => {
  const rounded = Math.fround(0.1);
  const {present} = createWorkspaceState([
    {
      name: 'Samples',
      style: {field: 'sample'},
      summary: [{label: 'float32Fields', value: '["sample"]'}],
      features: [
        point({ordinary: rounded, sample: rounded, '': -1}),
        point({ordinary: 0.1, sample: 0, '': 100})
      ]
    }
  ]);
  const [layer] = present.layers;
  const range = [0, 0.1] as const;
  expect(filterRows(layer, {range})).toEqual([0, 1]);
  expect(
    filterRows(layer, {
      attributes: {match: 'all', rules: [{field: 'sample', operator: 'between', value: range}]}
    })
  ).toEqual([0, 1]);
  expect(filterRows(layer, {timeField: 'sample', time: range})).toEqual([0, 1]);
  const filters = {...DEFAULT_FILTERS, range};
  const restored = loadMapProject(saveMapProject({...present, filters, selected: 0}, view));
  expect(restored.filters.range).toEqual(range);
  expect(restored.rows).toEqual([0, 1]);
  expect(restored.selected).toBe(0);
  expect(filterRows({...layer, style: {...layer.style, field: ''}}, {range})).toEqual([0, 1]);
  const solid = createLayer(
    {
      name: 'Solid samples',
      style: {field: ''},
      features: layer.features,
      summary: [{label: 'grid', value: JSON.stringify({float32Bands: ['ordinary']})}]
    },
    'solid'
  );
  expect(filterRows(solid, {range})).toEqual([0, 1]);
});

test('numeric ranges and timeline keep identical values across cell markers in source order', () => {
  const original = Math.fround(0.7);
  const state = createWorkspaceState([
    {
      name: 'Sparse grid',
      summary: [
        {
          label: 'grid',
          value: JSON.stringify({
            width: 4,
            height: 1,
            spacing: [1, 1],
            firstCenter: [0, 0],
            float32Cells: {score: [3]}
          })
        }
      ],
      features: [
        [0, 0.7],
        [1, original],
        [3, original]
      ].map(([longitude, score]) => ({
        type: 'Feature',
        properties: {score},
        geometry: {type: 'Point', coordinates: [longitude, 0]}
      }))
    }
  ]);
  const {present} = state;
  const filters = {...DEFAULT_FILTERS, range: [0.7, 1] as const};
  const [layer] = present.layers;
  expect(filterRows(layer, filters)).toEqual([0, 1, 2]);
  expect(
    filterRows(layer, {
      attributes: {
        match: 'all',
        rules: [{field: 'score', operator: 'between', value: filters.range}]
      }
    })
  ).toEqual([0, 1, 2]);
  const time = {timeField: 'score', time: [0.7, 1] as const};
  expect(filterRows(layer, time)).toEqual([0, 1, 2]);
  const indexed = indexWorkspaceTimeRows(layer, present.rows, 'score');
  expect(indexed(time.time)).toEqual([0, 1, 2]);
  expect(indexed([0, 1])).toEqual([0, 1, 2]);
  expect(indexed(time.time)).toEqual([0, 1, 2]);
  const filtered = reduceWorkspace(state, {type: 'filter', id: layer.id, change: time});
  expect(filtered.present.rows).toEqual([0, 1, 2]);
  const restoredTime = loadMapProject(saveMapProject({...filtered.present, selected: 2}, view));
  expect(restoredTime.rows).toEqual([0, 1, 2]);
  expect(restoredTime.selected).toBe(2);
  expect(loadMapProject(saveMapProject({...present, filters, selected: 0}, view)).rows).toEqual([
    0, 1, 2
  ]);
});

test('genuine date columns keep millisecond bounds even if a numeric field shares their name', () => {
  const observed = '2024-07-01T00:00:00.123Z';
  const timestamp = Date.parse(observed);
  const {present} = createWorkspaceState([
    {
      name: 'Dated observations',
      summary: [{label: 'float32Fields', value: '["observed"]'}],
      features: [
        point({observed}),
        point({observed: '2024-07-01T00:00:00.124Z'}),
        point({observed: 0})
      ]
    }
  ]);
  const time = [timestamp, timestamp] as const;
  const filters = {...DEFAULT_FILTERS, timeField: 'observed', time};
  const [layer] = present.layers;
  expect(filterRows(layer, filters)).toEqual([0]);
  expect(indexWorkspaceTimeRows(layer, present.rows, 'observed')(time)).toEqual([0]);
  expect(loadMapProject(saveMapProject({...present, filters, selected: 0}, view)).selected).toBe(0);
});

test('invalid host styles leave the active snapshot and both history stacks intact', () => {
  const initial = createWorkspaceState([{name: 'Places', features: [point({score: 1})]}]);
  const renamed = reduceWorkspace(initial, {type: 'rename', id: '1', name: 'Stations'});
  const revised = reduceWorkspace(renamed, {type: 'rename', id: '1', name: 'Survey'});
  const state = reduceWorkspace(revised, {type: 'undo'});
  const [layer] = state.present.layers;
  expect(state.past).toHaveLength(1);
  expect(state.future).toHaveLength(1);
  for (const [change, message] of [
    [{opacity: 2}, /Opacity/],
    [{size: 0}, /Size/],
    [{classes: 10}, /Classes/],
    [{color: 'orange'}, /Color/]
  ] as const) {
    const rejected = reduceWorkspace(state, {
      type: 'style',
      id: layer.id,
      style: {...layer.style, ...change}
    });
    expect(rejected.styleError).toMatch(message);
    expect(rejected.present).toBe(state.present);
    expect(rejected.past).toBe(state.past);
    expect(rejected.future).toBe(state.future);
    expect(loadMapProject(saveMapProject(rejected.present, view)).layers[0].style).toEqual(
      layer.style
    );
  }
});

test('extended ISO years from typed dates remain filterable after saving a project', () => {
  const ancient = '-000001-01-01T00:00:00.000Z';
  const future = '+010000-01-01T00:00:00.000Z';
  const invalid = '+010000-02-30T00:00:00.000Z';
  const {present} = createWorkspaceState([
    {
      name: 'Dates',
      features: [point({observed: ancient}), point({observed: future}), point({observed: invalid})]
    }
  ]);
  expect(present.layers[0].dates[0].values).toEqual([Date.parse(ancient), Date.parse(future), NaN]);
  const filters = {
    ...DEFAULT_FILTERS,
    timeField: 'observed',
    time: [Date.parse(future), Date.parse(future)] as const
  };
  expect(loadMapProject(saveMapProject({...present, filters, selected: 1}, view)).rows).toEqual([
    1
  ]);
});

test('drawing identity survives duplicates, misleading source metadata and project restore', () => {
  const initial = createWorkspaceState([
    {name: 'Derived result', source: 'Map drawing', features: [point()]}
  ]);
  const drawn = reduceWorkspace(initial, {type: 'draw', id: 'sketch', feature: point()});
  expect(drawn.present.layers.map(layer => [layer.id, layer.count])).toEqual([
    ['sketch', 1],
    ['1', 1]
  ]);
  const copy = createLayer({...drawn.present.layers[0], name: 'Sketches copy'}, 'copy');
  const copied = reduceWorkspace(drawn, {type: 'add', layer: copy});
  const restored = loadLayers(saveLayers(copied.present.layers));
  const replaced = reduceWorkspace(copied, {type: 'restore', layers: restored, generation: 1});
  const appended = reduceWorkspace(replaced, {type: 'draw', id: 'new', feature: point()});
  expect(appended.present.layers.map(layer => [layer.name, layer.count])).toEqual([
    ['Sketches', 2],
    ['Sketches copy', 1],
    ['Derived result', 1]
  ]);
});

test('public layers can be cloned and metadata edits keep the input revision', () => {
  const state = createWorkspaceState([{name: 'Places', features: [point({score: 1})]}]);
  const [layer] = state.present.layers;
  expect(structuredClone(layer)).toEqual(layer);
  const styled = reduceWorkspace(state, {
    type: 'style',
    id: layer.id,
    style: {...layer.style, size: 8}
  });
  const hidden = reduceWorkspace(styled, {type: 'toggle', id: layer.id});
  expect(hidden.present.layers[0].dataVersion).toBe(layer.dataVersion);
});

test('an over-budget drawing keeps the restored sketch and allows a subsequent valid append', () => {
  const {present} = createWorkspaceState([{name: 'Sketches', features: [point()]}]);
  const document = JSON.parse(saveLayers(present.layers));
  document.layers[0].isSketch = true;
  document.layers[0].features = Array.from({length: 8000}, (_, row) =>
    point(row < 499 ? {[`attribute${row}`]: 'text'} : {})
  );
  const restored = reduceWorkspace(createWorkspaceState([]), {
    type: 'restore',
    generation: 1,
    layers: loadLayers(JSON.stringify(document))
  });
  const rejected = reduceWorkspace(restored, {
    type: 'draw',
    id: 'new',
    feature: point({name: 'Site'})
  });
  expect(rejected.drawError).toMatch(/Sketches.*8,000,000-cell/);
  expect(rejected.present).toBe(restored.present);
  expect(rejected.past).toBe(restored.past);
  const drawn = reduceWorkspace(rejected, {type: 'draw', id: 'new', feature: point()});
  expect(drawn.present.layers[0].count).toBe(8001);
  expect(drawn.drawError).toBeUndefined();
});

test('undo and redo retain processing history but detach rows from incompatible sketch revisions', async () => {
  let state = createWorkspaceState([]);
  state = reduceWorkspace(state, {type: 'draw', id: 'sketch', feature: point({score: 1})});
  state = reduceWorkspace(state, {type: 'draw', id: 'unused', feature: point({score: 2})});
  state = reduceWorkspace(state, {type: 'filter', id: 'sketch', change: {spatial: new Set([1])}});
  const layer = state.present.layers[0];
  const result = createLayer(
    await runMapAnalysis(layer, {type: 'extract'}, state.present.rows),
    'result'
  );
  state = reduceWorkspace(state, {type: 'add', layer: result, sourceId: layer.id});
  const record: RunRecord = {
    id: 'run',
    toolId: 'extract',
    source: 'Sketches',
    layerId: layer.id,
    outputId: 'result',
    inputCount: 1,
    engine: 'CPU',
    rows: [1],
    outputCount: 1,
    values: {},
    milliseconds: 1,
    date: 1
  };
  state = reduceWorkspace(state, {type: 'processing', update: {history: [record], pinned: []}});
  state = reduceWorkspace(state, {type: 'undo'});
  expect(state.present.processing.history[0].layerId).toBe('sketch');
  state = reduceWorkspace(state, {type: 'undo'});
  expect(state.present.processing.history[0]).toMatchObject({layerId: '', rows: [1]});
  expect(loadMapProject(saveMapProject(state.present, view)).processing.history[0]).toMatchObject({
    layerId: '',
    engine: 'CPU',
    rows: [1]
  });
  state = reduceWorkspace(state, {
    type: 'processing',
    update: previous => ({...previous, pinned: ['extract']})
  });
  state = reduceWorkspace(state, {type: 'redo'});
  expect(state.present.processing.pinned).toEqual(['extract']);
  expect(state.present.processing.history[0]).toMatchObject({layerId: 'sketch', rows: [1]});
  state = reduceWorkspace(state, {type: 'draw', id: 'unused', feature: point({score: 3})});
  expect(state.present.processing.history[0].layerId).toBe('');
});
