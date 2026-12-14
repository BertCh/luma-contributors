// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {createWorkspaceState, reduceWorkspace} from '../src/workspace/controller';
import {saveMapProject, loadMapProject} from '../src/workspace/project';
import {getInputKind, createLayer, saveLayers, loadLayers} from '../src/workspace/session';
import {
  getToolDefaults,
  getToolIssue,
  processingTools,
  runTool
} from '../src/workspace/processing/registry';
import {networkSamples} from '../src/workspace/processing/network';
import {motionSamples} from '../src/workspace/processing/motion';
import {rasterSample} from '../src/workspace/processing/raster';
import {
  captureRunInputs,
  getSourceRevision,
  getReplaySource,
  matchesRunSource,
  recordRuns,
  type RunRecord
} from '../src/workspace/processing/history';
import {
  executePipeline,
  preparePipeline,
  workflowHistory
} from '../src/workspace/processing/pipeline';

test('published reports round-trip without allowing nested cells as display values', () => {
  const summary = [{label: 'Matched rows', value: 3}];
  const table = [{name: 'Downtown', mean: 5, missing: null}];
  const text = saveLayers([{...layers[0], summary, table}]);
  expect(loadLayers(text)[0]).toMatchObject({summary, table});
  const document = JSON.parse(text);
  document.layers[0].table[0].mean = {nested: true};
  expect(() => loadLayers(JSON.stringify(document))).toThrow(/analysis table/);
  document.layers[0].summary[0].value = [];
  expect(() => loadLayers(JSON.stringify(document))).toThrow(/layer summary/);
});

function operation(id: string) {
  return processingTools.find(item => item.id === id)!;
}
const layers = [...networkSamples, rasterSample, ...motionSamples].map((data, index) =>
  createLayer(data, 'local-' + index)
);

test('every tool has a stable identity, declared choices and valid lookups for every sample', () => {
  expect(new Set(processingTools.map(tool => tool.id)).size).toEqual(processingTools.length);
  for (const tool of processingTools) {
    const keys = tool.fields.map(field => field.key);
    expect(new Set(keys).size, tool.id).toEqual(keys.length);
    for (const field of tool.fields) {
      if (field.from) expect(keys.slice(0, keys.indexOf(field.key)), tool.id).toContain(field.from);
      if (field.when)
        expect(keys.slice(0, keys.indexOf(field.key)), tool.id).toContain(field.when.key);
      if (field.type === 'select') expect(field.options?.length, tool.id).toBeGreaterThan(0);
    }
    for (const layer of layers) {
      const input = {
        layer,
        layers,
        kind: layer.kind,
        rows: layer.features.map((_, index) => index)
      };
      const values = getToolDefaults(tool, input);
      expect(() => getToolIssue(tool, input, values), tool.id).not.toThrow();
    }
  }
});

test('network default bindings distinguish clinic and household layers, and a closure changes access', async () => {
  const layer = layers[0];
  const input = {layer, layers, kind: layer.kind, rows: layer.features.map((_, index) => index)};
  const tool = operation('network-disruption');
  const values = getToolDefaults(tool, input);
  expect(values).toMatchObject({
    facilities: layers[1].id,
    demand: layers[2].id,
    closure: 'closed',
    oneWay: 'oneWay'
  });
  expect(getToolIssue(tool, input, values)).toBeUndefined();
  const result = await runTool(tool, {...input, values, signal: new AbortController().signal});
  expect(result.features).toHaveLength(layers[2].count);
  expect(getToolIssue(tool, input, {...values, demand: 'gone'})).toMatch(/Demand/);
});

test('eligibility follows mixed row subsets, with distinct optional field and canceled run behavior', async () => {
  const layer = createLayer(
    {name: 'Mixed', features: [layers[0].features[0], ...layers[2].features]},
    'mixed'
  );
  const rows = [1, 2, 3, 4];
  const input = {layer, layers: [layer], rows, kind: getInputKind(layer, rows)};
  expect(input.kind).toBe('point');
  const tool = operation('density-surface');
  const values = getToolDefaults(tool, input);
  expect(getToolIssue(tool, input, values)).toBeUndefined();
  expect(values['weight']).toBe('');
  expect(getToolIssue(tool, {...input, rows: []})).toMatch(/filters/);
  expect(getToolIssue(tool, {...input, kind: 'mixed'})).toMatch(/point/);
  expect(getToolIssue(tool, input, {...values, resolution: 2})).toMatch(/at least/);
  await expect(
    runTool(tool, {...input, values, signal: AbortSignal.abort()})
  ).rejects.toMatchObject({name: 'AbortError'});
});

test('run settings survive project reload with new IDs, duplicate names, bounded previews and undo', () => {
  const state = createWorkspaceState(networkSamples);
  const [first, second, third] = state.present.layers;
  const record: RunRecord = {
    id: 'sample',
    source: first.name,
    layerId: first.id,
    sourceRevision: getSourceRevision(first),
    engine: 'CPU',
    inputCount: 2,
    outputCount: 20,
    rows: [1, 3],
    toolId: 'network-disruption',
    milliseconds: 23,
    date: 123,
    values: {facilities: second.id, demand: third.id},
    dataset: networkSamples[2]
  };
  const history = recordRuns(
    [],
    Array.from({length: 54}, (_, index) => ({...record, id: 'run-' + index}))
  );
  expect(history).toHaveLength(40);
  expect(history.filter(run => run.dataset)).toHaveLength(6);
  const renamed = reduceWorkspace(state, {type: 'rename', id: second.id, name: third.name});
  const processed = reduceWorkspace(renamed, {
    type: 'processing',
    update: {
      history,
      pinned: ['rank'],
      workflow: {type: 'luma-workflow', version: 1, name: 'Test', steps: []}
    }
  });
  expect(reduceWorkspace(processed, {type: 'undo'}).present.processing.history).toHaveLength(40);
  const text = saveMapProject(processed.present, {
    camera: {longitude: 0, latitude: 0, zoom: 5},
    basemap: 'Light',
    showLabels: true,
    showGrid: false,
    comparison: '',
    split: 0.5
  });
  let counter = 0;
  const restored = loadMapProject(text, () => String(++counter + 10));
  expect(restored.processing.workflow?.name).toBe('Test');
  expect(restored.processing.pinned).toEqual(['rank']);
  expect(restored.processing.history[0]).toMatchObject({
    layerId: '11',
    sourceRevision: record.sourceRevision,
    engine: 'CPU',
    values: {facilities: '12', demand: '13'},
    rows: [1, 3]
  });
  expect(restored.processing.history[0].dataset).toBeUndefined();
  const bad = JSON.parse(text);
  bad.processing.history[0].values.demand = '99';
  expect(() => loadMapProject(JSON.stringify(bad))).toThrow(/Unknown analysis layer/);
  bad.processing.history[0].values.demand = '2';
  bad.processing.history[0].rows = [1, 1];
  expect(() => loadMapProject(JSON.stringify(bad))).toThrow(/Invalid analysis row selection/);
});

test('undoing a drawing removes an incompatible run binding without losing the history', async () => {
  function draw(state: ReturnType<typeof createWorkspaceState>, value: number) {
    return reduceWorkspace(state, {
      type: 'draw',
      id: 'sketch',
      feature: {
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [value, value]},
        properties: {value}
      }
    });
  }
  let state = draw(draw(createWorkspaceState([]), 0), 1);
  state = reduceWorkspace(state, {
    type: 'filter',
    id: 'sketch',
    change: {focus: {label: 'Second sketch', indices: new Set([1])}}
  });
  const {rows, layers: inputLayers} = state.present;
  const [layer] = inputLayers;
  const dataset = await runTool(operation('extract'), {
    layer,
    layers: inputLayers,
    kind: layer.kind,
    rows,
    values: {},
    signal: new AbortController().signal,
    engine: 'CPU'
  });
  state = reduceWorkspace(state, {
    type: 'add',
    sourceId: layer.id,
    layer: createLayer(dataset, 'result')
  });
  const record: RunRecord = {
    id: 'extract-sketch',
    source: layer.name,
    layerId: layer.id,
    sourceRevision: getSourceRevision(layer),
    inputCount: 1,
    outputCount: 1,
    rows,
    toolId: 'extract',
    engine: 'CPU',
    milliseconds: 1,
    date: 1,
    values: {},
    outputId: 'result'
  };
  state = reduceWorkspace(state, {type: 'processing', update: {history: [record], pinned: []}});
  const view = {
    camera: {longitude: 0, latitude: 0, zoom: 5},
    basemap: 'Light',
    showLabels: true,
    showGrid: false,
    comparison: '',
    split: 0.5
  } as const;
  const oneUndo = reduceWorkspace(state, {type: 'undo'});
  const bound = loadMapProject(saveMapProject(oneUndo.present, view));
  expect(bound.processing.history[0]).toMatchObject({
    layerId: bound.layers[0].id,
    rows: [1],
    engine: 'CPU'
  });
  const twoUndos = reduceWorkspace(oneUndo, {type: 'undo'});
  const reopened = loadMapProject(saveMapProject(twoUndos.present, view));
  expect(reopened.processing.history[0]).toMatchObject({layerId: '', rows: [1], engine: 'CPU'});

  const fullRun = {...record, rows: undefined, inputCount: layer.count};
  const appended = draw(oneUndo, 2).present.layers[0];
  const replaced = createLayer(
    {
      ...layer,
      features: layer.features.map((feature, index) =>
        index === 0 ? {...feature, properties: {value: 20}} : feature
      )
    },
    layer.id
  );
  expect(matchesRunSource(fullRun, layer)).toBe(true);
  expect(matchesRunSource(fullRun, appended)).toBe(false);
  expect(matchesRunSource(fullRun, replaced)).toBe(false);
  // Saving also protects callers holding a detached snapshot whose controller has not rebound it.
  const stale = {...twoUndos.present, processing: {history: [record], pinned: []}};
  expect(loadMapProject(saveMapProject(stale, view)).processing.history[0].layerId).toBe('');
});

test('undoing a secondary drawing invalidates a published Nearest run across project reload', async () => {
  let state = createWorkspaceState([
    {
      name: 'Reading',
      features: [
        {type: 'Feature', geometry: {type: 'Point', coordinates: [10, 10]}, properties: {}}
      ]
    }
  ]);
  for (const value of [0, 9]) {
    state = reduceWorkspace(state, {
      type: 'draw',
      id: 'sketch',
      feature: {
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [value, value]},
        properties: {}
      }
    });
  }
  const [target, layer] = state.present.layers;
  const source = {layer, layers: state.present.layers, rows: [0], kind: layer.kind};
  const model = preparePipeline(source, [
    {
      toolId: 'nearest',
      engine: 'CPU',
      values: {target: target.id}
    }
  ]);
  const results = await executePipeline(source, model, new AbortController().signal, () => {});
  const dataset = results.get('step-1')!.layer;
  expect(dataset.features[0].properties['nearestIndex']).toBe(1);
  const output = createLayer(dataset, 'output');
  const history = workflowHistory(model, results, source.layers, source, [output]);
  state = reduceWorkspace(state, {type: 'add', layer: output});
  state = reduceWorkspace(state, {type: 'processing', update: {history, pinned: []}});
  const view = {
    camera: {longitude: 0, latitude: 0, zoom: 5},
    basemap: 'Light',
    showLabels: true,
    showGrid: false,
    comparison: '',
    split: 0.5
  } as const;
  const oneUndo = reduceWorkspace(state, {type: 'undo'});
  const text = saveMapProject(oneUndo.present, view);
  const restored = loadMapProject(text);
  const sourceAfterReload = restored.layers.find(item => item.name === layer.name)!;
  expect(getReplaySource(restored.processing.history[0], restored.layers)).toBe(sourceAfterReload);
  expect(restored.processing.history[0].bindingRevisions?.['target']).toMatch(/^[0-9a-f]{16}$/);
  const edited = JSON.parse(text);
  const savedTarget = edited.map.layers.find((item: {name: string}) => item.name === target.name);
  savedTarget.features[1].geometry.coordinates = [1, 1];
  const withEditedTarget = loadMapProject(JSON.stringify(edited));
  expect(withEditedTarget.processing.history[0].layerId).toBe('');
  const twoUndos = reduceWorkspace(oneUndo, {type: 'undo'});
  expect(
    getReplaySource(twoUndos.present.processing.history[0], twoUndos.present.layers)
  ).toBeUndefined();
  const reopened = loadMapProject(saveMapProject(twoUndos.present, view));
  expect(reopened.processing.history[0]).toMatchObject({
    layerId: '',
    source: 'Reading',
    inputCount: 1
  });
  expect(reopened.processing.history[0].bindingRevisions?.['target']).toBeNull();
});

test('reopening a point join preserves Rank replay and invalidates refresh in either direction', async () => {
  const state = createWorkspaceState([
    {
      name: 'Areas',
      features: [0, 2].map(west => ({
        type: 'Feature',
        geometry: {
          type: 'Polygon',
          coordinates: [
            [
              [west, 0],
              [west + 1, 0],
              [west + 1, 1],
              [west, 1],
              [west, 0]
            ]
          ]
        },
        properties: {}
      }))
    },
    {
      name: 'Sites',
      features: [0.25, 2.25, 2.75].map(longitude => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [longitude, 0.5]},
        properties: {}
      }))
    }
  ]);
  const [areas, sites] = state.present.layers;
  const signal = new AbortController().signal;
  const dataset = await runTool(operation('join'), {
    layer: areas,
    layers: [areas, sites],
    rows: [0, 1],
    kind: areas.kind,
    values: {target: sites.id},
    engine: 'CPU',
    signal
  });
  const counted = createLayer(dataset, 'counted');
  expect(counted.features.map(feature => feature.properties['count'])).toEqual([1, 2]);
  const layers = [counted, areas, sites];
  const makeRecord = (
    toolId: string,
    layer: typeof areas,
    values: RunRecord['values']
  ): RunRecord => ({
    id: toolId,
    toolId,
    source: layer.name,
    layerId: layer.id,
    values,
    inputCount: layer.count,
    outputCount: counted.count,
    milliseconds: 1,
    date: 1,
    inputVersions: captureRunInputs(operation(toolId), layer, values, id =>
      layers.find(item => item.id === id)
    )
  });
  const rank = makeRecord('rank', counted, {field: 'count'});
  const refreshFromAreas = makeRecord('join', counted, {target: sites.id});
  const refreshFromSites = makeRecord('join-areas', sites, {target: counted.id});
  expect(getReplaySource(refreshFromAreas, layers)).toBe(counted);
  expect(getReplaySource(refreshFromSites, layers)).toBe(sites);

  const project = saveMapProject(
    {
      ...state.present,
      layers,
      processing: {history: [rank, refreshFromAreas, refreshFromSites], pinned: []}
    },
    {
      camera: {longitude: 0, latitude: 0, zoom: 5},
      basemap: 'Light',
      showLabels: true,
      showGrid: false,
      comparison: '',
      split: 0.5
    }
  );
  const restored = loadMapProject(project);
  const [reopenedRank, ...reopenedRefreshes] = restored.processing.history;
  const layer = getReplaySource(reopenedRank, restored.layers);
  expect(layer?.features).toHaveLength(2);
  expect(layer?.features[0]).not.toHaveProperty('lumaPointJoinFields');
  expect(getSourceRevision(layer!)).toBe(getSourceRevision(counted));
  expect(reopenedRefreshes.map(record => record.layerId)).toEqual(['', '']);
  const ranked = await runTool(operation('rank'), {
    layer: layer!,
    layers: restored.layers,
    rows: [0, 1],
    kind: 'polygon',
    values: reopenedRank.values,
    engine: 'CPU',
    signal
  });
  expect(ranked.features.map(feature => feature.properties['Rank · count'])).toEqual([1, 2]);
});
