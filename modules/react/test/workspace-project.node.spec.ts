// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {parseMapFeatures} from '../src/map/features';
import {createWorkspaceState, reduceWorkspace} from '../src/workspace/controller';
import {loadMapProject, saveMapProject, type MapViewSettings} from '../src/workspace/project';
import {createLayer, DEFAULT_FILTERS, saveLayers} from '../src/workspace/session';

const sites = {
  name: 'Sites',
  features: parseMapFeatures(
    'lon,lat,name,rank,visits,day\n1,2,East,1,42,2024-03-01\n2,3,West,2,17,2024-04-01\n4,3,South,3,21,2024-05-01'
  )
};
const view: MapViewSettings = {
  camera: {longitude: 2.1, latitude: 3.2, zoom: 17.5},
  basemap: 'Paper',
  showGrid: true,
  showLabels: false,
  comparison: 'visits',
  split: 0.37
};
const snapshot = {
  layers: [{...createLayer(sites, 'a'), visible: false}, createLayer(sites, 'b')],
  active: 'b',
  selected: 1,
  filters: {
    ...DEFAULT_FILTERS,
    spatial: new Set([1, 2]),
    focus: {label: 'Result', indices: new Set([0, 1])},
    query: 'west',
    timeField: 'day',
    time: [Date.UTC(2024, 2, 1), Date.UTC(2024, 4, 1)] as const,
    range: [1, 3] as const,
    attributes: {match: 'all', rules: [{field: 'visits', operator: 'atLeast', value: 10}]} as const
  }
};
test('projects bind to the active layer by position and recompute row membership', () => {
  let counter = 100;
  const restored = loadMapProject(saveMapProject(snapshot, view), () => String(++counter));
  expect(restored.view).toEqual(view);
  expect(restored.active).toEqual('102');
  expect(restored.layers[0].visible).toBe(false);
  expect(restored.rows).toEqual([1]);
  expect(restored.filters).toEqual(snapshot.filters);
  expect(restored.selected).toEqual(1);
  expect(restored.layers[1].features).toEqual(sites.features);
  expect(
    loadMapProject(
      saveMapProject(
        {...snapshot, selected: null, filters: {...DEFAULT_FILTERS, spatial: new Set()}},
        view
      )
    ).rows
  ).toEqual([]);
  expect(() => loadMapProject(saveLayers(snapshot.layers))).toThrow(/project/);
});

test('a corrupt selection, filter, camera or style cannot enter the workspace', () => {
  const text = saveMapProject(snapshot, view);
  const document = JSON.parse(text);
  for (const change of [
    {version: 2},
    {activeIndex: 2},
    {selected: 0},
    {selected: '1'},
    ...[
      {range: [1, 0]},
      {timeField: 'unknown'},
      {category: 800},
      {spatial: [2.1]},
      {focus: {label: 'Result', indices: [-1]}},
      {attributes: {match: 'all', rules: [{operator: 'above', field: 'missing', value: 1}]}}
    ].map(filters => ({filters: {...document.filters, ...filters}})),
    ...[
      {camera: {...view.camera, latitude: 95}},
      {split: -1},
      {comparison: 'unknown'},
      {showGrid: 1},
      {basemap: 'unknown'}
    ].map(settings => ({view: {...view, ...settings}}))
  ])
    expect(() => loadMapProject(JSON.stringify({...document, ...change}))).toThrow();
  document.map.layers[0].style.opacity = 2;
  expect(() => loadMapProject(JSON.stringify(document))).toThrow(/style/);
});

test('multi-file imports and project loads each undo and redo in one edit', () => {
  const initial = createWorkspaceState([]);
  const batch = reduceWorkspace(initial, {type: 'batch', layers: snapshot.layers});
  expect(batch.present.layers).toHaveLength(2);
  const restored = reduceWorkspace(batch, {
    type: 'project',
    generation: 1,
    snapshot: loadMapProject(saveMapProject(snapshot, view))
  });
  const undo = reduceWorkspace(restored, {type: 'undo'});
  expect(undo.present).toBe(batch.present);
  expect(reduceWorkspace(undo, {type: 'undo'}).present).toBe(initial.present);
  expect(reduceWorkspace(undo, {type: 'redo'}).present.rows).toEqual([1]);
});

test('clearing a profile drill keeps the spatial gesture and other filters intact', () => {
  let state = createWorkspaceState([sites]);
  state = reduceWorkspace(state, {
    type: 'filter',
    id: '1',
    change: {
      spatial: new Set([1, 2]),
      focus: {label: 'Visitors', indices: new Set([0, 1])}
    }
  });
  expect(state.present.rows).toEqual([1]);
  state = reduceWorkspace(state, {type: 'filter', id: '1', change: {focus: null}});
  expect(state.present.rows).toEqual([1, 2]);
  state = reduceWorkspace(state, {type: 'filter', id: '1', change: DEFAULT_FILTERS});
  expect(state.present.rows).toEqual([0, 1, 2]);
});
