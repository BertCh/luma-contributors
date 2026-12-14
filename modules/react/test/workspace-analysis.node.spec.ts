// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement} from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import {expect, test} from 'vitest';
import {parseMapFeatures} from '../src/map';
import {createWorkspaceState, reduceWorkspace} from '../src/workspace/controller';
import {
  AnalysisWorkspace,
  AttributeFilter,
  calculateField,
  createDistanceBandWeights,
  createMapLayer,
  filterMapRows,
  runMapAnalysis,
  type AttributeQuery
} from '../src/workspace';

const sites = {
  name: 'Sites',
  features: parseMapFeatures(
    'lon,lat,code,name,cases,population,day\n0,0,001,North,6,30,2024-02-29 04:00\n1,1,002,South,,20,2024-02-30\n2,2,003,North East,4,0,2024-03-01T00:00+03:00\n3,3,004,West,2,10,2024-03-08'
  )
};
const sitesLayer = createMapLayer(sites, '1');

test('distance bands cross the date line, exclude self, and cap dense results', async () => {
  const features = parseMapFeatures(
    'lon,lat,value\n179.9,10,1\n-179.9,10,2\n179.9,-10,3\n179.8,10,4'
  );
  const topology = createDistanceBandWeights(features, 25000);
  expect(Array.from(topology.offsets)).toEqual([0, 2, 3, 3, 4]);
  expect(Array.from(topology.neighbors).slice(0, 2).sort()).toEqual([1, 3]);
  expect(() => createDistanceBandWeights(features, 25000, 2)).toThrow(/edges/);
  expect(() => createDistanceBandWeights(features, -1)).toThrow(/radius/);
  const layer = createMapLayer({features, name: 'Stations'}, 'stations');
  const lag = await runMapAnalysis(layer, {type: 'lag', field: 'value', meters: 25000}, [2, 1, 0]);
  expect(lag.features.map(feature => feature.properties[lag.name])).toEqual([null, 1, 2]);
  expect(Array.from(lag.spatialWeights!.offsets)).toEqual([0, 0, 1, 2]);
  const ranks = await runMapAnalysis(layer, {type: 'rank', field: 'value'}, [3, 1]);
  expect(ranks.features.map(feature => feature.properties[ranks.name])).toEqual([2, 1]);
  const scores = await runMapAnalysis(layer, {type: 'standardize', field: 'value'}, [3, 1]);
  expect(scores.features.map(feature => feature.properties[scores.name])).toEqual([1, -1]);
});
const query: AttributeQuery = {
  match: 'all',
  rules: [
    {field: 'name', operator: 'startsWith', value: 'NORTH'},
    {field: 'cases', operator: 'between', value: [4, 6]}
  ]
};

test('attribute queries compose with spatial and temporal windows on original row ids', () => {
  expect(filterMapRows(sitesLayer, {attributes: query, spatial: new Set([2, 3])})).toEqual([2]);
  expect(
    filterMapRows(sitesLayer, {
      attributes: {
        match: 'any',
        rules: [
          {field: 'code', operator: 'equals', value: '001'},
          {field: 'cases', operator: 'missing'}
        ]
      }
    })
  ).toEqual([0, 1]);
  expect(
    filterMapRows(sitesLayer, {
      attributes: {match: 'all', rules: [{field: 'cases', operator: 'notEqual', value: '6'}]}
    })
  ).toEqual([2, 3]);
  expect(
    filterMapRows(sitesLayer, {
      timeField: 'day',
      time: [Date.UTC(2024, 1, 29, 4), Date.UTC(2024, 1, 29, 21)]
    })
  ).toEqual([0, 2]);
  expect(sitesLayer.dates[0].values[1]).toBeNaN();
  expect(filterMapRows(sitesLayer, {timeField: 'absent', time: [0, 1]})).toEqual([]);
  expect(() =>
    filterMapRows(sitesLayer, {
      attributes: {match: 'all', rules: [{field: 'typo', operator: 'missing'}]}
    })
  ).toThrow(/typo/);
  expect(() =>
    filterMapRows(sitesLayer, {
      attributes: {match: 'any', rules: [{field: 'cases', operator: 'between', value: [4, 1]}]}
    })
  ).toThrow(/bounds/);
});

test('nested expressions preserve geometry and input order, with explicit missing outputs', () => {
  const result = calculateField(
    sitesLayer,
    'per 1,000',
    {
      operator: 'multiply',
      left: 1000,
      right: {operator: 'divide', left: {field: 'cases'}, right: {field: 'population'}}
    },
    [3, 1, 2, 0]
  );
  expect(result.features.map(feature => feature.properties['per 1,000'])).toEqual([
    200,
    null,
    null,
    200
  ]);
  expect(result.features[0].geometry).toBe(sites.features[3].geometry);
  expect(sites.features[3].properties).not.toHaveProperty('per 1,000');
  expect(() => calculateField(sitesLayer, 'cases', 1)).toThrow(/new numeric/);
  expect(() => calculateField(sitesLayer, 'bad', {field: 'absent'})).toThrow(/absent/);
  expect(() => calculateField(sitesLayer, 'bad', {operator: 'divide', left: 1, right: 0})).toThrow(
    /finite/
  );
});

test('a filtered point summary and polygon measurements feed subsequent analyses', async () => {
  const target = createMapLayer(
    {
      name: 'Zone',
      features: [
        {
          type: 'Feature',
          properties: {name: 'zone'},
          geometry: {
            type: 'Polygon',
            coordinates: [
              [
                [-1, -1],
                [4, -1],
                [4, 4],
                [-1, 4],
                [-1, -1]
              ]
            ]
          }
        }
      ]
    },
    'zone'
  );
  const summary = await runMapAnalysis(
    sitesLayer,
    {type: 'join', target, field: 'cases'},
    [1, 2, 3]
  );
  expect(summary.features[0].properties).toMatchObject({count: 3, validCount: 2, mean: 3, sum: 6});
  const measured = await runMapAnalysis(createMapLayer(summary, 'joined'), {type: 'measure'});
  expect(measured.features[0].properties['areaSquareMeters']).toBeGreaterThan(0);
  expect(measured.features[0].properties['mean']).toBe(3);
  await expect(runMapAnalysis(sitesLayer, {type: 'measure'})).rejects.toThrow(/lines/);
  await expect(runMapAnalysis(sitesLayer, {type: 'extract'}, [])).rejects.toThrow(/feature/);
});

test('history changes are atomic, with stale callbacks isolated to their source layer', () => {
  let state = createWorkspaceState([sites]);
  state = reduceWorkspace(state, {type: 'select', id: '1', row: 1});
  state = reduceWorkspace(state, {type: 'filter', id: '1', change: {attributes: query}});
  expect(state.present.selected).toBeNull();
  state = reduceWorkspace(state, {type: 'select', id: '1', row: 2});
  const original = state.present;
  state = reduceWorkspace(state, {type: 'add', layer: createMapLayer(sites, '2')});
  state = reduceWorkspace(state, {type: 'rename', id: '2', name: 'Edited'});
  state = reduceWorkspace(state, {type: 'add', layer: createMapLayer(sites, '3'), sourceId: '1'});
  expect(state.present.layers.map(layer => [layer.name, layer.visible])).toEqual([
    ['Sites', true],
    ['Edited', true],
    ['Sites', false]
  ]);
  expect(reduceWorkspace(state, {type: 'filter', id: '1', change: {query: 'stale'}})).toBe(state);
  for (let index = 0; index < 3; index++) state = reduceWorkspace(state, {type: 'undo'});
  expect(state.present).toBe(original);
  expect(state.present.rows).toEqual([0, 2]);
  expect(state.present.selected).toBe(2);
  state = reduceWorkspace(state, {
    type: 'style',
    id: '1',
    style: {...sitesLayer.style, opacity: 0.4}
  });
  expect(state.present.layers[0].encoding).toBe(original.layers[0].encoding);
  expect(state.present.rows).toBe(original.rows);
  expect(state.future).toHaveLength(0);
  state = reduceWorkspace(state, {type: 'remove', id: '1'});
  expect(state.present.rows).toEqual([]);
  expect(state.present.active).toBe('');
});

test('workspace renders without a device, with reusable named filter controls', () => {
  expect(renderToStaticMarkup(createElement(AnalysisWorkspace))).toContain('Add a layer');
  const markup = renderToStaticMarkup(
    createElement(AttributeFilter, {layer: sitesLayer, query, onChange: () => {}})
  );
  expect(markup).toContain('Remove rule 2: cases is between 4 and 6');
  expect(markup).toContain('Match rules');
  expect(markup).toContain('Filter field');
});
