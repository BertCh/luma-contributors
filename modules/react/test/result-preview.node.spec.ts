// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement} from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import {expect, test} from 'vitest';
import {
  createLayer,
  filterRows,
  loadLayers,
  saveLayers,
  type MapDataset
} from '../src/workspace/session';
import {gridPolygon} from '../src/workspace/processing/raster-grid';
import {
  compareResultField,
  createChangeLayer,
  getSwipeEncoding,
  matchResultGeometry
} from '../src/workspace/processing/result-data';
import {ResultDetails} from '../src/workspace/processing/result-details';
import {ResultMap} from '../src/workspace/processing/result-map';
import {ResultPreview} from '../src/workspace/processing/result-preview';

function sample(
  name: string,
  values: readonly [number, number | null, (string | number)?][]
): MapDataset {
  return {
    name,
    style: {field: 'value'},
    features: values.map(([longitude, value, id]) => ({
      type: 'Feature',
      id,
      geometry: {type: 'Point', coordinates: [longitude, 10]},
      properties: {name: 'Station ' + longitude, value, 'Δ value': 1}
    }))
  };
}

test('scenario differences match geometry and typed IDs across reordered features and preserve missing observations', () => {
  const current = createLayer(
    sample('Current', [
      [1, 3, 'a'],
      [2, 4, 'b'],
      [3, null, 'c'],
      [4, 5, 'd']
    ]),
    'current'
  );
  const previous = createLayer(
    sample('Previous', [
      [4, 9, 'd'],
      [3, 2, 'c'],
      [1, 1, 'a'],
      [2, null, 'b']
    ]),
    'previous'
  );
  const matches = matchResultGeometry(current, previous);
  expect(matches).toEqual([2, 3, 1, 0]);
  const comparison = compareResultField(
    current.columns[0].values,
    previous.columns[0].values,
    matches
  );
  expect(comparison.before).toEqual([1, NaN, 2, 9]);
  expect(comparison.difference).toEqual([2, NaN, NaN, -4]);
  expect(comparison.current.count).toBe(3);
  expect(comparison.baseline.count).toBe(3);
  expect(comparison.change).toMatchObject({count: 2, mean: -1, median: -1});
  const change = createChangeLayer(current, previous, 'value', comparison.difference!);
  expect(change.style).toMatchObject({field: 'Δ Δ value', method: 'symmetric'});
  expect(change.features.map(feature => feature.properties['Δ Δ value'])).toEqual([
    2,
    null,
    null,
    -4
  ]);
  expect(change.features[0].properties['Δ value']).toBe(1);
  expect(current.keys).not.toContain('Δ Δ value');
});

test('publishing and reopening a change layer preserves source precision for later filters', () => {
  const setting = 0.7;
  const stored = Math.fround(setting);
  const features = [1, 0].map(pixel => ({
    type: 'Feature' as const,
    id: 'cell-' + pixel,
    geometry: gridPolygon([0, 0, 2, 1], 2, 1, pixel),
    properties: {value: stored, packed: stored}
  }));
  const current = createLayer(
    {
      name: 'Current',
      features,
      summary: [
        {
          label: 'grid',
          value: JSON.stringify({
            width: 2,
            height: 1,
            spacing: [1, 1],
            firstCenter: [0.5, 0.5],
            float32Cells: {value: [1]}
          })
        },
        {label: 'float32Fields', value: '["packed"]'}
      ]
    },
    'current'
  );
  const baseline = createLayer(
    {
      name: 'Baseline',
      features: [...features].reverse().map(feature => ({...feature, properties: {value: 0}}))
    },
    'baseline'
  );
  const comparison = compareResultField(
    current.columns[0].values,
    baseline.columns[0].values,
    matchResultGeometry(current, baseline)
  );
  expect(comparison.difference).toEqual([stored, stored]);
  const change = createChangeLayer(current, baseline, 'value', comparison.difference!);
  const [reopened] = loadLayers(saveLayers([createLayer(change, 'change')]));
  const select = (field: string) =>
    filterRows(reopened, {
      attributes: {match: 'all', rules: [{field, operator: 'atLeast', value: setting}]}
    }).map(row => reopened.features[row].id);
  expect(select('value')).toEqual(['cell-1', 'cell-0']);
  expect(select('packed')).toEqual(['cell-1', 'cell-0']);
  expect(select('Δ value')).toEqual(['cell-1', 'cell-0']);
});

test('unmatched, duplicate or moved geometry cannot acquire paired changes through row order', () => {
  const current = createLayer(
    sample('Current', [
      [1, 3, 1],
      [2, 4]
    ]),
    'current'
  );
  const baseline = createLayer(
    sample('Baseline', [
      [1, 4, '1'],
      [2, 2]
    ]),
    'baseline'
  );
  const moved = createLayer(
    sample('Moved', [
      [1, 3, 1],
      [3, 5]
    ]),
    'moved'
  );
  const duplicate = createLayer(
    sample('Duplicate', [
      [1, 1],
      [1, 2]
    ]),
    'duplicate'
  );
  const subset = createLayer(sample('First', [[1, 3, 1]]), 'subset');
  expect(matchResultGeometry(current, baseline)).toBeUndefined();
  expect(matchResultGeometry(current, moved)).toBeUndefined();
  expect(matchResultGeometry(duplicate, duplicate)).toBeUndefined();
  expect(matchResultGeometry(current, subset)).toBeUndefined();
  const independent = compareResultField([1, 5], [4]);
  expect(independent.current.mean).toBe(3);
  expect(independent.baseline.mean).toBe(4);
  expect(independent.change).toBeUndefined();
  expect(compareResultField([Number.MAX_VALUE], [-Number.MAX_VALUE], [0]).change?.count).toBe(0);
});

test('unsafe numeric IDs cannot pair results, even when JavaScript rounds them to the same value', () => {
  const current = createLayer(sample('Current', [[1, 3, Number('9007199254740993')]]), 'current');
  const baseline = createLayer(
    sample('Baseline', [[1, 2, Number('9007199254740992')]]),
    'baseline'
  );
  expect(current.features[0].id).toBe(baseline.features[0].id);
  expect(matchResultGeometry(current, baseline)).toBeUndefined();
  const missing = createLayer(sample('Missing', [[1, 2]]), 'missing');
  const nonfinite = createLayer(sample('Nonfinite', [[1, 3, Infinity]]), 'nonfinite');
  expect(matchResultGeometry(nonfinite, missing)).toBeUndefined();
  expect(matchResultGeometry(missing, nonfinite)).toBeUndefined();

  const stringCurrent = createLayer(sample('Current', [[1, 3, '9007199254740993']]), 'current');
  const stringBaseline = createLayer(sample('Baseline', [[1, 2, '9007199254740993']]), 'baseline');
  expect(matchResultGeometry(stringCurrent, stringBaseline)).toEqual([0]);
  const different = createLayer(sample('Different', [[1, 2, '9007199254740992']]), 'different');
  expect(matchResultGeometry(stringCurrent, different)).toBeUndefined();
  const fractional = createLayer(sample('Fractional', [[1, 2, 1.5]]), 'fractional');
  expect(matchResultGeometry(fractional, fractional)).toEqual([0]);
});

test('a swipe uses common breaks and colors on both sides, with a shared no-data swatch', () => {
  const {style} = createLayer(sample('Current', [[1, 0]]), 'current');
  const encoding = getSwipeEncoding(
    {...style, method: 'equal', classes: 2},
    [1, 3, NaN],
    [0, 1, NaN]
  );
  expect(encoding.breaks).toEqual([1.5]);
  expect(encoding.fills[1]).toBe(encoding.comparison[0]);
  expect(encoding.fills[0]).not.toBe(encoding.comparison[1]);
  expect(encoding.fills[2]).toBe(encoding.comparison[2]);
  expect(encoding.classes.map(item => item.count)).toEqual([1, 1, 1]);
  expect(encoding.baselineCounts).toEqual([2, 0, 1]);
});

test('the result pane exposes comparison, class controls and publication only when meaningful', () => {
  const current = sample('<img src=bad>', [
    [1, 3],
    [2, 4]
  ]);
  const render = (dataset: MapDataset, baseline?: MapDataset) =>
    renderToStaticMarkup(createElement(ResultPreview, {dataset, baseline, onPublish() {}}));
  const view = render(current);
  expect(view).not.toContain('<img');
  expect(view).toContain('Result color field');
  expect(view).toContain('Result classification');
  expect(view).toContain('Publish layer');
  expect(view).toContain('GeoJSON');
  expect(view).toContain('Spreadsheet-safe CSV');
  const aligned = render(
    current,
    sample('Baseline', [
      [2, 1],
      [1, 0]
    ])
  );
  expect(aligned).toContain('Comparison divider');
  expect(aligned).toContain('Publish change');
  const unmatched = render(
    current,
    sample('Baseline', [
      [3, 1],
      [4, 0]
    ])
  );
  expect(unmatched).toContain('Scenario comparison');
  expect(unmatched).not.toContain('Publish change');
  expect(render(sample('Empty', []))).not.toContain('Publish layer');
});

test('result and comparison summaries show their engines while raster metadata stays in the dataset', () => {
  const current = {
    ...sample('Current', [[1, 1]]),
    summary: [
      {label: 'Engine', value: 'CPU'},
      {label: 'grid', value: 'current-layout'},
      {label: 'float32Fields', value: '["current-band"]'},
      {label: 'float32Rows', value: '{"current-row":[0]}'}
    ]
  };
  const baseline = {
    ...sample('Baseline', [[1, 2]]),
    summary: [
      {label: 'Engine', value: 'WebGPU'},
      {label: 'grid', value: 'baseline-layout'},
      {label: 'float32Fields', value: '["baseline-band"]'},
      {label: 'float32Rows', value: '{"baseline-row":[0]}'}
    ]
  };
  const layer = createLayer(current, 'current');
  const report = renderToStaticMarkup(createElement(ResultDetails, {dataset: current, layer}));
  expect(report).toContain('<dt>Engine</dt><dd>CPU</dd>');
  expect(report).not.toContain('current-layout');
  expect(report).not.toContain('current-band');
  expect(report).not.toContain('current-row');
  const comparison = renderToStaticMarkup(
    createElement(ResultPreview, {dataset: current, baseline, onPublish() {}})
  );
  expect(comparison).toContain('<th scope="row">Engine</th><td>WebGPU</td><td>CPU</td>');
  expect(comparison).not.toMatch(/(?:current|baseline)-(?:layout|band|row)/);
  expect(layer.summary).toBe(current.summary);
});

test('an unnamed numeric field is unavailable to compare, style or label the result map', () => {
  const dataset: MapDataset = {
    name: 'Unnamed field',
    features: [
      {type: 'Feature', geometry: {type: 'Point', coordinates: [1, 2]}, properties: {'': 9}}
    ]
  };
  const layer = createLayer(dataset, 'unnamed');
  const comparison = renderToStaticMarkup(
    createElement(ResultPreview, {dataset, baseline: dataset, onPublish() {}})
  );
  expect(comparison).toContain('These layers have no numeric field in common.');
  expect(comparison).not.toContain('Publish change');
  const preview = renderToStaticMarkup(createElement(ResultPreview, {dataset, onPublish() {}}));
  expect(preview).not.toContain('result-statistics');
  expect(preview).not.toContain('<option></option>');
  const map = renderToStaticMarkup(
    createElement(ResultMap, {
      layer,
      style: layer.style,
      activeClass: null,
      selected: 0,
      onSelect() {},
      encoding: layer.encoding
    })
  );
  expect(map).toContain('Feature 1');
  expect(map).not.toContain('Feature 1 · 9');
});
