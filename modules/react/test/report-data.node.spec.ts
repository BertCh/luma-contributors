// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {parseMapFeatures} from '../src/map/features';
import {createLayer, encode} from '../src/workspace/session';
import {describeReport} from '../src/workspace/report-data';

const layer = createLayer(
  {
    name: 'Stations',
    source: 'Station register',
    features: parseMapFeatures('lon,lat,rain,snow\n1,2,2,18\n2,3,4,9\n3,4,,21\n4,5,8,3'),
    style: {field: 'rain', classes: 2, method: 'equal'}
  },
  'stations'
);
const comparison = {
  field: 'snow',
  encoding: encode(layer.columns, layer.count, {...layer.style, field: 'snow'}),
  split: 0.42
};

test('map report retains comparison colors while recounting only matching features', () => {
  const report = describeReport({layer, layers: [layer], rows: [2, 3], comparison});
  expect(report.split).toBe(0.42);
  const [rain, snow] = report.fields;
  expect(rain.classes.map(item => item.label)).toEqual(
    layer.encoding.classes.map(item => item.label)
  );
  expect(rain.classes.map(item => item.count)).toEqual([0, 1, 1]);
  expect(layer.encoding.classes.map(item => item.count)).toEqual([2, 1, 1]);
  expect(rain.summary).toMatchObject({count: 1, mean: 8});
  expect(snow.summary).toMatchObject({count: 2, mean: 12});
  expect(snow.classes.map(item => item.count)).toEqual([1, 1]);
  expect(report.caption).toMatch(/2 of 4 features.+faded/);
});

test('a retained comparison reports the method that produced its breaks', () => {
  const report = describeReport({
    layer,
    layers: [layer],
    rows: [0, 1],
    comparison: {
      ...comparison,
      encoding: encode(layer.columns, layer.count, {
        ...layer.style,
        field: 'snow',
        method: 'quantile'
      }),
      method: 'quantile'
    }
  });
  expect(report.fields.map(field => field.method)).toEqual(['Equal interval', 'Quantile']);
});

test('hidden reports identify unmapped data, omit swipe and credit only relevant layers', () => {
  const hidden = {...layer, visible: false};
  const report = describeReport({
    layer: hidden,
    rows: [],
    comparison,
    credit: 'World',
    layers: [
      hidden,
      {...hidden, id: 'private', source: 'Hidden filename'},
      {...layer, id: 'river', name: 'Rivers', source: 'Survey'}
    ]
  });
  expect(report.split).toBeUndefined();
  expect(report.status).toMatch(/hidden/);
  expect(report.fields).toHaveLength(1);
  expect(report.fields[0].summary?.count).toBe(0);
  expect(report.credits).toEqual([
    'Rivers — Survey',
    'Hidden layer — Station register',
    'Basemap — World'
  ]);
});

test('solid color reports avoid inferring numeric summaries from an unrelated field', () => {
  const solid = createLayer({...layer, style: {field: ''}}, 'solid');
  const report = describeReport({layer: solid, layers: [solid], rows: [1]});
  expect(report.fields[0].summary).toBeNull();
  expect(report.fields[0].classes).toEqual([
    {label: 'All features', count: 1, color: solid.style.color}
  ]);
});
