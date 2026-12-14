// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement} from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import {expect, test} from 'vitest';
import {DataProfile} from '../src/workspace/profile';
import {getFieldProfile, getProfileFields} from '../src/workspace/profile-data';
import {createLayer, filterRows} from '../src/workspace/session';

function observations(properties: Record<string, unknown>[]) {
  return createLayer(
    {
      name: 'Observations',
      features: properties.map((attributes, index) => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [index, 0]},
        properties: attributes
      }))
    },
    'observations'
  );
}

test('the profile exposes drill-down controls and handles empty and untrusted attributes', () => {
  const render = (properties: Record<string, unknown>[]) =>
    renderToStaticMarkup(
      createElement(DataProfile, {
        layer: observations(properties),
        rows: [0],
        onClose() {},
        onStyle() {},
        onFilter() {}
      })
    );
  const numeric = render([{score: 2}, {score: 6}]);
  expect(numeric).toContain('aria-label="Distribution summary"');
  expect(numeric).toContain('aria-label="Filter bin 1');
  expect(numeric).toContain('aria-disabled="true"');
  const categories = render([{name: '<script>'}]);
  expect(categories).toContain('aria-label="Filter value');
  expect(categories).not.toContain('<script>');
  expect(render([{}])).toContain('This layer has no attribute fields.');
});

test('profile bins keep the layer scale and filter original rows, including ties and the maximum', () => {
  const layer = observations([0, 1, 2, 2, 3, 4, 5, 6, 6].map(value => ({value})));
  const rows = filterRows(layer, {spatial: new Set([2, 3, 7])});
  const profile = getFieldProfile(layer, getProfileFields(layer)[0], rows);
  const {groups, layer: full, subset} = profile.distribution!;
  expect(groups.map(group => group.count)).toEqual([2, 3, 4]);
  expect(groups.map(group => group.rows)).toEqual([[], [2, 3], [7]]);
  expect(subset.median).toBe(2);
  expect(full.median).toBe(3);
  expect(profile.validMatches).toBe(3);
});

test('profile quality separates missing cells from nonnumeric values and finds layer outliers', () => {
  const layer = observations([
    {},
    ...[null, ' ', 'unknown', 2, '2', 2, 2, 100].map(value => ({value}))
  ]);
  const field = getProfileFields(layer)[0];
  const profile = getFieldProfile(layer, field, [0, 2, 3, 8]);
  expect(profile.missingCount).toBe(3);
  expect(profile.missingRows).toEqual([0, 2]);
  expect(profile.invalidCount).toBe(1);
  expect(profile.invalidRows).toEqual([3]);
  expect(profile.distribution!.outliers).toEqual([8]);
  expect(profile.distribution!.subset.upperOutlierCount).toBe(0);
  expect(profile.validMatches).toBe(1);
  expect(profile.selectValid()).toEqual([8]);
  expect(profile.validCount).toBe(5);
  const values = getFieldProfile(layer, field, [0, 2, 3, 4, 5, 8], true);
  expect(values.invalidCount).toBe(0);
  expect(values.validMatches).toBe(4);
  expect(values.selectValid()).toEqual([3, 4, 5, 8]);
  expect(values.categories!.select('"2"')).toEqual([5]);
  expect(values.categories!.select('2')).toEqual([4]);
});

test('categorical drill-down preserves identifier formatting, exact case, and current row membership', () => {
  const layer = observations(['01', '01', '1', 'A', 'a', '__proto__', null].map(fips => ({fips})));
  const field = getProfileFields(layer)[0];
  expect(field.kind).toBe('Category');
  const profile = getFieldProfile(layer, field, [1, 2, 4, 5, 6]);
  const categories = profile.categories!;
  expect(categories.distinct).toBe(4);
  expect(categories.groups).toHaveLength(5);
  expect(categories.groups[0]).toEqual({label: '"01"', count: 2, matches: 1});
  expect(categories.select('"01"')).toEqual([1]);
  expect(categories.select('"A"')).toEqual([]);
  expect(categories.select('"__proto__"')).toEqual([5]);
  expect(profile.missingRows).toEqual([6]);
});

test('empty matches, constant dates, invalid dates and entirely missing fields remain inspectable', () => {
  const layer = observations(
    ['2024-02-29', '2024-02-29T00:00:00', '2024-02-30'].map(day => ({day, blank: null}))
  );
  const [date, blank] = getProfileFields(layer);
  expect(date.kind).toBe('Date');
  const profile = getFieldProfile(layer, date, []);
  expect(profile.distribution!.groups.map(group => group.rows)).toEqual([[]]);
  expect(profile.invalidCount).toBe(1);
  expect(profile.invalidRows).toEqual([]);
  expect(profile.distribution!.subset.mean).toBeNaN();
  expect(profile.distribution!.layer.mean).toBe(Date.UTC(2024, 1, 29));
  expect(getFieldProfile(layer, blank, [2]).missingRows).toEqual([2]);
  expect(getFieldProfile(layer, blank, [2]).categories!.groups).toEqual([]);
});
