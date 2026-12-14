// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement} from 'react';
import {renderToStaticMarkup} from 'react-dom/server';
import {afterEach, expect, test, vi} from 'vitest';
import {PointSurface} from '../../../examples/deck/react-spatial-analysis/src/point-surface';
import {SpatialStatistics} from '../../../examples/deck/react-spatial-analysis/src/spatial-tools';
import {createMapLayer, type MapLayer} from '../src/workspace';

afterEach(() => {
  vi.unstubAllGlobals();
});

function render(
  tool: typeof SpatialStatistics | typeof PointSurface,
  layer: MapLayer,
  rows: number[]
) {
  return renderToStaticMarkup(createElement(tool, {layer, rows, add: vi.fn()}));
}

const areas = createMapLayer(
  {
    name: 'Areas',
    style: {field: 'Rounded'},
    features: Array.from({length: 6}, (_, index) => ({
      type: 'Feature',
      geometry: {
        type: 'Polygon',
        coordinates: [
          [
            [index, 0],
            [index + 1, 0],
            [index, 1],
            [index, 0]
          ]
        ]
      },
      properties: {
        Rounded: 1 + index * 1e-10,
        Value: index === 0 ? null : index
      }
    }))
  },
  'areas'
);

const sites = createMapLayer(
  {
    name: 'Sites',
    style: {field: 'Sparse'},
    features: [
      {type: 'Feature', geometry: {type: 'Point', coordinates: [1, 1]}, properties: {Sparse: 1}},
      {type: 'Feature', geometry: {type: 'Point', coordinates: [2, 1]}, properties: {Sparse: 2}},
      {
        type: 'Feature',
        geometry: {
          type: 'MultiPoint',
          coordinates: [
            [3, 1],
            [4, 2]
          ]
        },
        properties: {Value: 3}
      }
    ]
  },
  'sites'
);

test('statistics require five finite observations varying at GPU precision in the filtered rows', () => {
  vi.stubGlobal('navigator', {gpu: {}});
  const complete = render(SpatialStatistics, areas, [0, 1, 2, 3, 4, 5]);
  expect(complete).toContain('5 of 6 polygons');
  expect(complete).toMatch(/<option\b[^>]*\bselected=""[^>]*>Value<\/option>/);
  expect(complete).not.toContain('Rounded');
  const filtered = render(SpatialStatistics, areas, [0, 1, 2, 3, 4]);
  expect(filtered).toContain('equal at GPU precision');
  expect(filtered).toMatch(/<button[^>]*disabled/);
  expect(render(SpatialStatistics, areas, [1, 2, 3, 4])).toContain('4 finite values');
});

test('surface fields require two-dimensional extent and count each multipoint sample', () => {
  vi.stubGlobal('navigator', {gpu: {}});
  const sparse = render(PointSurface, sites, [1, 2]);
  expect(sparse).toContain('1 sample location.');
  expect(sparse).toMatch(/<option\b[^>]*\bselected=""[^>]*>Sparse<\/option>/);
  expect(sparse).not.toContain('Interpolate surface');
  const valid = render(PointSurface, {...sites, style: {...sites.style, field: 'Value'}}, [1, 2]);
  expect(valid).toContain('2 samples');
  expect(valid).toContain('Skipped 1 row');
  expect(valid).toMatch(/<option\b[^>]*\bselected=""[^>]*>Value<\/option>/);
  expect(valid).toMatch(/Minimum samples<input[^>]*max="2"[^>]*value="2"/);
  const invalid = render(PointSurface, sites, [0, 1]);
  expect(invalid).toContain('both longitude and latitude');
  expect(invalid).not.toContain('Interpolate surface');
  expect(render(PointSurface, sites, [])).toContain('0 sample locations');
});

test('GPU field choices preserve keys that differ only by spaces', () => {
  vi.stubGlobal('navigator', {gpu: {}});
  for (const [tool, layer] of [
    [SpatialStatistics, areas],
    [PointSurface, sites]
  ] as const) {
    const input = createMapLayer(
      {
        name: layer.name,
        style: {field: 'Mean  income'},
        features: layer.features.map((feature, index) => ({
          ...feature,
          properties: {'Mean  income': index + 1, 'Mean income': index + 10}
        }))
      },
      layer.id
    );
    const markup = render(
      tool,
      input,
      input.features.map((_, index) => index)
    );
    expect(markup).toMatch(
      /<option\b(?=[^>]* value="Mean  income")(?=[^>]* selected="")[^>]*>Mean  income<\/option>/
    );
    expect(markup).toContain('<option value="Mean income">Mean income</option>');
  }
});

test('unavailable WebGPU gives guidance before a run is offered', () => {
  vi.stubGlobal('navigator', {});
  for (const markup of [
    render(SpatialStatistics, areas, [0, 1, 2, 3, 4, 5]),
    render(PointSurface, sites, [1, 2])
  ]) {
    expect(markup).toContain('WebGPU browser');
    expect(markup).not.toContain('<button');
  }
});
