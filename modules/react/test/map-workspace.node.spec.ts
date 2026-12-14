// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {
  fitBounds,
  getTransform,
  measureDistance,
  measureArea,
  inPolygon,
  type Coordinate
} from '../src/map/projection';
import {parseMapFeatures} from '../src/map/features';
import {packMapPolygons} from '../src/map/polygons';
import {
  createLayer,
  filterRows,
  loadLayers,
  saveLayers,
  DEFAULT_FILTERS
} from '../src/workspace/session';

const observations = parseMapFeatures(
  'lon,lat,name,temp,day\n-80,35,A,1,2024-01-01\n-81,35,B,2,2024-01-02\n-81,37,C,4,2024-01-03'
);
const layer = createLayer({name: 'Temperature', features: observations}, 'source');

test('map zoom stays anchored at a pointer in the geographic viewport', () => {
  const size = {width: 800, height: 400};
  const camera = fitBounds(layer.bounds, size);
  const transform = getTransform(camera, size);
  const pointer: Coordinate = [34, 82];
  const world = transform.world(pointer);
  const after = getTransform(transform.move(pointer, pointer, camera.zoom + 1), size);
  const screen = after.screen(world);
  expect(screen[0]).toBeCloseTo(pointer[0], 7);
  expect(screen[1]).toBeCloseTo(pointer[1], 7);
  for (const feature of observations) {
    if (feature.geometry.type !== 'Point') throw new Error('Expected a point.');
    const [horizontal, vertical] = transform.screen(feature.geometry.coordinates);
    expect(horizontal).toBeGreaterThan(0);
    expect(horizontal).toBeLessThan(size.width);
    expect(vertical).toBeGreaterThan(0);
    expect(vertical).toBeLessThan(size.height);
  }
});

test('distance and area use geographic coordinates and support a dateline crossing', () => {
  expect(
    measureDistance([
      [179.5, 0],
      [-179.5, 0]
    ])
  ).toBeCloseTo(111195.08, 1);
  const square: Coordinate[] = [
    [0, 0],
    [0, 1],
    [1, 1],
    [1, 0]
  ];
  expect(measureArea(square) / 1e6).toBeCloseTo(12363.7, 0);
  expect(inPolygon([0.5, 0.5], square)).toBe(true);
  expect(inPolygon([1.2, 0.7], square)).toBe(false);
});

test('spatial, search, numeric and UTC windows intersect without renumbering rows', () => {
  const filters = {
    ...DEFAULT_FILTERS,
    spatial: new Set([1, 2]),
    range: [1, 3] as const,
    timeField: 'day',
    time: [Date.UTC(2024, 0, 2), Date.UTC(2024, 0, 3)] as const
  };
  expect(filterRows(layer, filters)).toEqual([1]);
  expect(filterRows(layer, {...filters, query: 'C'})).toEqual([]);
  expect(filterRows(layer, {...filters, spatial: new Set()})).toEqual([]);
});

test('map projects preserve styles and layers and reject invalid settings', () => {
  const text = saveLayers([{...layer, visible: false}]);
  const [restored] = loadLayers(text, () => 'loaded');
  expect(restored.visible).toBe(false);
  expect(restored.features).toEqual(layer.features);
  expect(restored.encoding).toEqual(layer.encoding);
  const project = JSON.parse(text);
  project.layers[0].style.opacity = 20;
  expect(() => loadLayers(JSON.stringify(project), () => 'bad')).toThrow(/style/);
});

test('multipolygon parts and holes retain their feature offsets', () => {
  const ring = [
    [0, 0],
    [0, 1],
    [1, 1],
    [0, 0]
  ];
  const packed = packMapPolygons([
    {
      type: 'Feature',
      geometry: {type: 'MultiPolygon', coordinates: [[ring, ring], [ring]]},
      properties: {}
    }
  ]);
  expect([...packed.featureOffsets]).toEqual([0, 2]);
  expect([...packed.polygonOffsets]).toEqual([0, 2, 3]);
  expect([...packed.ringOffsets]).toEqual([0, 4, 8, 12]);
  expect(() => packMapPolygons(observations)).toThrow(/polygon/);
});
