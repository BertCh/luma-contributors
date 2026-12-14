// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {getMapBatches} from '../src/map/deck/attributes';
import {getClosedSketchError} from '../src/map/deck/sketch';
import type {MapFeature} from '../src/map/features';
import {getTransform, type Coordinate} from '../src/map/projection';

test('validates both the screen ring and the ring of geographic edges', () => {
  const highLatitude = getTransform(
    {longitude: 0, latitude: 60, zoom: 5},
    {width: 640, height: 500}
  );
  const crossing: Coordinate[] = [
    [160, 430],
    [480, 70],
    [320, 254],
    [320, 270]
  ];
  expect(
    getClosedSketchError(crossing.map(highLatitude.world), crossing, highLatitude.scale / 360)
  ).toMatch(/edges must not cross/i);
  const collapsed: Coordinate[] = [
    [-8, 56],
    [0, 60],
    [8, 64]
  ];
  expect(
    getClosedSketchError(collapsed, collapsed.map(highLatitude.screen), highLatitude.scale / 360)
  ).toMatch(/needs area in longitude and latitude/i);
  const thin: Coordinate[] = [
    [320, 250],
    [330, 260],
    [340, 269]
  ];
  expect(getClosedSketchError(thin.map(highLatitude.world), thin, highLatitude.scale / 360)).toBe(
    ''
  );

  const wideView = getTransform({longitude: 0, latitude: 0, zoom: 1}, {width: 640, height: 500});
  const spanning: Coordinate[] = [
    [-120, 0],
    [0, 45],
    [120, 0]
  ];
  expect(
    getClosedSketchError(spanning, spanning.map(wideView.screen), wideView.scale / 360)
  ).toMatch(/180° of longitude/i);
});

test('Deck shares map batches across unchanged publications and refreshes replacements and shrink', () => {
  const features: MapFeature[] = [
    {type: 'Feature', properties: {}, geometry: {type: 'Point', coordinates: [0, 0]}},
    {type: 'Feature', properties: {}, geometry: {type: 'Point', coordinates: [5, 0]}}
  ];
  const original = {features};
  const snapshot = getMapBatches(features, original);
  expect(getMapBatches(features, {features})).toBe(snapshot);

  features[0] = {
    type: 'Feature',
    properties: {},
    geometry: {
      type: 'LineString',
      coordinates: [
        [0, 0],
        [1, 1]
      ]
    }
  };
  const replacement = {features};
  const refreshed = getMapBatches(features, replacement);
  expect(refreshed.map(batch => batch.kind)).toEqual(['line', 'point']);
  expect(getMapBatches(features, replacement)).toBe(refreshed);

  features.length = 1;
  expect(getMapBatches(features, replacement).map(batch => batch.kind)).toEqual(['line']);
});
