// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import type {MapFeature} from '../src/map/features';
import {type Coordinate, getScaleBar, getTransform, inPolygon} from '../src/map/projection';
import {boxRing, hasArea, hasSelfIntersection, selectMapRows} from '../src/map/selection';

function feature(geometry: MapFeature['geometry']): MapFeature {
  return {type: 'Feature', properties: {}, geometry};
}

function screen([horizontal, vertical]: readonly number[]): Coordinate {
  return [horizontal, vertical];
}

const ring = boxRing([2, 2], [4, 4]);
const shell = [...boxRing([0, 0], [6, 6]), [0, 0]];
const hole = [...boxRing([1, 1], [5, 5]), [1, 1]];
const island = [...boxRing([2.5, 2.5], [3.5, 3.5]), [2.5, 2.5]];

test('center selection includes edges in both drag directions and skips degenerate traces', () => {
  const features = [
    [2, 3],
    [4, 3],
    [3, 2],
    [3, 4],
    [4, 4],
    [3, 3],
    [4.001, 4]
  ].map(coordinates => feature({type: 'Point', coordinates}));
  for (const box of [ring, boxRing([4, 4], [2, 2])]) {
    expect(selectMapRows(features, box, screen)).toEqual([0, 1, 2, 3, 4, 5]);
  }
  expect(selectMapRows(features, [], screen)).toEqual([]);
  expect(
    selectMapRows(
      features,
      [
        [1, 1],
        [2, 2],
        [3, 3]
      ],
      screen
    )
  ).toEqual([]);
  expect(inPolygon([4, 4], [...ring, ring[0]])).toBe(true);
});

test('intersections handle holes, islands, touches and containment in both directions', () => {
  const features = [
    feature({type: 'Polygon', coordinates: [shell, hole]}),
    feature({type: 'Polygon', coordinates: [shell]}),
    feature({type: 'MultiPolygon', coordinates: [[shell, hole], [island]]}),
    feature({
      type: 'LineString',
      coordinates: [
        [-10, 3],
        [10, 3]
      ]
    }),
    feature({
      type: 'MultiLineString',
      coordinates: [
        [
          [0, 0],
          [1, 1]
        ],
        [
          [0, 4],
          [10, 4]
        ]
      ]
    }),
    feature({
      type: 'MultiPoint',
      coordinates: [
        [3, 3],
        [10, 10]
      ]
    }),
    feature({
      type: 'LineString',
      coordinates: [
        [0, 0],
        [2, 2]
      ]
    }),
    feature({
      type: 'MultiPoint',
      coordinates: [
        [1, 1],
        [5, 5]
      ]
    })
  ];
  expect(selectMapRows(features, ring, screen)).toEqual([0, 1, 2, 7]);
  expect(selectMapRows(features, ring, screen, 'intersects')).toEqual([1, 2, 3, 4, 5, 6]);
  const triangle: Coordinate[] = [
    [0, 0],
    [4, 0],
    [0, 4]
  ];
  expect(selectMapRows(features.slice(0, 3), triangle, screen, 'intersects')).toEqual([0, 1, 2]);
  expect(inPolygon([3, 3], triangle)).toBe(false);
});

test('selection follows projected segments and local scale stays valid across zoom levels', () => {
  const camera = {latitude: 60, longitude: 0, zoom: 3};
  const transform = getTransform(camera, {width: 800, height: 400});
  const line = feature({
    type: 'LineString',
    coordinates: [
      [-20, 0],
      [20, 80]
    ]
  });
  const top = transform.screen([20, 80])[1];
  const bottom = transform.screen([-20, 0])[1];
  const middle = (top + bottom) / 2;
  const box = boxRing([396, middle - 4], [404, middle + 4]);
  expect(selectMapRows([line], box, transform.screen, 'intersects')).toEqual([0]);
  expect(selectMapRows([line], box, transform.screen)).toEqual([]);
  for (const zoom of [-2, Math.log2(100 / 256), 3, 22]) {
    const {meters, width} = getScaleBar({...camera, zoom});
    expect(width).toBeGreaterThan(0);
    expect(width).toBeLessThanOrEqual(100);
    expect(meters / width).toBeCloseTo((Math.PI * 6371008.8) / (256 * 2 ** zoom), 8);
  }
});

test('a high-latitude sketch that renders as a straight line has no displayed area', () => {
  const trace: Coordinate[] = [
    [320, 250],
    [330, 260],
    [340, 270]
  ];
  for (const zoom of [6, 7, 22]) {
    const transform = getTransform({latitude: 60, longitude: 0, zoom}, {width: 640, height: 500});
    const positions = trace.map(transform.world);
    expect(hasArea(positions)).toBe(true);
    expect(hasArea(positions, transform.screen)).toBe(false);
  }
});

test('projected sketch checks catch rounded retraces and touches while retaining thin polygons', () => {
  const transform = getTransform({latitude: 60, longitude: 0, zoom: 7}, {width: 640, height: 500});
  const retrace: Coordinate[] = [
    [320, 250],
    [340, 270],
    [330, 260],
    [290, 260],
    [300, 220]
  ];
  const projected = retrace.map(transform.world).map(transform.screen);
  expect(projected).not.toEqual(retrace);
  expect(hasSelfIntersection(projected)).toBe(true);
  const touch: Coordinate[] = [
    [320, 250],
    [340, 270],
    [342, 290],
    [330, 260],
    [304, 259]
  ];
  expect(hasSelfIntersection(touch.map(transform.world).map(transform.screen))).toBe(true);
  const thin: Coordinate[] = [
    [320, 250],
    [330, 260.0001],
    [340, 270]
  ];
  const positions = thin.map(transform.world);
  expect(hasArea(positions, transform.screen)).toBe(true);
  expect(hasSelfIntersection(positions.map(transform.screen))).toBe(false);
});

test('polygon sketches detect crossings, self-touches and retraced edges', () => {
  expect(
    hasSelfIntersection([
      [0, 0],
      [1, 1],
      [0, 1],
      [1, 0]
    ])
  ).toBe(true);
  expect(
    hasSelfIntersection([
      [0, 0],
      [4, 0],
      [4, 4],
      [2, 0],
      [0, 4]
    ])
  ).toBe(true);
  expect(
    hasSelfIntersection([
      [0, 0],
      [4, 0],
      [2, 0],
      [4, 4],
      [0, 4]
    ])
  ).toBe(true);
  expect(
    hasSelfIntersection([
      [0, 0],
      [4, 0],
      [4, 4],
      [2, 2],
      [0, 4],
      [0, 0]
    ])
  ).toBe(false);
});
