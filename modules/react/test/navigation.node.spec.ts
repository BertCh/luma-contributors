// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, test} from 'vitest';
import {
  getVisibleBounds,
  INITIAL_HISTORY,
  isCameraValid,
  moveCamera,
  parseDestination,
  revisitCamera
} from '../src/map/navigation';
import {MAX_LATITUDE, type MapCamera, getTransform} from '../src/map/projection';

const fitted = {longitude: 0, latitude: 0, zoom: 2};
const city = {longitude: -87.63, latitude: 41.88, zoom: 12};

test('visible extent clips to a single world and follows projected corners at street scale', () => {
  const size = {width: 720, height: 405};
  expect(getVisibleBounds({...fitted, zoom: -2}, size)).toEqual([
    -180,
    -MAX_LATITUDE,
    180,
    MAX_LATITUDE
  ]);
  const [west, south, east, north] = getVisibleBounds(city, size);
  const transform = getTransform(city, size);
  const [left, top] = transform.screen([west, north]);
  const [right, bottom] = transform.screen([east, south]);
  expect(left).toBeCloseTo(0, 6);
  expect(top).toBeCloseTo(0, 6);
  expect(right).toBeCloseTo(size.width, 6);
  expect(bottom).toBeCloseTo(size.height, 6);
  const clipped = getVisibleBounds({longitude: 180, latitude: MAX_LATITUDE, zoom: 20}, size);
  expect(clipped.slice(2)).toEqual([180, MAX_LATITUDE]);
  expect(clipped[0]).toBeLessThan(180);
  expect(clipped[1]).toBeLessThan(MAX_LATITUDE);
});

test('go-to accepts decimal longitude first, preserving close zoom unless overridden', () => {
  expect(parseDestination(' -87.63, 41.88, 12 ', 1)).toEqual(city);
  expect(parseDestination('-87.63 +41.88', 12)).toEqual(city);
  expect(parseDestination('-.50, 1', 0)).toEqual({longitude: -0.5, latitude: 1, zoom: 9});
  expect(parseDestination('180 -85.05 -2', 15)).toEqual({
    longitude: 180,
    latitude: -85.05,
    zoom: -2
  });
  expect(isCameraValid({longitude: -180, latitude: -MAX_LATITUDE, zoom: 22})).toBe(true);
  for (const invalid of [
    '',
    '1',
    ',',
    '0,,0',
    '0, ,1',
    '1,2,',
    '0 1 2 3',
    '0xf 1',
    '1.1.1 2',
    'NaN 1',
    '181 0',
    '0 85.1',
    '0 0 23',
    '0 0 -2.1'
  ]) {
    expect(parseDestination(invalid, 1)).toBeNull();
  }
  for (const invalid of [NaN, Infinity, -Infinity]) {
    expect(isCameraValid({...city, latitude: invalid})).toBe(false);
    expect(isCameraValid({...city, longitude: invalid})).toBe(false);
    expect(isCameraValid({...city, zoom: invalid})).toBe(false);
  }
});

test('continuous pan, pinch and wheel updates collapse per gesture while revisits branch', () => {
  const first = Symbol();
  const second = Symbol();
  let history = moveCamera(INITIAL_HISTORY, fitted, city, first);
  const zoomIn = (current: MapCamera) => ({...current, zoom: current.zoom + 1});
  history = moveCamera(history, fitted, zoomIn, first);
  history = moveCamera(history, fitted, history.camera, first);
  history = moveCamera(history, fitted, zoomIn, first);
  expect(history.past).toEqual([fitted]);
  expect(history.camera?.zoom).toBe(14);
  history = moveCamera(history, fitted, zoomIn, second);
  history = moveCamera(history, fitted, zoomIn, {source: 'wheel', time: 10});
  history = moveCamera(history, fitted, zoomIn, {source: 'wheel', time: 50});
  history = moveCamera(history, fitted, zoomIn, {source: 'wheel', time: 500});
  history = moveCamera(history, fitted, zoomIn, {source: 'keys', time: 501});
  expect(history.past.map(camera => camera.zoom)).toEqual([2, 14, 15, 17, 18]);
  const previous = revisitCamera(history, fitted, 'past');
  expect(previous.camera?.zoom).toBe(18);
  expect(revisitCamera(previous, fitted, 'future').camera).toEqual(history.camera);
  const same = moveCamera(previous, fitted, previous.camera);
  expect(same.future).toHaveLength(1);
  const changed = moveCamera(previous, fitted, city);
  expect(changed.future).toHaveLength(0);
  expect(revisitCamera(changed, fitted, 'future')).toBe(changed);
});

test('history is bounded and stores the concrete camera of a responsive fit', () => {
  let history = INITIAL_HISTORY;
  expect(revisitCamera(history, fitted, 'past')).toBe(history);
  for (let index = 1; index <= 70; index++) {
    history = moveCamera(history, fitted, {...city, longitude: index});
  }
  expect(history.past).toHaveLength(50);
  expect(history.past[0].longitude).toBe(20);
  history = moveCamera(history, fitted, null);
  expect(history.camera).toBeNull();
  history = revisitCamera(history, fitted, 'past');
  expect(history.camera?.longitude).toBe(70);
  expect(revisitCamera(history, city, 'future').camera).toEqual(fitted);
});
