// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core/api';
import {expect, test} from 'vitest';
import {canReplayMap, hasCompatibleResidentColors, type MapFrame} from '../src/map/deck/capture';
import type {ResidentOverlay} from '../src/map/deck';
import {createMapStyle} from '../src/map/layers';
import type {MapOverlay} from '../src/map/render';

const point: MapOverlay = {
  id: 'stations',
  features: [{type: 'Feature', properties: {}, geometry: {type: 'Point', coordinates: [-120, 33]}}],
  fills: ['#ff0000'],
  style: createMapStyle()
};
const frame: MapFrame = {
  layers: [point],
  size: {width: 640, height: 480},
  basemap: 'Dark',
  camera: {longitude: -120.5, latitude: 34.5, zoom: 7.4},
  showGrid: true,
  showLabels: true,
  device: null,
  highlightRows: []
};

test('Atlas export rejects replay of resident colors, including under a comparison overlay', () => {
  const device = {id: 'map'} as Device;
  const result: ResidentOverlay = {
    ...point,
    id: 'result',
    comparison: ['#0000ff'],
    resident: {
      format: 'rgba8unorm',
      buffer: {device} as Buffer,
      retain: () => () => {}
    }
  };
  expect(canReplayMap(frame)).toBe(true);
  expect(hasCompatibleResidentColors(frame)).toBe(true);
  const preview = {...frame, layers: [point, result], split: 0.5};
  expect(canReplayMap(preview)).toBe(false);
  expect(hasCompatibleResidentColors(preview)).toBe(false);
  expect(hasCompatibleResidentColors({...preview, device})).toBe(true);
  expect(hasCompatibleResidentColors({...preview, device: {id: 'map'} as Device})).toBe(false);
});
