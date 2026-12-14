// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Deck} from '@deck.gl/core';
import type {Buffer, Device} from '@luma.gl/core/api';
import {describe, expect, it, vi} from 'vitest';
import {createLeases} from '../src/core/resources';
import {
  getMapBatches,
  getMapColors,
  packPartColors,
  parseMapColor
} from '../src/map/deck/attributes';
import {
  fromDeckCamera,
  getDeckProjection,
  getDeckViews,
  toDeckCamera,
  toDeckPosition
} from '../src/map/deck/camera';
import {
  buildHighlightLayers,
  buildOverlayLayers,
  buildPickingLayers,
  filterLayer,
  usesCanvasPicking
} from '../src/map/deck/layers';
import {getRootLayers, watchMapDevice} from '../src/map/deck/lifecycle';
import {createResidentLeases, type ResidentOverlay} from '../src/map/deck/resident';
import type {MapFeature} from '../src/map/features';
import {createMapStyle} from '../src/map/layers';
import {type Coordinate, getTransform, MAX_LATITUDE} from '../src/map/projection';

describe('Deck workspace map inputs', () => {
  it('packs RGBA once per identity, keeping the source alpha and dimming excluded rows', () => {
    expect(parseMapColor('#09fa')).toEqual([0, 153, 255, 170]);
    expect(parseMapColor(' #12345678 ')).toEqual([18, 52, 86, 120]);
    expect(parseMapColor('rgb(100% 0% 50% / 20%)')).toEqual([255, 0, 128, 51]);
    expect(parseMapColor('rgba(5, 45, 300, 0.5)')).toEqual([5, 45, 255, 128]);
    expect(parseMapColor('transparent')).toEqual([0, 0, 0, 0]);
    expect(parseMapColor('#oops')).toBeUndefined();

    const features: MapFeature[] = [0, 1, 2].map(longitude => ({
      type: 'Feature',
      geometry: {type: 'Point', coordinates: [longitude, 0]},
      properties: {}
    }));
    const overlay = {
      id: 'rows',
      features,
      style: {...createMapStyle(), color: '#204060', opacity: 0.8},
      fills: ['#f00a', '#00ff00'],
      comparison: ['#ff0'],
      included: new Set([0, 2])
    };
    const primary = getMapColors(overlay, '#fff');
    expect(primary.fills).toEqual(Uint8Array.of(255, 0, 0, 136, 0, 255, 0, 18, 32, 64, 96, 204));
    expect(primary.strokes).toEqual(
      Uint8Array.of(255, 255, 255, 204, 255, 255, 255, 18, 255, 255, 255, 204)
    );
    expect(getMapColors(overlay, '#fff')).toBe(primary);
    expect(getMapColors(overlay, '#fff', true).fills.slice(0, 4)).toEqual(
      Uint8Array.of(255, 255, 0, 204)
    );
    expect(packPartColors([{row: 1}, {row: 0}, {row: 1}], primary.fills)).toEqual(
      Uint8Array.of(0, 255, 0, 18, 255, 0, 0, 136, 0, 255, 0, 18)
    );
  });

  it('batches mixed geometry in source order and preserves multipart row and hole identity', () => {
    const boundary = [
      [-1, -1],
      [1, -1],
      [1, 1],
      [-1, 1],
      [-1, -1]
    ];
    const hole = [
      [-0.5, -0.5],
      [-0.5, 0.5],
      [0.5, 0.5],
      [0.5, -0.5],
      [-0.5, -0.5]
    ];
    const features: MapFeature[] = [
      {
        type: 'Feature',
        properties: {},
        geometry: {
          type: 'MultiPoint',
          coordinates: [
            [0, 0, 43],
            [20, 90]
          ]
        }
      },
      {type: 'Feature', properties: {}, geometry: {type: 'Polygon', coordinates: [boundary, hole]}},
      {
        type: 'Feature',
        properties: {},
        geometry: {
          type: 'MultiLineString',
          coordinates: [
            [
              [1, 2],
              [3, 4]
            ],
            [
              [-1, -2],
              [-3, -4]
            ]
          ]
        }
      },
      {type: 'Feature', properties: {}, geometry: {type: 'Point', coordinates: [0, 0]}}
    ];
    const batches = getMapBatches(features);
    expect(batches.map(batch => batch.kind)).toEqual(['point', 'polygon', 'line', 'point']);
    expect(batches.map(batch => batch.parts.map(part => part.row))).toEqual([
      [0, 0],
      [1],
      [2, 2],
      [3]
    ]);
    expect(batches[0].parts[0].geometry).toEqual([128, 128]);
    expect(batches[0].parts[1].geometry).toEqual(toDeckPosition([20, MAX_LATITUDE]));
    expect(batches[1].parts[0].geometry).toEqual([
      boundary.map(toDeckPosition),
      hole.map(toDeckPosition)
    ]);
    expect(getMapBatches(features)).toBe(batches);
  });

  it('reuses overlay data and assigns only comparison variants to the clipped views', () => {
    const features: MapFeature[] = [
      {type: 'Feature', properties: {}, geometry: {type: 'Point', coordinates: [0, 0]}}
    ];
    const shared = {id: 'bottom', features, fills: ['#f00'], style: createMapStyle()};
    const clipped = {...shared, id: 'top', comparison: ['#00f']};
    const overlays = [clipped, shared];
    const first = buildOverlayLayers(overlays, '#fff', true, null);
    const next = buildOverlayLayers(overlays, '#fff', true, null);
    expect(first.layers).toHaveLength(3);
    const [bottom, left, right] = next.layers;
    expect(bottom.id).toContain('bottom');
    expect(next.layers.map(layer => layer.props.data)).toEqual(
      first.layers.map(layer => layer.props.data)
    );
    expect(left.props.data).toBe(first.layers[1].props.data);
    const visible = (layer: typeof left, id: string) =>
      filterLayer({layer, viewport: {id}, isPicking: false}, next.primary, next.comparison);
    expect([bottom, left, right].map(layer => visible(layer, 'workspace-primary'))).toEqual([
      true,
      true,
      false
    ]);
    expect([bottom, left, right].map(layer => visible(layer, 'workspace-comparison'))).toEqual([
      true,
      false,
      true
    ]);
  });

  it('keeps saved cameras and both comparison views on the Canvas pixel projection', () => {
    const size = {width: 641, height: 501};
    for (const zoom of [-2, 5.5, 22]) {
      const camera = {longitude: 17.25, latitude: 62.125, zoom};
      const roundTrip = fromDeckCamera(toDeckCamera(camera));
      expect(roundTrip.longitude).toBeCloseTo(camera.longitude, 12);
      expect(roundTrip.latitude).toBeCloseTo(camera.latitude, 12);
      expect(roundTrip.zoom).toBe(zoom);
      const canvas = getTransform(camera, size);
      const deck = getDeckProjection(camera, size);
      const clips = getDeckViews(size, 0.43);
      const state = clips.viewState(camera);
      for (const pixel of [
        [100, 209],
        [444, 260]
      ] satisfies Coordinate[]) {
        const position = canvas.world(pixel);
        expect(deck.world(pixel)[0]).toBeCloseTo(position[0], 9);
        expect(deck.world(pixel)[1]).toBeCloseTo(position[1], 9);
        if (Math.abs(position[1]) > MAX_LATITUDE) continue;
        for (const view of clips.views) {
          const viewport = view.makeViewport({...size, viewState: state[view.id]});
          const [horizontal, vertical] = viewport!.project(toDeckPosition(position), {
            topLeft: true
          });
          expect(horizontal + viewport!.x).toBeCloseTo(pixel[0], 5);
          expect(vertical).toBeCloseTo(pixel[1], 5);
        }
      }
    }
    expect(getDeckViews(size, 0).views).toHaveLength(1);
    expect(getDeckViews(size, 1).views).toHaveLength(1);
  });
});

const pointRow: MapFeature = {
  type: 'Feature',
  properties: {},
  geometry: {type: 'Point', coordinates: [0, 0]}
};
const lineRow: MapFeature = {
  type: 'Feature',
  properties: {},
  geometry: {
    type: 'LineString',
    coordinates: [
      [-1, 0],
      [1, 0]
    ]
  }
};
const mixed = {
  id: 'mixed',
  features: [pointRow, lineRow],
  fills: [],
  style: createMapStyle()
};

it('keeps picking and highlight IDs distinct across geometry and limits mixed-run picking layers', () => {
  const pointLayers = buildPickingLayers({...mixed, features: [pointRow]});
  const lineLayers = buildPickingLayers({...mixed, features: [lineRow]});
  expect(pointLayers[0].id).not.toBe(lineLayers[0].id);
  const pointMarks = new Set(buildHighlightLayers(mixed, [0]).map(layer => layer.id));
  const lineMarks = buildHighlightLayers(mixed, [1]);
  expect(lineMarks.every(layer => !pointMarks.has(layer.id))).toBe(true);

  const alternatingRows = {
    ...mixed,
    features: Array.from({length: 300}, (_, row) => (row % 2 ? lineRow : pointRow))
  };
  expect(usesCanvasPicking(alternatingRows)).toBe(true);
  expect(buildPickingLayers(alternatingRows)).toEqual([]);
});

it('keeps binary data and gives replacement roots and returning layers fresh descriptors', () => {
  const [template] = buildOverlayLayers([mixed], '#fff', false, null).layers;
  const firstRoot = {} as Deck;
  const nextRoot = {} as Deck;
  const [first] = getRootLayers(firstRoot, [template]);
  const [next] = getRootLayers(nextRoot, [template]);
  expect(next).not.toBe(first);
  expect(next.props.data).toBe(first.props.data);
  expect(getRootLayers(nextRoot, [template])[0]).toBe(next);
  getRootLayers(nextRoot, []);
  expect(getRootLayers(nextRoot, [template])[0]).not.toBe(next);
});

it('subscribes only live maps to one device-loss promise across repeated mounts', async () => {
  let lose!: (info: Awaited<Device['lost']>) => void;
  const lost = new Promise<Awaited<Device['lost']>>(resolve => {
    lose = resolve;
  });
  const observePromise = vi.spyOn(lost, 'then');
  const device = {lost, isLost: false};
  const retired = vi.fn();
  for (let mount = 0; mount < 8; mount++) watchMapDevice(device, retired)();
  const active = vi.fn();
  watchMapDevice(device, active);
  expect(observePromise).toHaveBeenCalledOnce();
  lose({reason: 'unknown', message: 'device lost in test'});
  await Promise.resolve();
  expect(retired).not.toHaveBeenCalled();
  expect(active).toHaveBeenCalledExactlyOnceWith(new Error('device lost in test'));
  const late = vi.fn();
  watchMapDevice(device, late)();
  await Promise.resolve();
  expect(late).not.toHaveBeenCalled();
});

it('retains unchanged startup sources across overlay refreshes after the producer retires', () => {
  const dispose = vi.fn();
  const sourceLease = createLeases('resident test', dispose);
  const retain = vi.fn(sourceLease.retain);
  const resident = {format: 'rgba8unorm', buffer: {} as Buffer, retain} as const;
  const overlay: ResidentOverlay = {...mixed, resident};
  const mounts = createResidentLeases();
  mounts.update([overlay]);
  sourceLease.release();
  mounts.update([{...overlay}]);
  expect(dispose).not.toHaveBeenCalled();
  expect(retain).toHaveBeenCalledOnce();
  const refreshed: ResidentOverlay = {...overlay, resident: {...resident}};
  mounts.update([refreshed]);
  expect(dispose).not.toHaveBeenCalled();
  mounts.update([]);
  expect(dispose).toHaveBeenCalledOnce();
});
