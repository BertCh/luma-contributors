// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Deck} from '@deck.gl/core';
import {webgpuAdapter} from '@luma.gl/core/webgpu';
import {createElement, createRef, StrictMode} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, onTestFinished, test, vi} from 'vitest';
import {
  createMapStyle,
  MapViewport,
  type MapHandle,
  type MapOverlay,
  type MapViewportProps
} from '../src/map';
import {DeckMapViewport} from '../src/map/deck';

function mountViewport() {
  const host = document.createElement('div');
  host.style.cssText = 'display:grid;width:640px;height:500px';
  document.body.append(host);
  const root = createRoot(host);
  onTestFinished(() => {
    root.unmount();
    host.remove();
    vi.restoreAllMocks();
  });
  const ref = createRef<MapHandle>();
  const onSelect = vi.fn();
  const stations: MapOverlay = {
    id: 'stations',
    features: [
      {
        type: 'Feature',
        properties: {},
        geometry: {type: 'Point', coordinates: [0, 0]}
      }
    ],
    fills: ['#ff0000'],
    style: {...createMapStyle(), size: 10, opacity: 1}
  };
  const regions: MapOverlay = {
    ...stations,
    id: 'regions',
    fills: ['#0000ff'],
    features: [
      {
        type: 'Feature',
        properties: {},
        geometry: {
          type: 'Polygon',
          coordinates: [
            [
              [-1, -1],
              [1, -1],
              [1, 1],
              [-1, 1],
              [-1, -1]
            ]
          ]
        }
      }
    ]
  };
  const onUnavailable = vi.fn();
  function render(renderer: 'canvas' | 'webgpu', split?: number) {
    const props: MapViewportProps = {
      ref,
      active: stations.id,
      layers: [{...stations, comparison: ['#00ff00']}, regions],
      labels: ['Station'],
      initialBounds: [-2, -2, 2, 2],
      selected: null,
      highlighted: null,
      basemap: 'None',
      showGrid: false,
      showLabels: false,
      split,
      onDraw: vi.fn(),
      onFilter: vi.fn(),
      onSelect
    };
    const viewport =
      renderer === 'canvas'
        ? createElement(MapViewport, props)
        : createElement(DeckMapViewport, {...props, onUnavailable});
    flushSync(() => root.render(createElement(StrictMode, null, viewport)));
  }
  function inspect() {
    const canvas = host.querySelector('canvas[aria-label="Interactive map"]')!;
    flushSync(() =>
      canvas.dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter', bubbles: true}))
    );
  }
  function capture() {
    return ref.current!.capture();
  }
  return {host, render, inspect, capture, onSelect, onUnavailable};
}

async function centerPixel(capture: string) {
  const image = new Image();
  image.src = capture;
  await image.decode();
  const output = document.createElement('canvas');
  output.width = image.width;
  output.height = image.height;
  const context = output.getContext('2d')!;
  context.drawImage(image, 0, 0);
  return [...context.getImageData(output.width / 2, output.height / 2, 1, 1).data];
}

test('Canvas and WebGPU agree on the topmost feature across comparison and keyboard inspection', async () => {
  const create = vi.spyOn(webgpuAdapter, 'create');
  const redraw = vi.spyOn(Deck.prototype, 'redraw');
  const map = mountViewport();
  map.render('canvas');
  const primary = await centerPixel(map.capture());
  expect(primary).toEqual([255, 0, 0, 255]);
  map.render('canvas', 0.25);
  const comparison = await centerPixel(map.capture());
  expect(comparison).toEqual([0, 255, 0, 255]);
  map.inspect();
  expect(map.onSelect).toHaveBeenCalledWith(0);
  map.onSelect.mockClear();
  expect(create).not.toHaveBeenCalled();

  for (const [split, color] of [
    [undefined, primary],
    [0.25, comparison]
  ] as const) {
    map.render('webgpu', split);
    await vi.waitFor(
      async () => {
        redraw.mockClear();
        const image = map.capture();
        expect(redraw).toHaveBeenCalledWith('Workspace map capture');
        expect(await centerPixel(image)).toEqual(color);
      },
      {timeout: 10000}
    );
  }
  map.inspect();
  await vi.waitFor(() => expect(map.onSelect).toHaveBeenCalledWith(0));
  expect(map.onUnavailable).not.toHaveBeenCalled();
}, 30000);

test('a host can fall back to Canvas after the Deck adapter rejects startup', async () => {
  const create = vi.spyOn(webgpuAdapter, 'create').mockRejectedValue(new Error('No device'));
  const map = mountViewport();
  map.render('webgpu');
  await vi.waitFor(() => expect(map.onUnavailable).toHaveBeenCalledOnce(), {timeout: 10000});
  const attempts = create.mock.calls.length;
  expect(attempts).toBeGreaterThan(0);
  map.render('canvas');
  expect(map.host.querySelector('[data-renderer=canvas]')).toBeTruthy();
  expect(await centerPixel(map.capture())).toEqual([255, 0, 0, 255]);
  expect(create).toHaveBeenCalledTimes(attempts);
});
