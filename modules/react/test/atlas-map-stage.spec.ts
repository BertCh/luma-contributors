// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement, createRef, StrictMode} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, onTestFinished, test, vi} from 'vitest';
import {createMapStyle, type MapHandle, type MapViewportProps} from '../src/map';
import ResidentPreview from '../src/workspace/resident-preview';
import {MapStage, type MapRenderer} from '../src/workspace/map-stage';
import {acquireSharedDevice} from '../src/workspace/processing/gpu/device';
import {processingTools} from '../src/workspace/processing/registry';
import {runResidentTool} from '../src/workspace/resident-result';
import {createLayer} from '../src/workspace/session';
import {luma} from '@luma.gl/core';

test('the map and a tool use one device and retain camera and drawing state on renderer changes', async () => {
  const host = document.createElement('div');
  host.style.cssText = 'display:grid;width:640px;height:500px';
  document.body.append(host);
  const root = createRoot(host);
  onTestFinished(() => {
    root.unmount();
    host.remove();
  });
  const layer = createLayer(
    {
      name: 'Sites',
      features: [5, 2, 8].map((score, index) => ({
        type: 'Feature',
        geometry: {type: 'Point', coordinates: [index, 0]},
        properties: {score}
      }))
    },
    'sites'
  );
  const ref = createRef<MapHandle>();
  const props: MapViewportProps = {
    ref,
    active: layer.id,
    layers: [
      {
        id: layer.id,
        features: layer.features,
        fills: ['#ff0000', '#ff0000', '#ff0000'],
        style: createMapStyle()
      }
    ],
    initialBounds: [-2, -2, 2, 2],
    selected: null,
    highlighted: null,
    labels: [],
    basemap: 'None',
    showGrid: false,
    showLabels: false,
    onDraw: vi.fn(),
    onFilter: vi.fn(),
    onSelect: vi.fn()
  };
  const tool = processingTools.find(item => item.id === 'rank')!;
  const toolInput = {layer, layers: [layer], kind: layer.kind, rows: [0, 1, 2]};
  function render(renderer?: MapRenderer, preview = false) {
    flushSync(() =>
      root.render(
        createElement(
          StrictMode,
          null,
          createElement(MapStage, {...props, renderer}),
          preview &&
            createElement(ResidentPreview, {
              tool,
              input: toolInput,
              values: {field: 'score'},
              onPublish() {}
            })
        )
      )
    );
  }
  render('canvas');
  const camera = {longitude: 1, latitude: 2, zoom: 7};
  flushSync(() => ref.current!.setCamera(camera));
  const draw = () => host.querySelector<HTMLButtonElement>('[aria-label="Draw line"]')!;
  flushSync(() => draw().click());
  flushSync(() =>
    host
      .querySelector('canvas[aria-label="Interactive map"]')!
      .dispatchEvent(new KeyboardEvent('keydown', {key: ' ', bubbles: true}))
  );
  function checkState() {
    expect(ref.current!.getCamera()).toEqual(camera);
    expect(draw().getAttribute('aria-pressed')).toBe('true');
    expect(host.textContent).toContain('1 vertex');
  }
  checkState();
  render();
  await vi.waitFor(() => expect(host.querySelector('.gis-deck-surface canvas')).toBeTruthy(), {
    timeout: 10000
  });
  const lease = await acquireSharedDevice();
  try {
    expect(lease.device.canvasContext?.htmlCanvas).toBe(
      host.querySelector('.gis-deck-surface canvas')
    );
    checkState();
    const defaultCanvas = lease.device.canvasContext;
    const createDevice = vi.spyOn(luma, 'createDevice');
    try {
      render(undefined, true);
      await vi.waitFor(() => expect(host.querySelector('.lab-resident canvas')).toBeTruthy(), {
        timeout: 10000
      });
      expect(lease.device.canvasContext).toBe(defaultCanvas);
      expect(createDevice).not.toHaveBeenCalled();
    } finally {
      createDevice.mockRestore();
    }
    const result = await runResidentTool(tool, {
      ...toolInput,
      values: {field: 'score'},
      signal: new AbortController().signal
    });
    try {
      expect(result.device).toBe(lease.device);
      await expect(result.readRows(0, 1)).resolves.toEqual([{row: 0, value: 2}]);
      render('canvas');
      checkState();
      expect(host.querySelector('.gis-deck-surface')).toBeNull();
      await expect(result.readRows(0, 1)).rejects.toThrow(/withdrawn/);
    } finally {
      result.destroy();
    }
  } finally {
    lease.release();
  }
}, 30000);
