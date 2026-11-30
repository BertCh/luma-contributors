// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Deck, MapView} from '@deck.gl/core';
import {PathLayer} from '@deck.gl/layers';
import {PathStyleExtension} from '@deck.gl/extensions';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, test, vi} from 'vitest';
import {ResidentEditorPickingExtension} from '../../../examples/deck/kepler-compute/src/resident-editor-picking-extension';

test('WebGPU editor stroke returns its native feature ID and unprojects the sampled depth', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('WebGPU unavailable');
  const parent = document.createElement('div');
  document.body.append(parent);

  const longitude = -122.4;
  const latitude = 37.8;
  const altitude = 135;
  const data = [
    {
      path: [
        [longitude - 0.001, latitude + 0.001, altitude],
        [longitude + 0.001, latitude + 0.001, altitude]
      ]
    },
    {
      path: [
        [longitude - 0.001, latitude, altitude],
        [longitude + 0.001, latitude, altitude]
      ]
    }
  ];
  const layer = new PathLayer({
    id: 'kepler_editor_layer-geojson-polygons-stroke',
    data,
    getPath: feature => feature.path,
    getWidth: 12,
    widthUnits: 'pixels',
    billboard: true,
    pickable: true,
    extensions: [new PathStyleExtension({dash: true}), new ResidentEditorPickingExtension()]
  });
  let error: Error | undefined;
  const deck = new Deck({
    device,
    parent,
    width: 256,
    height: 256,
    useDevicePixels: false,
    views: new MapView({id: 'map'}),
    initialViewState: {longitude, latitude, zoom: 15, pitch: 45},
    layers: [layer],
    onError: next => {
      error = next;
    }
  });

  try {
    await vi.waitFor(
      () => {
        if (error) throw error;
        expect(deck.isInitialized).toBe(true);
        expect(layer.getModels()[0]?.pipeline.linkStatus).toBe('success');
      },
      {timeout: 10_000}
    );
    const [x, y] = deck.getViewports()[0].project([longitude, latitude, altitude]);
    const identity = await deck.pickObjectAsync({x, y});
    expect(identity?.index).toBe(1);
    expect(identity?.object).toBe(data[1]);

    const hit = await deck.pickObjectAsync({x, y, unproject3D: true});
    expect(hit?.index).toBe(1);
    expect(hit?.coordinate).toHaveLength(3);
    // The rasterized pixel center can differ from the requested CSS position.
    expect(Math.abs(hit!.coordinate![2] - altitude)).toBeLessThan(2);
    expect(error).toBeUndefined();
  } finally {
    deck.finalize();
    parent.remove();
  }
}, 30_000);
