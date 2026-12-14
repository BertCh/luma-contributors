// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {type Deck, OrthographicView} from '@deck.gl/core';
import {ScatterplotLayer} from '@deck.gl/layers';
import {ScatterplotLayer as ReactScatterplotLayer} from '@deck.gl/react/layers';
import {Buffer, type Device, luma} from '@luma.gl/core/api';
import {webgpuAdapter} from '@luma.gl/core/webgpu';
import {createElement, type ReactNode} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, it, vi} from 'vitest';
import {Choropleth} from '../src/cartography';
import {Analysis} from '../src/core/analysis';
import {AnalysisDeckGL} from '../src/core/deck';
import {createNetworkReachabilitySession, ReachabilityMap} from '../src/network';

it('replaces a polygon with reachability across a delayed Deck update and releases it to a plain replacement', async () => {
  const host = document.createElement('div');
  const canvasHome = document.createElement('div');
  canvasHome.style.cssText = 'position: relative; width: 64px; height: 64px';
  document.body.append(host, canvasHome);
  const root = createRoot(host);
  let device: Device | undefined;
  let polygonValues: Buffer | undefined;
  let session: Awaited<ReturnType<typeof createNetworkReachabilitySession>> | undefined;
  try {
    device = await luma.createDevice({
      type: 'webgpu',
      adapters: [webgpuAdapter],
      createCanvasContext: {container: canvasHome, useDevicePixels: false}
    });
    session = await createNetworkReachabilitySession(device, {
      network: {
        offsets: Uint32Array.of(0, 1, 1),
        neighbors: Uint32Array.of(1),
        weights: Float32Array.of(1)
      }
    });
    const result = await session.run(0);
    const views = new OrthographicView({id: 'map'});
    const initialViewState = {target: [0, 0, 0] as [number, number, number], zoom: 0};
    const onDeckChange = vi.fn<(deck: Deck | null) => void>();
    const onDeviceInitialized = vi.fn();
    const onError = vi.fn();
    const layerId = 'reachability';
    const waitForDeck = {timeout: 10000};
    polygonValues = device.createBuffer({
      data: Float32Array.of(0.5),
      usage: Buffer.STORAGE | Buffer.COPY_DST
    });
    const releasePolygon = vi.fn();

    function render(layer: ReactNode) {
      flushSync(() => {
        root.render(
          createElement(
            Analysis,
            {device},
            createElement(
              AnalysisDeckGL<OrthographicView>,
              {
                parent: canvasHome,
                views,
                initialViewState,
                width: 64,
                height: 64,
                useDevicePixels: false,
                onDeckChange,
                onDeviceInitialized,
                onError
              },
              layer
            )
          )
        );
      });
    }

    render(
      createElement(Choropleth, {
        id: layerId,
        data: {
          count: 1,
          vertices: Float32Array.of(-8, -8, 8, -8, 8, 8, -8, 8),
          ringOffsets: Uint32Array.of(0, 4),
          polygonOffsets: Uint32Array.of(0, 1),
          featureOffsets: Uint32Array.of(0, 1),
          columns: {}
        },
        domain: [0, 1],
        values: polygonValues,
        retainAnalysis: () => releasePolygon,
        onSelect: vi.fn()
      })
    );
    await vi.waitFor(() => expect(onDeviceInitialized).toHaveBeenCalledWith(device), waitForDeck);
    const deck = onDeckChange.mock.lastCall?.[0];
    if (!deck) throw new Error('Expected Deck to mount');
    await vi.waitFor(async () => {
      expect(onError).not.toHaveBeenCalled();
      expect((await deck.pickObjectAsync({x: 32, y: 32}))?.layer?.id).toBe('reachability-analysis');
    }, waitForDeck);
    const applyProps = deck.setProps.bind(deck);
    const deferred = vi.fn<(props: Parameters<Deck['setProps']>[0]) => void>();
    const delayUpdate = vi.spyOn(deck, 'setProps').mockImplementation(props => {
      if (props.layers?.some(layer => layer instanceof ScatterplotLayer)) deferred(props);
      else applyProps(props);
    });
    try {
      render(
        createElement(ReachabilityMap, {
          id: layerId,
          result,
          positions: Float32Array.of(-12, 0, 0, 0),
          maximumCost: 2,
          onSelect: vi.fn()
        })
      );
      await vi.waitFor(() => expect(deferred).toHaveBeenCalled(), waitForDeck);
      expect(deck.props.layers).toContainEqual(
        expect.objectContaining({id: 'reachability-analysis'})
      );
      expect(deck.props.layers?.some(layer => layer instanceof ScatterplotLayer)).toBe(false);
      expect(releasePolygon).not.toHaveBeenCalled();
      session.destroy();
      expect(result.costs.destroyed).toBe(false);
    } finally {
      delayUpdate.mockRestore();
    }

    const delayedProps = deferred.mock.lastCall?.[0];
    if (!delayedProps) throw new Error('Expected a pending reachability layer');
    applyProps(delayedProps);
    await vi.waitFor(async () => {
      expect(onError).not.toHaveBeenCalled();
      expect((await deck.pickObjectAsync({x: 32, y: 32}))?.layer?.id).toBe(
        'reachability-analysis-reachability'
      );
      expect(releasePolygon).toHaveBeenCalledOnce();
    }, waitForDeck);

    const plainPoints: {position: [number, number]}[] = [{position: [0, 0]}];
    render(
      createElement(ReactScatterplotLayer<(typeof plainPoints)[number]>, {
        id: layerId,
        data: plainPoints,
        getPosition: point => point.position,
        getRadius: 4,
        radiusUnits: 'pixels',
        pickable: true
      })
    );
    await vi.waitFor(async () => {
      expect(onError).not.toHaveBeenCalled();
      expect((await deck.pickObjectAsync({x: 32, y: 32}))?.layer?.id).toBe(layerId);
      expect(result.costs.destroyed).toBe(true);
    }, waitForDeck);
  } finally {
    root.unmount();
    session?.destroy();
    polygonValues?.destroy();
    device?.destroy();
    host.remove();
    canvasHome.remove();
  }
}, 60000);
