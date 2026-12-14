// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {BitmapLayer} from '@deck.gl/layers';
import type {BitmapLayerProps} from '@deck.gl/layers';
import {Texture} from '@luma.gl/core/api';
import {utmToLngLat} from '../../engine/utm-projection';
import type {SceneContext, SceneInstance} from '../scene';
import {runSentinelL2A} from './sentinel-l2a.compute';
import {loadSentinelL2AInputs} from './sentinel-l2a-input';
import calibrationFixture from './sentinel-l2a-calibration.json';
import {makeSentinelL2ATile} from './sentinel-l2a-synthetic';

export type SentinelL2AOptions = {product: 'vegetation' | 'burnRatio' | 'sourceIndex'};

export async function createSentinelL2AScene(
  context: SceneContext<SentinelL2AOptions>
): Promise<SceneInstance<SentinelL2AOptions>> {
  const textures = new Map<SentinelL2AOptions['product'], Texture>();
  try {
    const synthetic = context.forceSynthetic;
    if (!synthetic) context.setStatus('Reading native Sentinel-2 windows');
    const inputs = synthetic
      ? makeSentinelL2ATile()
      : await loadSentinelL2AInputs(
          context.signal,
          calibrationFixture.references,
          calibrationFixture.version
        );
    context.setStatus('Masking, aligning and compositing the acquisitions');
    const {record, provenance, mosaic} = await runSentinelL2A(context.device, inputs, {
      signal: context.signal
    });
    const {grid} = provenance;
    const {width, height} = grid;
    const [, , west, , , north] = grid.affine;
    const east = west + width * 10;
    const south = north - height * 10;
    const [longitude, latitude] = utmToLngLat((west + east) / 2, (north + south) / 2, 10);
    if (synthetic) context.flyTo({longitude, latitude, zoom: 17.5}, {transitionMs: 0});
    const bounds: NonNullable<BitmapLayerProps['bounds']> = [
      utmToLngLat(west, south, 10),
      utmToLngLat(west, north, 10),
      utmToLngLat(east, north, 10),
      utmToLngLat(east, south, 10)
    ];
    const covered = mosaic.validity.reduce((count, valid) => count + valid, 0);
    const fallback = mosaic.sourceIndex.reduce(
      (count, sourceIndex) => count + Number(sourceIndex === 1),
      0
    );
    context.setReadout(
      'coverage',
      `${covered.toLocaleString()} / ${(width * height).toLocaleString()}`
    );
    context.setReadout('fallback', fallback);
    context.setReadout('recorded', `${record.graphs[0].nodes.length} graph nodes`);
    context.setReadout('inputSource', provenance.dataset.attribution);
    context.setStatus('');

    function getTexture(product: SentinelL2AOptions['product']): Texture {
      const cached = textures.get(product);
      if (cached) return cached;
      const pixels = new Uint8Array(width * height * 4);
      for (let index = 0; index < mosaic.validity.length; index++) {
        if (mosaic.validity[index] === 0) continue;
        let color: readonly number[];
        if (product === 'sourceIndex') {
          color = mosaic.sourceIndex[index] === 0 ? [43, 141, 170] : [222, 131, 62];
        } else {
          const weight = (Math.min(1, Math.max(-1, mosaic[product][index])) + 1) * 0.5;
          const low = product === 'vegetation' ? [132, 68, 49] : [162, 66, 43];
          const high = product === 'vegetation' ? [48, 173, 107] : [75, 160, 181];
          color = low.map((channel, component) =>
            Math.round(channel + (high[component] - channel) * weight)
          );
        }
        pixels.set([...color, 255], index * 4);
      }
      const texture = context.device.createTexture({
        id: `sentinel-l2a-${product}`,
        width,
        height,
        format: 'rgba8unorm',
        data: pixels,
        usage: Texture.SAMPLE | Texture.COPY_DST,
        sampler: {minFilter: 'nearest', magFilter: 'nearest'}
      });
      textures.set(product, texture);
      return texture;
    }

    return {
      getCompiledGraphs: () => [],
      encode() {},
      setOption: () => context.requestLayers(),
      onAction(action) {
        if (action !== 'copyRecord') return;
        void copyRecord();
      },
      getLayers: () => [
        new BitmapLayer({
          id: 'sentinel-l2a-mosaic',
          image: getTexture(context.options.product),
          bounds,
          textureParameters: {minFilter: 'nearest', magFilter: 'nearest'},
          pickable: false
        })
      ],
      destroy() {
        for (const texture of textures.values()) texture.destroy();
        textures.clear();
      }
    };

    async function copyRecord(): Promise<void> {
      try {
        await navigator.clipboard.writeText(JSON.stringify(record, null, 2));
        if (!context.signal.aborted) context.setReadout('recorded', 'Record copied as JSON');
      } catch {
        if (!context.signal.aborted) context.setReadout('recorded', 'Could not copy the record');
      }
    }
  } catch (error) {
    for (const texture of textures.values()) texture.destroy();
    throw error;
  }
}
