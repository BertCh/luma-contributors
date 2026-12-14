// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Deck, type Layer, OrthographicView, type UpdateParameters} from '@deck.gl/core';
import {BitmapLayer} from '@deck.gl/layers';
import {BitmapLayer as ReactBitmapLayer} from '@deck.gl/react/layers';
import {Buffer, luma, Texture} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {webgpuAdapter} from '@luma.gl/core/webgpu';
import {createElement, type ReactNode} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, it, vi} from 'vitest';
import {Choropleth} from '../src/cartography';
import {Analysis} from '../src/core/analysis';
import {AnalysisDeckGL} from '../src/core/deck';
import {createLeases} from '../src/core/resources';
import {createIDWSession} from '../src/interpolation/session';
import type {PolygonDataset} from '../src/statistics/types';
import {getRasterLayerProps} from '../src/terrain/layer';
import {RasterMap} from '../src/terrain/raster';
import {createTerrainSession, type TerrainResult} from '../src/terrain/terrain';

const grid = {
  width: 5,
  height: 5,
  affine: [2, 0, 0, 0, -2, 10],
  pixelInterpretation: 'area'
} as const;

async function readCenter(buffer: Buffer) {
  const bytes = await buffer.readAsync(12 * 4, 4);
  return new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getFloat32(0, true);
}

it('reuses uploaded elevation and derivative bands across illumination changes and Deck draws', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Terrain requires WebGPU');
  // A plane rising one metre per metre to the east faces west.
  const elevation = Float32Array.from({length: 25}, (_, index) => 2 * (index % 5));
  const session = await createTerrainSession(device, {grid});
  const parent = document.createElement('div');
  document.body.append(parent);
  let deck: Deck | undefined;
  let failure: Error | undefined;
  try {
    const result = session.run({elevation, azimuthDegrees: 270, altitudeDegrees: 45});
    expect(result.isCurrent()).toBe(true);
    expect(await readCenter(result.slope)).toBeCloseTo(45, 2);
    expect(await readCenter(result.aspect)).toBeCloseTo(270, 2);
    expect(await readCenter(result.hillshade)).toBeCloseTo(1, 5);
    const uploads = vi.spyOn(result.elevation, 'write');
    const changed = session.run({elevation, azimuthDegrees: 90, altitudeDegrees: 45});
    expect(result.isCurrent()).toBe(false);
    expect(changed.isCurrent()).toBe(true);
    expect(uploads).not.toHaveBeenCalled();
    expect(changed.revision).toBe(result.revision + 1);
    expect(changed.elevation).toBe(result.elevation);
    expect(changed.hillshade).toBe(result.hillshade);
    expect(await readCenter(changed.hillshade)).toBeCloseTo(0, 5);

    const reads = vi.spyOn(result.slope, 'readAsync');
    const layer = new BitmapLayer(
      getRasterLayerProps({
        id: 'resident-slope',
        bounds: [-2, -2, 2, 2],
        width: grid.width,
        height: grid.height,
        domain: [0, 90],
        values: result.slope,
        retain: result.retain
      })
    );
    deck = new Deck({
      device,
      parent,
      width: 64,
      height: 64,
      useDevicePixels: false,
      initialViewState: {latitude: 0, longitude: 0, zoom: 3},
      layers: [layer],
      onError: error => {
        failure = error;
      }
    });
    await vi.waitFor(
      () => {
        if (failure) throw failure;
        expect(layer.getModels()[0]?.pipeline.linkStatus).toBe('success');
      },
      {timeout: 5000}
    );
    session.destroy();
    expect(changed.isCurrent()).toBe(false);
    expect(result.slope.destroyed).toBe(false);
    deck.redraw('draw retained slope');
    expect(failure).toBeUndefined();
    expect(reads).not.toHaveBeenCalled();
    deck.finalize();
    deck = undefined;
    expect(result.slope.destroyed).toBe(true);
    expect(result.elevation.destroyed).toBe(true);
    expect(() => session.run({elevation})).toThrow('unavailable');
  } finally {
    vi.restoreAllMocks();
    deck?.finalize();
    parent.remove();
    session.destroy();
  }
}, 30000);

it('pins RasterMap before its first Deck update, reuses its mesh and releases it for a plain bitmap', async () => {
  const host = document.createElement('div');
  const container = document.createElement('div');
  const canvas = document.createElement('canvas');
  host.append(canvas, container);
  document.body.append(host);
  const device = await luma.createDevice({
    type: 'webgpu',
    adapters: [webgpuAdapter],
    createCanvasContext: {canvas, useDevicePixels: false}
  });
  const session = await createTerrainSession(device, {grid});
  const result = session.run({elevation: new Float32Array(25)});
  const root = createRoot(container);
  const view = new OrthographicView({id: 'raster'});
  const callerId = 'style-only';
  const analysisId = 'style-only-analysis-raster';
  const plainImage = {width: 1, height: 1, data: Uint8Array.of(255, 255, 255, 255)};
  const onError = vi.fn();
  const update = vi.spyOn(BitmapLayer.prototype, 'updateState');
  const createMesh = vi.spyOn(
    BitmapLayer.prototype as unknown as {_createMesh(): unknown},
    '_createMesh'
  );
  const retired = vi.fn();
  function onDeviceInitialized() {
    session.destroy();
    retired({
      updated: update.mock.calls.some(([{props}]) => props.id === analysisId),
      destroyed: result.slope.destroyed
    });
  }
  function draw(opacity: number, right: number, plain = false) {
    flushSync(() =>
      root.render(
        createElement(
          Analysis,
          {device},
          createElement(
            AnalysisDeckGL<OrthographicView>,
            {
              parent: host,
              views: view,
              onError,
              onDeviceInitialized,
              width: 64,
              height: 64,
              useDevicePixels: false
            },
            plain
              ? createElement(ReactBitmapLayer, {
                  id: callerId,
                  bounds: [-2, -2, right, 2],
                  image: plainImage,
                  opacity
                })
              : createElement(RasterMap, {
                  id: callerId,
                  values: result.slope,
                  retain: result.retain,
                  width: grid.width,
                  height: grid.height,
                  bounds: [-2, -2, right, 2],
                  opacity,
                  domain: [0, opacity + 1],
                  palette: opacity === 1 ? 'grayscale' : 'terrain'
                })
          )
        )
      )
    );
  }
  async function expectUpdate(opacity: number, right: number, id = analysisId) {
    await vi.waitFor(
      () => {
        expect(onError).not.toHaveBeenCalled();
        expect(
          update.mock.calls.some(
            ([{props}]) =>
              props.id === id && props.opacity === opacity && props.bounds?.[2] === right
          )
        ).toBe(true);
      },
      {timeout: 10000}
    );
  }
  try {
    draw(1, 2);
    await expectUpdate(1, 2);
    expect(retired).toHaveBeenCalledExactlyOnceWith({updated: false, destroyed: false});
    const meshCount = createMesh.mock.calls.length;
    expect(meshCount).toBeGreaterThan(0);
    draw(0.5, 2);
    await expectUpdate(0.5, 2);
    draw(0.75, 2);
    await expectUpdate(0.75, 2);
    expect(createMesh).toHaveBeenCalledTimes(meshCount);
    draw(0.75, 3);
    await expectUpdate(0.75, 3);
    expect(createMesh).toHaveBeenCalledTimes(meshCount + 1);
    draw(0.75, 3, true);
    await expectUpdate(0.75, 3, callerId);
    await vi.waitFor(() => expect(result.slope.destroyed).toBe(true));
    expect(result.elevation.destroyed).toBe(true);
  } finally {
    root.unmount();
    host.remove();
    update.mockRestore();
    createMesh.mockRestore();
    session.destroy();
    device.destroy();
  }
}, 30000);

it('switches from a choropleth to a raster and back under one caller ID', async () => {
  const host = document.createElement('div');
  const container = document.createElement('div');
  const canvas = document.createElement('canvas');
  host.append(canvas, container);
  document.body.append(host);
  const device = await luma.createDevice({
    type: 'webgpu',
    adapters: [webgpuAdapter],
    createCanvasContext: {canvas, useDevicePixels: false}
  });
  const color = device.createTexture({
    width: 64,
    height: 64,
    format: 'rgba8unorm',
    usage: Texture.RENDER | Texture.COPY_SRC
  });
  const framebuffer = device.createFramebuffer({
    width: 64,
    height: 64,
    colorAttachments: [color],
    depthStencilAttachment: 'depth24plus'
  });
  const staging = device.createBuffer({
    byteLength: 64 * 64 * 4,
    usage: Buffer.COPY_DST | Buffer.MAP_READ
  });
  const root = createRoot(container);
  const view = new OrthographicView({id: 'raster-family'});
  const initialViewState = {target: [0, 0, 0] as [number, number, number], zoom: 0};
  const onError = vi.fn();
  let currentDeck: Deck | null = null;
  const onDeckChange = (deck: Deck | null) => {
    currentDeck = deck;
  };
  const callerId = 'shared-result';
  const data: PolygonDataset = {
    count: 1,
    vertices: Float32Array.of(-20, -20, 20, -20, 20, 20, -20, 20),
    ringOffsets: Uint32Array.of(0, 4),
    polygonOffsets: Uint32Array.of(0, 1),
    featureOffsets: Uint32Array.of(0, 1),
    columns: {}
  };
  function createPolygon(value: number) {
    const values = device.createBuffer({usage: Buffer.STORAGE, data: Float32Array.of(value)});
    const leases = createLeases('Choropleth fixture', () => values.destroy());
    const retire = leases.retain();
    leases.release();
    const layer = createElement(Choropleth, {
      id: callerId,
      data,
      values,
      domain: [0, 1],
      retainAnalysis: leases.retain,
      onSelect: vi.fn()
    });
    return {values, layer, retire};
  }
  function render(layer: ReactNode) {
    flushSync(() =>
      root.render(
        createElement(
          Analysis,
          {device},
          createElement(
            AnalysisDeckGL<OrthographicView>,
            {
              parent: host,
              views: view,
              initialViewState,
              onError,
              onDeckChange,
              width: 64,
              height: 64,
              useDevicePixels: false,
              _framebuffer: framebuffer
            },
            layer
          )
        )
      )
    );
  }
  const first = createPolygon(0);
  const last = createPolygon(1);
  const session = await createTerrainSession(device, {grid});
  const result = session.run({elevation: new Float32Array(25)});
  async function expectPolygon() {
    await vi.waitFor(
      async () => {
        expect(onError).not.toHaveBeenCalled();
        expect((await currentDeck?.pickObjectAsync({x: 32, y: 32}))?.layer?.id).toBe(
          'shared-result-analysis'
        );
      },
      {timeout: 10000}
    );
  }
  try {
    render(first.layer);
    await expectPolygon();
    first.retire();
    expect(first.values.destroyed).toBe(false);

    render(
      createElement(RasterMap, {
        id: callerId,
        values: result.hillshade,
        retain: result.retain,
        width: grid.width,
        height: grid.height,
        bounds: [-20, -20, 20, 20],
        domain: [0, 1],
        palette: 'grayscale'
      })
    );
    await vi.waitFor(
      async () => {
        expect(onError).not.toHaveBeenCalled();
        expect(first.values.destroyed).toBe(true);
        currentDeck?.redraw('read replacement raster');
        color.readBuffer({width: 64, height: 64}, staging);
        const pixels = await staging.readAsync();
        const [red, green, blue] = pixels.subarray((32 * 64 + 32) * 4);
        expect(red).toBeGreaterThan(64);
        expect(red).toBeLessThan(245);
        expect(green).toBe(red);
        expect(blue).toBe(red);
      },
      {timeout: 10000}
    );
    session.destroy();
    expect(result.hillshade.destroyed).toBe(false);

    render(last.layer);
    await expectPolygon();
    await vi.waitFor(() => expect(result.hillshade.destroyed).toBe(true));
    expect(result.elevation.destroyed).toBe(true);
    last.retire();
    expect(last.values.destroyed).toBe(false);
    render(null);
    await vi.waitFor(() => expect(last.values.destroyed).toBe(true));
  } finally {
    root.unmount();
    host.remove();
    first.retire();
    last.retire();
    session.destroy();
    staging.destroy();
    framebuffer.destroy();
    color.destroy();
    device.destroy();
  }
}, 60000);

it('tracks the replacement on Deck state when both terrain input disposers throw', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Terrain requires WebGPU');
  const session = await createTerrainSession(device, {grid});
  const state = {};
  const context = {device};
  function makeLayer(result: TerrainResult) {
    const props = getRasterLayerProps({
      id: 'terrain-replacement',
      bounds: [-2, -2, 2, 2],
      width: grid.width,
      height: grid.height,
      values: result.slope,
      domain: [0, 90],
      retain: result.retain
    });
    return {props, state, context} as unknown as Layer;
  }
  const firstDispose = vi.fn(() => {
    throw new Error('first elevation cleanup failed');
  });
  const secondDispose = vi.fn(() => {
    throw new Error('second elevation cleanup failed');
  });
  const parameters = {} as UpdateParameters<Layer>;
  try {
    const first = session.run({
      elevation: new Float32Array(25),
      retainElevation: () => firstDispose
    });
    const oldLayer = makeLayer(first);
    const extension = oldLayer.props.extensions[0];
    extension.updateState.call(oldLayer, parameters, extension);
    const second = session.run({
      elevation: new Float32Array(25),
      retainElevation: () => secondDispose
    });
    const replacement = makeLayer(second);
    expect(() => extension.updateState.call(replacement, parameters, extension)).toThrow(
      'cleanup failed'
    );
    expect(firstDispose).toHaveBeenCalledOnce();
    expect(first.elevation.destroyed).toBe(true);
    session.destroy();
    expect(second.elevation.destroyed).toBe(false);
    expect(second.slope.destroyed).toBe(false);
    const finalize = () =>
      extension.finalizeState.call(replacement, replacement.context, extension);
    expect(finalize).toThrow('cleanup failed');
    expect(finalize).not.toThrow();
    expect(secondDispose).toHaveBeenCalledOnce();
    expect(second.elevation.destroyed).toBe(true);
    expect(second.slope.destroyed).toBe(true);
    expect(second.aspect.destroyed).toBe(true);
    expect(second.hillshade.destroyed).toBe(true);
  } finally {
    session.destroy();
  }
}, 30000);

it('retains a replacement even when the previous terrain input disposer throws', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Terrain requires WebGPU');
  const session = await createTerrainSession(device, {grid});
  const releasePrevious = vi.fn(() => {
    throw new Error('previous elevation disposal failed');
  });
  const releaseNext = vi.fn();
  const retainNext = vi.fn(() => releaseNext);
  const replacement = {elevation: new Float32Array(25), retainElevation: retainNext};
  try {
    const first = session.run({
      elevation: new Float32Array(25),
      retainElevation: () => releasePrevious
    });
    expect(() => session.run(replacement)).toThrow('cleanup failed');
    expect(first.isCurrent()).toBe(false);
    expect(first.elevation.destroyed).toBe(true);
    const next = session.run(replacement);
    expect(next.isCurrent()).toBe(true);
    expect(retainNext).toHaveBeenCalledOnce();
    session.destroy();
    expect(next.elevation.destroyed).toBe(true);
    expect(next.slope.destroyed).toBe(true);
    expect(releasePrevious).toHaveBeenCalledOnce();
    expect(releaseNext).toHaveBeenCalledOnce();
  } finally {
    session.destroy();
  }
}, 30000);

it.each([
  false,
  true
])('releases terrain outputs when a throwing input disposer runs with a retained result %s', async retainResult => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Terrain requires WebGPU');
  const session = await createTerrainSession(device, {grid});
  const releaseElevation = vi.fn(() => {
    throw new Error('elevation disposal failed');
  });
  const result = session.run({
    elevation: new Float32Array(25),
    retainElevation: () => releaseElevation
  });
  if (retainResult) {
    const release = result.retain();
    session.destroy();
    expect(result.slope.destroyed).toBe(false);
    expect(release).toThrow('cleanup failed');
    expect(release).not.toThrow();
  } else {
    expect(session.destroy).toThrow('cleanup failed');
    expect(session.destroy).not.toThrow();
  }
  expect(releaseElevation).toHaveBeenCalledOnce();
  expect(result.elevation.destroyed).toBe(true);
  expect(result.slope.destroyed).toBe(true);
  expect(result.aspect.destroyed).toBe(true);
  expect(result.hillshade.destroyed).toBe(true);
}, 30000);

it('borrows storage, honors missing samples and refreshes after an in-place GPU write', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Terrain requires WebGPU');
  const samples = new Float32Array(25);
  samples[12] = -9999;
  const elevation = device.createBuffer({data: samples, usage: Buffer.STORAGE | Buffer.COPY_DST});
  const release = vi.fn();
  try {
    const session = await createTerrainSession(device, {grid, noDataValue: -9999});
    const input = {elevation, retainElevation: () => release};
    try {
      expect(() => session.run({elevation: new Float32Array(24)})).toThrow('25 packed');
      const result = session.run(input);
      expect(() => session.run({elevation: result.slope})).toThrow('alias');
      expect(result.elevation).toBe(elevation);
      expect(await readCenter(result.slope)).toBeNaN();
      elevation.write(Float32Array.of(0), 12 * 4);
      const updated = session.run(input);
      expect(await readCenter(updated.aspect)).toBe(-1);
      expect(await readCenter(updated.slope)).toBe(0);
      const unpin = updated.retain();
      const replacement = session.run({elevation: samples});
      expect(replacement.slope).toBe(result.slope);
      expect(await readCenter(replacement.slope)).toBeNaN();
      expect(release).not.toHaveBeenCalled();
      session.destroy();
      expect(release).not.toHaveBeenCalled();
      unpin();
      unpin();
      expect(release).toHaveBeenCalledOnce();
      expect(updated.slope.destroyed).toBe(true);
      expect(elevation.destroyed).toBe(false);
    } finally {
      session.destroy();
    }
  } finally {
    elevation.destroy();
  }
}, 30000);

it('chains IDW predictions into terrain on a single encoder with no intermediate readback', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Terrain requires WebGPU');
  const interpolation = await createIDWSession(device, {
    sampleCount: 25,
    width: grid.width,
    height: grid.height,
    bounds: [0, 0, 10, 10]
  });
  const positions = device.createBuffer({
    usage: Buffer.STORAGE,
    data: Float32Array.from({length: 50}, (_, index) =>
      index % 2 ? 9 - 2 * Math.floor(index / 10) : 1 + 2 * (Math.floor(index / 2) % 5)
    )
  });
  const values = device.createBuffer({
    usage: Buffer.STORAGE,
    data: Float32Array.from({length: 25}, (_, index) => 2 * (index % 5))
  });
  try {
    const terrain = await createTerrainSession(device, {grid});
    try {
      const encoder = device.createCommandEncoder();
      const prediction = interpolation.encode(encoder, {
        positions,
        values,
        settings: {searchRadius: 20}
      });
      const reads = vi.spyOn(prediction.values, 'readAsync');
      const result = terrain.encode(encoder, {
        elevation: prediction.values,
        retainElevation: prediction.retain
      });
      device.submit(encoder.finish());
      interpolation.destroy();
      expect(result.elevation).toBe(prediction.values);
      expect(result.elevation.destroyed).toBe(false);
      expect(await readCenter(result.slope)).toBeCloseTo(45, 2);
      expect(reads).not.toHaveBeenCalled();
      terrain.destroy();
      expect(prediction.values.destroyed).toBe(true);
    } finally {
      terrain.destroy();
    }
  } finally {
    vi.restoreAllMocks();
    interpolation.destroy();
    positions.destroy();
    values.destroy();
  }
}, 60000);
