// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, Texture, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import type {DeckHost} from '../../../../examples/deck/spatial-analysis-showcase/src/engine/deck-host';
import {sampleRamp} from '../../../../examples/deck/spatial-analysis-showcase/src/engine/ramps';
import {
  DeckRenderer,
  Layer,
  LayerManager,
  WebMercatorViewport
} from '../../../../examples/deck/spatial-analysis-showcase/src/engine/showcase-deck-test-adapter';
import scene from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/raster/neural-globe.scene';
import type {NeuralGlobeOptions} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/raster/neural-globe/neural-globe-field';
import {
  createNeuralGlobeFrames,
  type NeuralGlobeFrame
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/raster/neural-globe/neural-globe-stream';
import type {SceneContext, SceneInstance} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/scene';
import {
  createUnderTheHood,
  measureActiveScene
} from '../../../../examples/deck/spatial-analysis-showcase/src/shell/story-engine';
import {requireTestDevice} from '../../../analysis/src/testing/require-test-device';
import {decodeNeuralGlobeReference} from './neural-globe-reference';

const SIZE = 512;
const VIEWPORT = new WebMercatorViewport({width: SIZE, height: SIZE, longitude: 0, latitude: 0, zoom: 0});
const PROBES = [-3.5, 3.5].flatMap(longitude =>
  [57, 3, -45].map(latitude => [longitude, latitude] as const)
);
const COLOR_TOLERANCE = 2;

function createSceneContext(device: Device, signal: AbortSignal, requestLayers: () => void) {
  // The option store can restore a finite fractional frame from the URL.
  const options: NeuralGlobeOptions = {frameIndex: 1.5, display: 'source', play: false};
  const readouts = new Map<string, number | string | null>();
  let status = '';
  const ignore = () => {};
  const context: SceneContext<NeuralGlobeOptions> = {
    device,
    options,
    signal,
    datasets: {get: id => { throw new Error(`Unexpected dataset ${id}`); }},
    forceSynthetic: true,
    theme: () => 'dark',
    ground: () => 'dark',
    getViewport: () => VIEWPORT,
    requestLayers,
    setReadout: (id, value) => { readouts.set(id, value); },
    setLegendExtent: ignore,
    refreshLegends: ignore,
    setLegendData: ignore,
    setOptions: changes => { Object.assign(options, changes); },
    flyTo: ignore,
    getViewState: () => scene.initialView,
    setChart: ignore,
    refreshTooltip: ignore,
    limits: device.limits,
    setStatus: message => { status = message; },
    setAnnotations: ignore,
    setMapDragEnabled: ignore,
    setHighlight: ignore,
    setAnnotationTime: ignore,
    fitBounds: ignore,
    setCost: ignore,
    setTimelineData: ignore,
    reducedMotion: () => true,
    getMetersPerPixel: () => 1,
    setFurniture: ignore,
    setAnnotationHalo: ignore,
    getCompare: () => null
  };
  return {context, options, readouts, getStatus: () => status};
}

function fixtureColor(frame: NeuralGlobeFrame, display: NeuralGlobeOptions['display'], longitude: number, latitude: number) {
  const row = Math.floor((72 - latitude) / 6);
  const column = Math.floor((longitude + 168) / 7);
  const source = frame.source[row * 48 + column];
  const decoded = decodeNeuralGlobeReference(frame.encoded, longitude, latitude);
  expect(Number.isFinite(decoded)).toBe(true);
  if (display === 'absoluteError') return sampleRamp('inferno', Math.abs(decoded - source) / 0.25);
  return sampleRamp('diverging', ((display === 'source' ? source : decoded) + 1) / 2);
}

function differs(left: readonly number[], right: readonly number[]): boolean {
  return left.some((channel, index) => Math.abs(channel - right[index]) > 2 * COLOR_TOLERANCE);
}

it('draws source, decoded and error pixels for the selected neural globe frame', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const referenceFrames: NeuralGlobeFrame[] = [];
  for await (const frame of createNeuralGlobeFrames(device, {frameCount: 3})) referenceFrames.push(frame);
  expect(referenceFrames.map(frame => frame.frameIndex)).toEqual([0, 1, 2]);

  const controller = new AbortController();
  let instance: SceneInstance<NeuralGlobeOptions> | undefined;
  const publishedInventories: string[][] = [];
  const {context, options, readouts, getStatus} = createSceneContext(device, controller.signal, () => {
    if (instance) publishedInventories.push(instance.getCompiledGraphs().map(graph => graph.id));
  });
  const canvasContext = device.createCanvasContext({
    canvas: new OffscreenCanvas(SIZE, SIZE), width: SIZE, height: SIZE, useDevicePixels: false
  });
  const texture = device.createTexture({
    width: SIZE, height: SIZE, format: 'rgba8unorm', usage: Texture.RENDER_ATTACHMENT | Texture.COPY_SRC
  });
  const framebuffer = device.createFramebuffer({
    width: SIZE, height: SIZE, colorAttachments: [texture], depthStencilAttachment: 'depth24plus'
  });
  const size = {width: SIZE, height: SIZE};
  const layout = texture.computeMemoryLayout(size);
  const readback = device.createBuffer({byteLength: layout.byteLength, usage: Buffer.COPY_DST | Buffer.MAP_READ});
  const layers = new LayerManager(device, {viewport: VIEWPORT});
  const renderer = new DeckRenderer(device);
  try {
    const active = await scene.create(context);
    instance = active;
    expect(options.frameIndex).toBe(2);
    const initialGraphs = active.getCompiledGraphs();
    expect(initialGraphs.map(graph => graph.id)).toEqual(['neural-globe-decode', 'neural-globe-cold']);
    for (const graph of initialGraphs) expect(graph.stats.nodeOrder.length).toBeGreaterThan(0);
    expect(active.getTimingGraphs?.()).toEqual([]);
    const initialLayers = active.getLayers();
    expect(initialLayers).toHaveLength(1);
    expect(initialLayers[0]).toBeInstanceOf(Layer);
    const decodeTime = readouts.get('decodeTime');
    expect(decodeTime).toMatch(/^\d+\.\d ms$/);
    expect(scene.story.find(step => step.id === 'measured-error')?.body).toContain(
      'including preceding GPU queue delay'
    );

    const timingHost = {gpuDevice: device, activeInstance: active};
    const hood = createUnderTheHood({
      getHost: () => timingHost as DeckHost,
      onMeasure: () => {},
      hoodReadouts: null,
      wrap: content => content
    });
    const timing = await measureActiveScene(timingHost);
    expect(timing).toBeNull();
    hood.showMeasurement(timing);
    expect(hood.element.textContent).toContain('GPU timing unavailable');
    expect(hood.element.textContent).not.toContain('0.00 ms');
    expect(readouts.get('decodeTime')).toBe(decodeTime);

    await expect.poll(getStatus, {timeout: 60_000}).toBe('5 of 5 frames ready');
    expect(readouts.get('frame')).toBe('3 / 5');
    expect(publishedInventories).toContainEqual(['neural-globe-decode', 'neural-globe-warm']);
    await expect.poll(() => active.getCompiledGraphs().length).toBe(0);

    const expectPixels = async (display: NeuralGlobeOptions['display'], frameIndex: number) => {
      options.display = display;
      options.frameIndex = frameIndex;
      active.setOption?.('display', display, options);
      active.setOption?.('frameIndex', frameIndex, options);
      await Promise.resolve();
      expect(readouts.get('frame')).toBe(`${frameIndex + 1} / 5`);

      layers.setLayers(active.getLayers());
      renderer.renderLayers({
        pass: 'screen',
        layers: layers.getLayers(),
        viewports: [VIEWPORT],
        views: {},
        effects: [],
        onViewportActive: layers.activateViewport,
        canvasContext,
        target: framebuffer
      });
      texture.readBuffer(size, readback);
      const pixels = await readback.readAsync();
      for (const [longitude, latitude] of PROBES) {
        const [pixelX, pixelY] = VIEWPORT.project([longitude, latitude]);
        const offset = Math.floor(pixelY) * layout.bytesPerRow + Math.floor(pixelX) * 4;
        const expected = fixtureColor(referenceFrames[frameIndex], display, longitude, latitude);
        expected.forEach((channel, component) => {
          expect(Math.abs(pixels[offset + component] - channel),
            `${display}, frame ${frameIndex}, ${longitude}° / ${latitude}° channel ${component}`
          ).toBeLessThanOrEqual(COLOR_TOLERANCE);
        });
        expect(pixels[offset + 3]).toBe(255);
      }
    };

    // Make sure these probes distinguish the actual mutations the check is meant to catch.
    expect(PROBES.some(([longitude, latitude]) => {
      const frame = referenceFrames[2];
      return differs(fixtureColor(frame, 'decoded', longitude, latitude), fixtureColor(frame, 'source', longitude, latitude));
    })).toBe(true);
    expect(PROBES.some(([longitude, latitude]) => {
      const frame = referenceFrames[2];
      return differs(fixtureColor(frame, 'decoded', longitude, latitude), fixtureColor(frame, 'decoded', longitude, -latitude));
    })).toBe(true);
    expect(PROBES.some(([longitude, latitude]) => differs(
      fixtureColor(referenceFrames[0], 'decoded', longitude, latitude),
      fixtureColor(referenceFrames[2], 'decoded', longitude, latitude)
    ))).toBe(true);

    await expectPixels('source', 0);
    await expectPixels('decoded', 0);
    await expectPixels('decoded', 2);
    await expectPixels('absoluteError', 2);
  } finally {
    controller.abort();
    renderer.finalize();
    layers.finalize();
    instance?.destroy();
    readback.destroy();
    framebuffer.destroy();
    texture.destroy();
    canvasContext.destroy();
  }
}, 150_000);
