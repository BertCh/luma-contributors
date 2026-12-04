// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, Texture, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it, vi} from 'vitest';
import type {SpatialAnalysisRasterLayer} from '../../../../examples/deck/spatial-analysis-showcase/src/engine/layers';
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
import type {
  SceneContext,
  SceneInstance
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/scene';
import {
  createUnderTheHood,
  measureActiveScene
} from '../../../../examples/deck/spatial-analysis-showcase/src/shell/story-engine';
import {requireTestDevice} from '../../../analysis/src/testing/require-test-device';
import {
  decodeNeuralGlobePlaybackReference,
  getNeuralGlobePlaybackSourceReference,
  makeNeuralGlobeBiasSlice
} from './neural-globe-playback-reference';

vi.mock(
  import(
    '../../../../examples/deck/spatial-analysis-showcase/src/scenes/raster/neural-globe/neural-globe-stream'
  ),
  async importOriginal => {
    const actual = await importOriginal();
    return {...actual, createNeuralGlobeFrames: vi.fn(actual.createNeuralGlobeFrames)};
  }
);

const SIZE = 512;
const VIEWPORT = new WebMercatorViewport({
  width: SIZE,
  height: SIZE,
  longitude: 0,
  latitude: 0,
  zoom: 0
});
const PROBES = [-3.5, 3.5].flatMap(longitude =>
  [57, 3, -45].map(latitude => [longitude, latitude] as const)
);
const COLOR_TOLERANCE = 2;

function createSceneContext(device: Device, signal: AbortSignal, requestLayers: () => void) {
  // The option store can restore a finite fractional frame from the URL.
  const options: NeuralGlobeOptions = {frameIndex: 1.23, display: 'source', play: false};
  const readouts = new Map<string, number | string | null>();
  const publishedPositions: unknown[] = [];
  let status = '';
  const ignore = () => {};
  const context: SceneContext<NeuralGlobeOptions> = {
    device,
    options,
    signal,
    datasets: {
      get: id => {
        throw new Error(`Unexpected dataset ${id}`);
      }
    },
    forceSynthetic: true,
    theme: () => 'dark',
    ground: () => 'dark',
    getViewport: () => VIEWPORT,
    requestLayers,
    setReadout: (id, value) => {
      readouts.set(id, value);
      if (id === 'frame') publishedPositions.push(value);
    },
    setLegendExtent: ignore,
    refreshLegends: ignore,
    setLegendData: ignore,
    setOptions: changes => {
      Object.assign(options, changes);
    },
    flyTo: ignore,
    getViewState: () => scene.initialView,
    setChart: ignore,
    refreshTooltip: ignore,
    limits: device.limits,
    setStatus: message => {
      status = message;
    },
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
  return {context, options, readouts, publishedPositions, getStatus: () => status};
}

function fixtureColor(
  frames: NeuralGlobeFrame[],
  position: number,
  display: NeuralGlobeOptions['display'],
  longitude: number,
  latitude: number
) {
  const row = Math.floor((72 - latitude) / 6);
  const column = Math.floor((longitude + 168) / 7);
  const lower = Math.floor(position);
  const upper = Math.ceil(position);
  const source =
    lower === upper
      ? frames[lower].source[row * 48 + column]
      : getNeuralGlobePlaybackSourceReference(column, row, Math.fround(position));
  const decoded = decodeNeuralGlobePlaybackReference(
    frames[lower].encoded,
    frames[upper].encoded,
    Math.fround(position) - lower,
    longitude,
    latitude
  );
  expect(Number.isFinite(decoded)).toBe(true);
  if (display === 'absoluteError') return sampleRamp('inferno', Math.abs(decoded - source) / 0.25);
  return sampleRamp('diverging', ((display === 'source' ? source : decoded) + 1) / 2);
}

function holdNextReadback(buffer: Buffer) {
  const read = buffer.readAsync.bind(buffer);
  let started = false;
  let release = () => {};
  const held = new Promise<void>(resolve => {
    release = resolve;
  });
  vi.spyOn(buffer, 'readAsync').mockImplementationOnce(async (...args) => {
    const bytes = await read(...args);
    started = true;
    await held;
    return bytes;
  });
  return {started: () => started, release};
}

function differs(left: readonly number[], right: readonly number[]): boolean {
  return left.some((channel, index) => Math.abs(channel - right[index]) > 2 * COLOR_TOLERANCE);
}

function createMaskedFrame(
  frameIndex: number,
  encoded: NeuralGlobeFrame['encoded']
): NeuralGlobeFrame {
  const source = Float32Array.from({length: 1152}, (_, cell) =>
    getNeuralGlobePlaybackSourceReference(cell % 48, Math.floor(cell / 48), frameIndex)
  );
  const decoded = source.map((_, cell) =>
    decodeNeuralGlobePlaybackReference(
      encoded,
      encoded,
      0,
      -164.5 + 7 * (cell % 48),
      69 - 6 * Math.floor(cell / 48)
    )
  );
  const validity = Uint32Array.from(decoded, value => Number(Number.isFinite(value)));
  return {
    frameIndex,
    source,
    decoded,
    validity,
    absoluteError: decoded.map((value, cell) => Math.abs(value - source[cell])),
    encoded,
    encodedByteLength: 204,
    sourceByteLength: source.byteLength,
    decodeMilliseconds: 0,
    rootMeanSquareError: 0,
    maximumAbsoluteError: 0,
    iterationCount: 2,
    iterationLimitReached: false
  };
}

it('uses the selected integer snapshot and its own validity when a seek reaches an endpoint', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const controller = new AbortController();
  async function* completedFrames(): AsyncGenerator<NeuralGlobeFrame, void, void> {
    yield createMaskedFrame(0, makeNeuralGlobeBiasSlice(1, 1));
    yield createMaskedFrame(1, makeNeuralGlobeBiasSlice(-1, 2, 552));
    yield createMaskedFrame(2, makeNeuralGlobeBiasSlice(4, -2, 551));
  }
  const {context, options, readouts} = createSceneContext(device, controller.signal, () => {});
  options.frameIndex = 1.5;
  let active: SceneInstance<NeuralGlobeOptions> | undefined;
  try {
    vi.mocked(createNeuralGlobeFrames).mockReturnValueOnce(
      Object.assign(completedFrames(), {getCompiledGraphs: () => []})
    );
    const instance = await scene.create(context);
    active = instance;
    const seek = async (position: number, label: string) => {
      options.frameIndex = position;
      instance.setOption?.('frameIndex', position, options);
      await expect.poll(() => readouts.get('frame'), {timeout: 10_000}).toBe(`${label} / 5`);
    };
    const decodedAt = (longitude: number) => {
      const tooltip = instance.getTooltip?.({
        info: {color: null, layer: null, index: -1, picked: false, x: 0, y: 0, pixelRatio: 1},
        coordinate: [longitude, 3],
        pixel: [0, 0],
        shiftKey: false,
        altKey: false,
        ctrlKey: false,
        metaKey: false
      });
      if (!tooltip || typeof tooltip === 'string') throw new Error('Expected a cell tooltip');
      return tooltip.rows?.find(row => row.label === 'Decoded')?.value;
    };

    await expect.poll(() => readouts.get('frame'), {timeout: 10_000}).toBe('2.50 / 5');
    const seamValues = () => [-3.5, 3.5].map(decodedAt);
    expect(seamValues()).toEqual(['No data', 'No data']);

    // A seek that rounds to 1 selects the untouched slice, including its mask and fit readout.
    await seek(1.00000001, '2');
    expect(options.frameIndex).toBe(1);
    expect(readouts.get('fit')).toBe('Previous frame · 2 updates');
    expect(seamValues()).toEqual(['0.2500', 'No data']);

    // The next float32 value after 1 is a genuine interior position, even though the label rounds.
    await seek(1 + 2 ** -23, '2.00');
    expect(seamValues()).toEqual(['No data', 'No data']);

    await seek(2, '3');
    expect(seamValues()).toEqual(['No data', '0.5000']);
    await seek(1.5, '2.50');
    expect(seamValues()).toEqual(['No data', 'No data']);
    await seek(1, '2');
    expect(seamValues()).toEqual(['0.2500', 'No data']);
  } finally {
    controller.abort();
    vi.mocked(createNeuralGlobeFrames).mockReset();
    active?.destroy();
  }
}, 60_000);

it('renders integer and fractional positions and discards superseded playback results', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const referenceFrames: NeuralGlobeFrame[] = [];
  for await (const frame of createNeuralGlobeFrames(device)) referenceFrames.push(frame);
  expect(referenceFrames.map(frame => frame.frameIndex)).toEqual([0, 1, 2, 3, 4]);

  const controller = new AbortController();
  const replacementController = new AbortController();
  let instance: SceneInstance<NeuralGlobeOptions> | undefined;
  let replacementInstance: SceneInstance<NeuralGlobeOptions> | undefined;
  const releases: (() => void)[] = [];
  const requestLayers = vi.fn();
  const {context, options, readouts, publishedPositions, getStatus} = createSceneContext(
    device,
    controller.signal,
    requestLayers
  );
  const setOptions = context.setOptions;
  context.setOptions = (values, config) => {
    setOptions(values, config);
    if (config?.notify && values.frameIndex !== undefined) {
      instance?.setOption?.('frameIndex', values.frameIndex, options);
    }
  };
  const canvasContext = device.createCanvasContext({
    canvas: new OffscreenCanvas(SIZE, SIZE),
    width: SIZE,
    height: SIZE,
    useDevicePixels: false
  });
  const texture = device.createTexture({
    width: SIZE,
    height: SIZE,
    format: 'rgba8unorm',
    usage: Texture.RENDER_ATTACHMENT | Texture.COPY_SRC
  });
  const framebuffer = device.createFramebuffer({
    width: SIZE,
    height: SIZE,
    colorAttachments: [texture],
    depthStencilAttachment: 'depth24plus'
  });
  const size = {width: SIZE, height: SIZE};
  const layout = texture.computeMemoryLayout(size);
  const readback = device.createBuffer({
    byteLength: layout.byteLength,
    usage: Buffer.COPY_DST | Buffer.MAP_READ
  });
  const layers = new LayerManager(device, {viewport: VIEWPORT});
  const renderer = new DeckRenderer(device);
  const allocations = vi.spyOn(device, 'createBuffer');
  try {
    const active = await scene.create(context);
    instance = active;
    expect(options.frameIndex).toBe(1.23);
    expect(readouts.get('frame')).toBe('1 / 5');
    const initialGraphs = active.getCompiledGraphs();
    expect(initialGraphs.map(graph => graph.id)).toEqual([
      'neural-globe-decode',
      'neural-globe-cold'
    ]);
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

    const timingHost = {
      gpuDevice: device,
      activeInstance: active,
      pollRebuilds: () => ({graphCount: 0, nodeCount: 0, rebuildCount: 0}),
      stats: {frameCount: 0, framesPerSecond: 0, encodeMilliseconds: 0}
    };
    const hood = createUnderTheHood({
      getHost: () => timingHost,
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

    await expect.poll(() => readouts.get('frame'), {timeout: 60_000}).toBe('2.23 / 5');
    await expect.poll(getStatus, {timeout: 60_000}).toBe('5 of 5 frames ready');
    await expect
      .poll(() => active.getCompiledGraphs().map(graph => graph.id))
      .toEqual(['neural-globe-playback-decode']);

    const seek = (position: number) => {
      options.frameIndex = position;
      active.setOption?.('frameIndex', position, options);
    };

    const expectPixels = async (display: NeuralGlobeOptions['display'], frameIndex: number) => {
      options.display = display;
      active.setOption?.('display', display, options);
      seek(frameIndex);
      const positionLabel = Number.isInteger(frameIndex)
        ? frameIndex + 1
        : (frameIndex + 1).toFixed(2);
      await expect
        .poll(() => readouts.get('frame'), {timeout: 10_000})
        .toBe(`${positionLabel} / 5`);

      const sceneLayers = active.getLayers();
      if (Number.isInteger(frameIndex)) {
        const values = (sceneLayers[0] as SpatialAnalysisRasterLayer).props.values;
        if (!values) throw new Error('Expected the displayed raster buffer');
        const expected = referenceFrames[frameIndex][display];
        expect(await values.readAsync()).toEqual(
          new Uint8Array(expected.buffer, expected.byteOffset, expected.byteLength)
        );
      }
      layers.setLayers(sceneLayers);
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
        const expected = fixtureColor(referenceFrames, frameIndex, display, longitude, latitude);
        expected.forEach((channel, component) => {
          expect(
            Math.abs(pixels[offset + component] - channel),
            `${display}, frame ${frameIndex}, ${longitude}° / ${latitude}° channel ${component}`
          ).toBeLessThanOrEqual(COLOR_TOLERANCE);
        });
        expect(pixels[offset + 3]).toBe(255);
      }
    };

    // Make sure these probes distinguish the actual mutations the check is meant to catch.
    expect(
      PROBES.some(([longitude, latitude]) => {
        return differs(
          fixtureColor(referenceFrames, 2, 'decoded', longitude, latitude),
          fixtureColor(referenceFrames, 2, 'source', longitude, latitude)
        );
      })
    ).toBe(true);
    expect(
      PROBES.some(([longitude, latitude]) => {
        return differs(
          fixtureColor(referenceFrames, 2, 'decoded', longitude, latitude),
          fixtureColor(referenceFrames, 2, 'decoded', longitude, -latitude)
        );
      })
    ).toBe(true);
    expect(
      PROBES.some(([longitude, latitude]) =>
        differs(
          fixtureColor(referenceFrames, 0, 'decoded', longitude, latitude),
          fixtureColor(referenceFrames, 2, 'decoded', longitude, latitude)
        )
      )
    ).toBe(true);

    await expectPixels('source', 0);
    await expectPixels('decoded', 0);
    await expectPixels('absoluteError', 0);
    await expectPixels('decoded', 2);
    await expectPixels('absoluteError', 2);
    for (const display of ['source', 'decoded', 'absoluteError'] as const) {
      await expectPixels(display, 1.25);
      await expectPixels(display, 4);
    }

    // Exercise the Play toggle's clock write through the same notification path as Deck.
    const encodeTick = (timeSeconds: number) => {
      const renderEncoder = device.createCommandEncoder();
      try {
        active.encode(renderEncoder, {
          viewport: VIEWPORT,
          timeSeconds,
          deltaSeconds: 0.25,
          frameIndex: 1
        });
      } finally {
        renderEncoder.destroy();
      }
    };
    seek(0);
    await expect.poll(() => readouts.get('frame')).toBe('1 / 5');
    options.play = true;
    encodeTick(1);
    await expect.poll(() => readouts.get('frame'), {timeout: 10_000}).toBe('1.20 / 5');
    expect(options.frameIndex).toBeCloseTo(0.2, 12);
    options.play = false;
    await expectPixels('source', 1.23);
    encodeTick(2);
    expect(options.frameIndex).toBe(1.23);
    expect(readouts.get('frame')).toBe('2.23 / 5');

    const playbackBuffer = allocations.mock.results.find(
      result => result.type === 'return' && result.value.id === 'neural-globe-playback-values'
    )?.value;
    if (!playbackBuffer) throw new Error('Expected a playback readback buffer');
    const scrubbed = holdNextReadback(playbackBuffer);
    releases.push(scrubbed.release);
    seek(0.25);
    await expect.poll(scrubbed.started, {timeout: 10_000}).toBe(true);
    seek(0);
    await expect.poll(() => readouts.get('frame')).toBe('1 / 5');
    seek(3.75);
    scrubbed.release();
    await expect.poll(() => readouts.get('frame'), {timeout: 10_000}).toBe('4.75 / 5');
    expect(publishedPositions).not.toContain('1.25 / 5');

    const cancelled = holdNextReadback(playbackBuffer);
    releases.push(cancelled.release);
    const destruction = vi.spyOn(playbackBuffer, 'destroy');
    seek(2.5);
    await expect.poll(cancelled.started, {timeout: 10_000}).toBe(true);
    const beforeAbort = {
      status: getStatus(),
      positions: [...publishedPositions],
      layers: requestLayers.mock.calls.length
    };
    controller.abort();
    expect(active.getCompiledGraphs()).toEqual([]);
    expect(destruction).not.toHaveBeenCalled();

    const replacement = createSceneContext(device, replacementController.signal, () => {});
    replacement.options.frameIndex = 0.75;
    replacementInstance = await scene.create(replacement.context);
    cancelled.release();
    await expect.poll(() => destruction.mock.calls.length).toBe(1);
    await expect.poll(() => replacement.readouts.get('frame'), {timeout: 60_000}).toBe('1.75 / 5');
    expect(publishedPositions).toEqual(beforeAbort.positions);
    expect(getStatus()).toBe(beforeAbort.status);
    expect(requestLayers.mock.calls).toHaveLength(beforeAbort.layers);
    active.destroy();
    expect(destruction).toHaveBeenCalledOnce();
  } finally {
    for (const release of releases) release();
    controller.abort();
    replacementController.abort();
    renderer.finalize();
    layers.finalize();
    instance?.destroy();
    replacementInstance?.destroy();
    allocations.mockRestore();
    readback.destroy();
    framebuffer.destroy();
    texture.destroy();
    canvasContext.destroy();
  }
}, 150_000);
