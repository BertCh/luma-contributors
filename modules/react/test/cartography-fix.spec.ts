// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {type Deck, MapView, OrthographicView} from '@deck.gl/core';
import {SolidPolygonLayer} from '@deck.gl/react/layers';
import {Buffer, type Device, luma, Texture} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {webgpuAdapter} from '@luma.gl/core/webgpu';
import {createElement, type ReactNode, useLayoutEffect} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, test, vi} from 'vitest';
import {ClusterMap, NeighborLinks} from '../src/cartography/maps';
import {MoranScatterplot} from '../src/charts/moran-scatterplot';
import {createScatterRenderer} from '../src/charts/scatter-renderer';
import {Analysis} from '../src/core/analysis';
import {AnalysisDeckGL} from '../src/core/deck';
import {createLeases} from '../src/core/resources';
import {createMoranSession} from '../src/statistics/gpu';
import type {MoranResult, PolygonDataset} from '../src/statistics/types';

const WAIT = {timeout: 10000};
const CENTERS = [-16, -6, 6, 16];
const POLYGONS = CENTERS.map(center => [
  center - 4,
  -4,
  center + 4,
  -4,
  center + 4,
  4,
  center - 4,
  4
]);
const DATA: PolygonDataset = {
  count: 4,
  vertices: Float32Array.from(POLYGONS.flat()),
  ringOffsets: Uint32Array.of(0, 4, 8, 12, 16),
  polygonOffsets: Uint32Array.of(0, 1, 2, 3, 4),
  featureOffsets: Uint32Array.of(0, 1, 2, 3, 4),
  columns: {}
};

function createHost() {
  const container = document.createElement('div');
  container.style.cssText = 'position: relative; width: 220px; height: 220px';
  document.body.append(container);
  const root = createRoot(container);
  return {
    container,
    render(content: ReactNode) {
      flushSync(() => root.render(content));
    },
    destroy() {
      root.unmount();
      container.remove();
    }
  };
}

function createMoranGrid(): PolygonDataset {
  const vertices = Array.from({length: 16}, (_, row) => {
    const west = -31 + (row % 4) * 10;
    const south = -15 + Math.floor(row / 4) * 10;
    return [west, south, west + 10, south, west + 10, south + 10, west, south + 10];
  });
  const offsets = Uint32Array.from({length: 17}, (_, index) => index);
  return {
    count: 16,
    vertices: Float32Array.from(vertices.flat()),
    ringOffsets: offsets.map(index => index * 4),
    polygonOffsets: offsets,
    featureOffsets: offsets,
    columns: {}
  };
}

function createResult(device: Device, lags = [-1, -1, 1, 1]) {
  const buffers: Buffer[] = [];
  function upload(data: Float32Array | Uint32Array) {
    const buffer = device.createBuffer({data, usage: Buffer.STORAGE | Buffer.COPY_DST});
    buffers.push(buffer);
    return buffer;
  }
  const leases = createLeases('Moran fixture', () => buffers.forEach(buffer => buffer.destroy()));
  const probabilities = upload(Float32Array.of(0.05, 0.05, 0.05, 0.05));
  const result: MoranResult = {
    count: 4,
    testedRowCount: 4,
    values: upload(Float32Array.of(16777216, 16777216, 16777218, 16777218)),
    centeredValues: upload(Float32Array.of(-1, -1, 1, 1)),
    spatialLag: upload(Float32Array.from(lags)),
    quadrants: upload(Uint32Array.of(3, 3, 1, 1)),
    globalStatistics: upload(Float32Array.of(4, 16777216, 1, 1, 0)),
    pValues: probabilities,
    adjustedPValues: probabilities,
    localI: upload(Float32Array.of(1, 1, 1, 1)),
    neighborCounts: upload(Uint32Array.of(1, 1, 1, 1)),
    offsets: upload(Uint32Array.of(0, 1, 2, 3, 4)),
    neighbors: upload(Uint32Array.of(1, 0, 3, 2)),
    retain: leases.retain,
    async readRow() {
      throw new Error('Display should keep columns resident');
    },
    async readNeighbors() {
      throw new Error('Display should keep columns resident');
    }
  };
  let retired = false;
  return {
    result,
    retire() {
      if (retired) return;
      retired = true;
      leases.release();
    }
  };
}

async function createOrthographicMap() {
  const host = createHost();
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width: 64px; height: 64px';
  host.container.append(canvas);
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
  const onError = vi.fn();
  const deckView = new OrthographicView({id: 'cartography'});
  const viewState = {target: [0, 0, 0] as [number, number, number], zoom: 0};
  let currentDeck: Deck | null = null;
  const getDeck = () => {
    if (!currentDeck) throw new Error('Deck is not initialized');
    return currentDeck;
  };
  const onDeckChange = (deck: Deck | null) => {
    currentDeck = deck;
  };
  function render(...layers: ReactNode[]) {
    host.render(
      createElement(
        Analysis,
        {device},
        createElement(
          AnalysisDeckGL<OrthographicView>,
          {
            device,
            onDeckChange,
            onError,
            views: deckView,
            initialViewState: viewState,
            width: 64,
            height: 64,
            useDevicePixels: false,
            _framebuffer: framebuffer
          },
          ...layers
        )
      )
    );
  }
  async function expectPick(id: string) {
    await vi.waitFor(async () => {
      expect(onError).not.toHaveBeenCalled();
      expect((await getDeck().pickObjectAsync({x: 16, y: 32}))?.layer?.id).toBe(id);
    }, WAIT);
  }
  async function readRed() {
    getDeck().redraw('read cartography colors');
    color.readBuffer({width: 64, height: 64}, staging);
    return (await staging.readAsync())[(32 * 64 + 16) * 4];
  }
  function destroy() {
    host.destroy();
    staging.destroy();
    framebuffer.destroy();
    color.destroy();
    device.destroy();
  }
  return {host, device, onError, getDeck, render, expectPick, readRed, destroy};
}

test('hands a lease across the React commit and swaps polygon fills, neighbor links and plain layers with one caller ID', async () => {
  const map = await createOrthographicMap();
  const {device, onError, getDeck, render, expectPick, readRed} = map;
  const first = createResult(device);
  const second = createResult(device);
  const onSelect = vi.fn();
  const liveAfterRetirement = vi.fn();
  function RetireProducer() {
    useLayoutEffect(() => {
      first.retire();
      liveAfterRetirement(!first.result.values.destroyed);
    }, []);
    return null;
  }
  function drawCluster(result: MoranResult, inside: boolean) {
    return createElement(ClusterMap, {
      key: 'map',
      id: 'moran',
      data: DATA,
      result,
      onSelect,
      brush: inside ? [-1.5, -1.5, -0.5, 1.5] : [0.5, -1.5, 1.5, 1.5]
    });
  }
  try {
    render(drawCluster(first.result, true), createElement(RetireProducer, {key: 'retire'}));
    await expectPick('moran-analysis');
    expect(liveAfterRetirement).toHaveBeenCalledWith(true);
    expect(await readRed()).toBeLessThan(75);
    render(drawCluster(first.result, false));
    await vi.waitFor(async () => expect(await readRed()).toBeGreaterThan(175), WAIT);

    render(
      createElement(NeighborLinks, {
        id: 'moran',
        data: DATA,
        result: second.result,
        selected: 0,
        coordinateSystem: 'cartesian'
      })
    );
    await vi.waitFor(() => {
      expect(onError).not.toHaveBeenCalled();
      expect(getDeck().props.layers).toEqual(
        expect.arrayContaining([
          expect.objectContaining({id: 'moran-analysis-links', state: expect.any(Object)})
        ])
      );
      expect(first.result.values.destroyed).toBe(true);
    }, WAIT);

    render(
      createElement(SolidPolygonLayer<number[]>, {
        id: 'moran',
        data: POLYGONS,
        getPolygon: polygon => polygon,
        positionFormat: 'XY',
        pickable: true
      })
    );
    await expectPick('moran');
    render(drawCluster(second.result, true));
    await expectPick('moran-analysis');
    expect(await readRed()).toBeLessThan(75);
  } finally {
    first.retire();
    second.retire();
    map.destroy();
  }
}, 60000);

async function checkProducerDisplay(
  expectedValue: -1 | 0,
  skipMissingCenteredColumn?: (message: string) => void
) {
  const map = await createOrthographicMap();
  const {host, device, render, expectPick, readRed} = map;
  try {
    const grid = createMoranGrid();
    const session = await createMoranSession(device, grid, 'queen');
    let releaseResult: (() => void) | undefined;
    let scatterCanvas: HTMLCanvasElement | undefined;
    let plot: ReturnType<typeof createScatterRenderer> | undefined;
    try {
      const result = await session.run(
        Float32Array.from({length: grid.count}, (_, row) => (row < 8 ? 16777216 : 16777218))
      );
      const centeredValues = expectedValue === -1 ? result.centeredValues : undefined;
      if (expectedValue === -1 && !centeredValues) {
        const message = 'GPULocalMoran does not yet publish its corrected observations';
        skipMissingCenteredColumn?.(message);
        throw new Error(message);
      }
      const {spatialLag} = await result.readRow(5);
      releaseResult = result.retain();
      session.destroy();
      const displayResult = {...result, centeredValues};
      expect(displayResult.values.destroyed).toBe(false);
      expect(displayResult.spatialLag.destroyed).toBe(false);
      if (centeredValues) expect(centeredValues.destroyed).toBe(false);

      scatterCanvas = document.createElement('canvas');
      scatterCanvas.style.cssText = 'width: 200px; height: 200px';
      host.container.append(scatterCanvas);
      const renderer = createScatterRenderer(device, scatterCanvas);
      plot = renderer;
      const view = {result: displayResult, selected: 5};
      await vi.waitFor(() => expect(renderer.draw(view)).toBe(true), WAIT);
      const pixelsPerDeviation = 94 / 200 / 3;
      const pickHeight = 0.5 - spatialLag * pixelsPerDeviation;
      expect(await renderer.pick(view, 0.5 + expectedValue * pixelsPerDeviation, pickHeight)).toBe(
        5
      );
      const alternateValue = expectedValue === -1 ? 0 : -1;
      expect(
        await renderer.pick(view, 0.5 + alternateValue * pixelsPerDeviation, pickHeight)
      ).toBeNull();

      function renderProducerBrush(center: number) {
        render(
          createElement(ClusterMap, {
            id: 'producer',
            data: grid,
            result: displayResult,
            onSelect: vi.fn(),
            valueDomain: [16777218, 16777216],
            brush: [center - 0.25, -3, center + 0.25, 3]
          })
        );
      }
      renderProducerBrush(expectedValue);
      await expectPick('producer-analysis');
      expect(await readRed()).toBeLessThan(75);
      renderProducerBrush(alternateValue);
      await vi.waitFor(async () => expect(await readRed()).toBeGreaterThan(175), WAIT);
    } finally {
      plot?.destroy();
      scatterCanvas?.remove();
      releaseResult?.();
      session.destroy();
    }
  } finally {
    map.destroy();
  }
}

test('uses the legacy display fallback on real leased Moran results', async () => {
  await checkProducerDisplay(0);
}, 60000);

test('uses the real producer’s leased corrected coordinates for scatter picks and map brushing', async context => {
  // Remove this explicit skip when the optional analysis port is wired into the session.
  await checkProducerDisplay(-1, message => context.skip(message));
}, 60000);

test('renders an ordinary geographic link and both halves of a date-line link in one draw', async () => {
  const host = createHost();
  const width = 512;
  const height = 128;
  const canvas = document.createElement('canvas');
  canvas.style.cssText = `width: ${width}px; height: ${height}px`;
  host.container.append(canvas);
  const device = await luma.createDevice({
    type: 'webgpu',
    adapters: [webgpuAdapter],
    createCanvasContext: {canvas, useDevicePixels: false}
  });
  const polygons = [170, 150, -170].flatMap(longitude => [
    longitude - 1,
    -1,
    longitude + 1,
    -1,
    longitude + 1,
    1,
    longitude - 1,
    1
  ]);
  const data: PolygonDataset = {
    count: 3,
    vertices: Float32Array.from(polygons),
    ringOffsets: Uint32Array.of(0, 4, 8, 12),
    polygonOffsets: Uint32Array.of(0, 1, 2, 3),
    featureOffsets: Uint32Array.of(0, 1, 2, 3),
    columns: {}
  };
  const values = device.createBuffer({data: Float32Array.of(1, 2, 3), usage: Buffer.STORAGE});
  const offsets = device.createBuffer({data: Uint32Array.of(0, 2, 2, 2), usage: Buffer.STORAGE});
  const neighbors = device.createBuffer({data: Uint32Array.of(1, 2), usage: Buffer.STORAGE});
  const storage = createLeases('geographic links', () => {
    for (const buffer of [values, offsets, neighbors]) buffer.destroy();
  });
  const color = device.createTexture({
    width,
    height,
    format: 'rgba8unorm',
    usage: Texture.RENDER | Texture.COPY_SRC
  });
  const framebuffer = device.createFramebuffer({
    width,
    height,
    colorAttachments: [color],
    depthStencilAttachment: 'depth24plus'
  });
  const staging = device.createBuffer({
    byteLength: width * height * 4,
    usage: Buffer.COPY_DST | Buffer.MAP_READ
  });
  let deck: Deck | null = null;
  const onError = vi.fn();
  try {
    host.render(
      createElement(
        Analysis,
        {device},
        createElement(
          AnalysisDeckGL<MapView>,
          {
            device,
            width,
            height,
            useDevicePixels: false,
            views: new MapView(),
            initialViewState: {longitude: 0, latitude: 0, zoom: 0},
            _framebuffer: framebuffer,
            onDeckChange: next => {
              deck = next;
            },
            onError
          },
          createElement(NeighborLinks, {
            id: 'geographic-links',
            data,
            coordinateSystem: 'WGS84',
            selected: 0,
            result: {count: 3, values, offsets, neighbors, retain: storage.retain}
          })
        )
      )
    );
    await vi.waitFor(async () => {
      expect(onError).not.toHaveBeenCalled();
      if (!deck) throw new Error('Deck is not initialized');
      deck.redraw('read geographic links');
      color.readBuffer({width, height}, staging);
      const pixels = await staging.readAsync();
      const alpha = (column: number) =>
        Math.max(
          pixels[((height / 2 - 1) * width + column) * 4 + 3],
          pixels[((height / 2) * width + column) * 4 + 3]
        );
      expect(alpha(482)).toBeGreaterThan(50);
      expect(alpha(504)).toBeGreaterThan(50);
      expect(alpha(8)).toBeGreaterThan(50);
      expect(alpha(256)).toBe(0);
    }, WAIT);
  } finally {
    host.destroy();
    storage.release();
    staging.destroy();
    framebuffer.destroy();
    color.destroy();
    device.destroy();
  }
}, 60000);

test('picks precision-corrected coordinates, rejects invalid storage and distinguishes unavailable rendering', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Moran scatter requires WebGPU');
  const {result, retire} = createResult(device);
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width: 200px; height: 200px';
  document.body.append(canvas);
  const plot = createScatterRenderer(device, canvas);
  try {
    expect(await plot.pick({result}, 0, 0)).toBeUndefined();
    await vi.waitFor(() => expect(plot.draw({result})).toBe(true), WAIT);
    const offset = 94 / 200 / 3;
    expect(await plot.pick({result}, 0.5 - offset, 0.5 + offset)).toBe(1);
    expect(await plot.pick({result}, 0, 0)).toBeNull();
    const legacy = {result: {...result, centeredValues: undefined}};
    expect(await plot.pick(legacy, 0.5, 0.5 + offset)).toBe(1);
    expect(await plot.pick(legacy, 0.5 - offset, 0.5 + offset)).toBeNull();
    expect(() => plot.draw({result, significance: 1 - 1e-9})).toThrow('significance');
    const nonStorage = device.createBuffer({byteLength: 16, usage: Buffer.VERTEX});
    try {
      expect(() => plot.draw({result: {...result, spatialLag: nonStorage}})).toThrow('STORAGE');
    } finally {
      nonStorage.destroy();
    }
    const cachedView = {result};
    expect(plot.draw(cachedView)).toBe(true);
    result.spatialLag.destroy();
    const submit = vi.spyOn(device, 'submit');
    try {
      expect(plot.draw(cachedView)).toBe(false);
      expect(await plot.pick(cachedView, 0, 0)).toBeUndefined();
      expect(submit).not.toHaveBeenCalled();
    } finally {
      submit.mockRestore();
    }
    plot.destroy();
    expect(await plot.pick({result}, 0, 0)).toBeUndefined();
  } finally {
    plot.destroy();
    canvas.remove();
    retire();
  }
}, 60000);

test('keeps the focus marker at both ends of keyboard navigation and for a single drawable point', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Moran scatter requires WebGPU');
  const multiple = createResult(device);
  const single = createResult(device, [-1, Number.NaN, Number.NaN, Number.NaN]);
  const canvas = document.createElement('canvas');
  canvas.style.cssText = 'width: 200px; height: 200px';
  document.body.append(canvas);
  const plot = createScatterRenderer(device, canvas);
  const createEncoder = device.createCommandEncoder.bind(device);
  const encoderSpy = vi.spyOn(device, 'createCommandEncoder');
  const draw = vi.fn();
  try {
    await vi.waitFor(() => expect(plot.draw({result: multiple.result})).toBe(true), WAIT);
    encoderSpy.mockImplementation(props => {
      const encoder = createEncoder(props);
      const beginRenderPass = encoder.beginRenderPass.bind(encoder);
      vi.spyOn(encoder, 'beginRenderPass').mockImplementation(passProps => {
        const pass = beginRenderPass(passProps);
        const drawPass = pass.draw.bind(pass);
        vi.spyOn(pass, 'draw').mockImplementation(drawProps => {
          draw(drawProps);
          return drawPass(drawProps);
        });
        return pass;
      });
      return encoder;
    });
    for (const [result, row, direction] of [
      [multiple.result, 0, 'previous'],
      [multiple.result, 3, 'next'],
      [single.result, 0, 'previous'],
      [single.result, 0, 'next']
    ] as const) {
      expect(await plot.moveFocus({result, selected: row}, direction, row)).toBeNull();
      expect(draw).toHaveBeenLastCalledWith({vertexCount: 4, instanceCount: result.count + 1});
    }
  } finally {
    encoderSpy.mockRestore();
    plot.destroy();
    canvas.remove();
    multiple.retire();
    single.retire();
  }
}, 60000);

test('updates a selection-only scatter by keyboard, cancels old picks, edits bounds and redraws after a DPR-only change', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Moran scatter requires WebGPU');
  const {result, retire} = createResult(device, [-1, Number.NaN, 1, 1]);
  const host = createHost();
  const firstSelect = vi.fn();
  const secondSelect = vi.fn();
  const onBrush = vi.fn();
  const mediaQueries: EventTarget[] = [];
  vi.stubGlobal('devicePixelRatio', 1);
  const matchMedia = vi.spyOn(window, 'matchMedia').mockImplementation(() => {
    const query = new EventTarget();
    mediaQueries.push(query);
    return query as MediaQueryList;
  });
  const createBuffer = device.createBuffer.bind(device);
  const intercept = vi.spyOn(device, 'createBuffer');
  let finishPick: ((data: Uint8Array) => void) | undefined;
  function key(target: HTMLCanvasElement, command: string) {
    flushSync(() =>
      target.dispatchEvent(new KeyboardEvent('keydown', {key: command, bubbles: true}))
    );
  }
  try {
    host.render(createElement(MoranScatterplot, {result, onSelect: firstSelect}));
    const canvas = host.container.querySelector('canvas')!;
    const accessibleFocus = () => host.container.querySelector('[aria-live]')?.textContent;
    expect(canvas.tabIndex).toBe(0);
    canvas.focus();
    await vi.waitFor(() => {
      expect(canvas.width).toBe(200);
      expect(mediaQueries.length).toBeGreaterThanOrEqual(2);
    }, WAIT);
    key(canvas, 'ArrowRight');
    await vi.waitFor(() => expect(accessibleFocus()).toBe('Observation 1 of 4'), WAIT);
    key(canvas, 'ArrowRight');
    await vi.waitFor(() => expect(accessibleFocus()).toBe('Observation 3 of 4'), WAIT);
    key(canvas, 'Enter');
    expect(firstSelect).toHaveBeenCalledExactlyOnceWith(2);
    firstSelect.mockClear();

    intercept.mockImplementation(props => {
      const buffer = createBuffer(props);
      if (props && 'usage' in props && props.usage === (Buffer.MAP_READ | Buffer.COPY_DST)) {
        vi.spyOn(buffer, 'readAsync').mockImplementation(
          () =>
            new Promise(resolve => {
              finishPick = resolve;
            })
        );
      }
      return buffer;
    });
    function startPick() {
      finishPick = undefined;
      canvas.dispatchEvent(new MouseEvent('click', {bubbles: true, clientX: 50, clientY: 50}));
      if (!finishPick) throw new Error('Expected a pending pick');
      return finishPick as (data: Uint8Array) => void;
    }
    const pickedRow = new Uint8Array([1, 0, 0, 0]);
    startPick()(pickedRow);
    await vi.waitFor(() => expect(firstSelect).toHaveBeenCalledExactlyOnceWith(0), WAIT);
    firstSelect.mockClear();

    const settleObsoletePick = startPick();
    host.render(createElement(MoranScatterplot, {result, onSelect: secondSelect, onBrush}));
    settleObsoletePick(pickedRow);
    // Both the renderer's readback continuation and the component's handler settle before this.
    await new Promise(resolve => setTimeout(resolve, 0));
    expect(firstSelect).not.toHaveBeenCalled();
    expect(secondSelect).not.toHaveBeenCalled();
    intercept.mockRestore();

    const details = host.container.querySelector('details')!;
    details.open = true;
    const firstBound = details.querySelector('input')!;
    const setValue = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')?.set;
    flushSync(() => {
      setValue?.call(firstBound, '-1.5');
      firstBound.dispatchEvent(new Event('input', {bubbles: true}));
    });
    details.querySelector('button')?.click();
    expect(onBrush).toHaveBeenCalledExactlyOnceWith([-1.5, -3, 3, 3]);

    details.open = false;
    const width = canvas.getBoundingClientRect().width;
    const submit = vi.spyOn(device, 'submit');
    vi.stubGlobal('devicePixelRatio', 2);
    for (const query of [...mediaQueries]) query.dispatchEvent(new Event('change'));
    await vi.waitFor(() => expect(canvas.width).toBe(400), WAIT);
    expect(canvas.getBoundingClientRect().width).toBe(width);
    expect(submit).toHaveBeenCalled();
    submit.mockRestore();
  } finally {
    host.destroy();
    retire();
    intercept.mockRestore();
    matchMedia.mockRestore();
    vi.unstubAllGlobals();
  }
}, 60000);
