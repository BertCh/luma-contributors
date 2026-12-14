// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Deck, Layer} from '@deck.gl/core';
import {Buffer, type Device, luma} from '@luma.gl/core/api';
import {webgpuAdapter} from '@luma.gl/core/webgpu';
import {createElement, createRef, StrictMode, type ReactNode, useLayoutEffect} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, it, vi} from 'vitest';
import {Analysis, useAnalysisDevice} from '../src/core/analysis';
import {createLeases} from '../src/core/resources';
import {DeckMapViewport, type DeckMapViewportProps, type ResidentOverlay} from '../src/map/deck';
import type {MapFeature} from '../src/map/features';
import {createMapStyle} from '../src/map/layers';
import {getVisibleBounds} from '../src/map/navigation';
import {type Coordinate, fitBounds, getTransform} from '../src/map/projection';
import {boxRing, selectMapRows} from '../src/map/selection';
import type {MapHandle} from '../src/map/viewport';

const SIZE = {width: 640, height: 500};
const WAIT = {timeout: 10000, interval: 100};
const FEATURES: MapFeature[] = [
  {
    type: 'Feature',
    properties: {},
    geometry: {
      type: 'Polygon',
      coordinates: [
        [
          [-2, -2],
          [0, -2],
          [0, 2],
          [-2, 2],
          [-2, -2]
        ]
      ]
    }
  },
  {
    type: 'Feature',
    properties: {},
    geometry: {
      type: 'LineString',
      coordinates: [
        [0.5, -1],
        [2, 1]
      ]
    }
  },
  {type: 'Feature', properties: {}, geometry: {type: 'Point', coordinates: [1.5, -1.5]}}
];
const OVERLAY = {
  id: 'mixed',
  features: FEATURES,
  fills: ['#f23d50', '#1c3280', '#e8fa10'],
  style: {...createMapStyle(), opacity: 1, size: 6}
};
const CENTER = [-1, 0] as const;
const POINT = [1.5, -1.5] as const;

function mountMap() {
  const container = document.createElement('div');
  container.style.cssText = 'display:grid;width:640px;height:500px';
  document.body.append(container);
  const root = createRoot(container);
  const reference = createRef<MapHandle>();
  const props = {
    ref: reference,
    initialBounds: [-3, -3, 3, 3],
    active: 'mixed',
    layers: [OVERLAY],
    labels: ['Polygon', 'Line', 'Point'],
    selected: null,
    highlighted: null,
    basemap: 'None',
    showGrid: false,
    showLabels: false,
    onSelect: vi.fn(),
    onFilter: vi.fn(),
    onDraw: vi.fn(),
    onSplit: vi.fn(),
    onUnavailable: vi.fn()
  } satisfies DeckMapViewportProps;
  function render(device?: Device, updates?: Partial<DeckMapViewportProps>, children?: ReactNode) {
    const element = createElement(DeckMapViewport, {...props, ...updates}, children);
    flushSync(() =>
      root.render(
        createElement(
          StrictMode,
          null,
          device ? createElement(Analysis, {device}, element) : element
        )
      )
    );
  }
  function surface() {
    const canvas = container.querySelector<HTMLCanvasElement>(
      'canvas[aria-label="Interactive map"]'
    );
    if (!canvas) throw new Error('Missing map control surface');
    return canvas;
  }
  function press(...keys: string[]) {
    for (const key of keys) {
      flushSync(() => surface().dispatchEvent(new KeyboardEvent('keydown', {key, bubbles: true})));
    }
  }
  function activate(label: string) {
    const button = container.querySelector<HTMLButtonElement>(`button[aria-label="${label}"]`);
    if (!button) throw new Error(`Missing map tool ${label}`);
    flushSync(() => button.click());
    expect(document.activeElement).toBe(surface());
  }
  function pointer(type: string, [left, top]: Coordinate) {
    const rectangle = surface().getBoundingClientRect();
    flushSync(() =>
      surface().dispatchEvent(
        new PointerEvent(type, {
          bubbles: true,
          pointerId: 1,
          pointerType: 'mouse',
          clientX: rectangle.left + left,
          clientY: rectangle.top + top
        })
      )
    );
  }
  function moveThrough(points: Coordinate[]) {
    pointer('pointerdown', points[0]);
    for (const point of points.slice(1, -1)) pointer('pointermove', point);
    pointer('pointerup', points.at(-1)!);
  }
  function destroy() {
    root.unmount();
    container.remove();
  }
  return {container, reference, props, render, surface, press, activate, moveThrough, destroy};
}

async function readPixel(capture: string, [left, top]: Coordinate) {
  expect(capture).toMatch(/^data:image\/png/);
  const image = new Image();
  image.src = capture;
  await image.decode();
  const canvas = document.createElement('canvas');
  canvas.width = image.width;
  canvas.height = image.height;
  const context = canvas.getContext('2d')!;
  context.drawImage(image, 0, 0);
  return Array.from(
    context.getImageData(
      Math.round((left * image.width) / SIZE.width),
      Math.round((top * image.height) / SIZE.height),
      1,
      1
    ).data
  );
}

function trackMapModels() {
  const live = new Set<ReturnType<Layer['getModels']>[number]>();
  const releases = new Map<ReturnType<Layer['getModels']>[number], () => void>();
  const getModels = Layer.prototype.getModels;
  const observe = vi.spyOn(Layer.prototype, 'getModels').mockImplementation(function (this: Layer) {
    const models = getModels.call(this);
    if (!this.id.startsWith('workspace-')) return models;
    for (const model of models) {
      if (releases.has(model)) continue;
      live.add(model);
      const destroy = model.destroy;
      const tracked = vi.spyOn(model, 'destroy').mockImplementation(() => {
        live.delete(model);
        destroy.call(model);
      });
      releases.set(model, () => tracked.mockRestore());
    }
    return models;
  });
  return {
    live,
    observed: releases,
    restore() {
      observe.mockRestore();
      for (const restore of releases.values()) restore();
    }
  };
}

function trackGpuCapture() {
  const redraw = vi.spyOn(Deck.prototype, 'redraw');
  return {
    capture(handle: MapHandle) {
      redraw.mockClear();
      const capture = handle.capture();
      expect(redraw).toHaveBeenCalledWith('Workspace map capture');
      return capture;
    },
    restore: () => redraw.mockRestore()
  };
}

function expectColorClose(actual: number[], expected: readonly number[]) {
  expect(actual).toHaveLength(expected.length);
  actual.forEach((component, channel) =>
    expect(Math.abs(component - expected[channel])).toBeLessThanOrEqual(2)
  );
}

const WATER = [232, 231, 226, 255] as const;
const EMPTY_POINT: Coordinate = [2.7, 2.7];

function ObserveDevice({observe}: {observe: (device: Device | null) => void}) {
  const device = useAnalysisDevice();
  useLayoutEffect(() => observe(device), [device, observe]);
  return null;
}

it('captures and picks mixed rows, preserves clip projection, and shares Canvas gesture rules in Strict Mode', async () => {
  const map = mountMap();
  const canvasHome = document.createElement('div');
  const borrowedCanvas = document.createElement('canvas');
  borrowedCanvas.style.cssText = 'width:200px;height:160px';
  canvasHome.append(borrowedCanvas, document.createElement('span'));
  const device = await luma.createDevice({
    type: 'webgpu',
    adapters: [webgpuAdapter],
    createCanvasContext: {canvas: borrowedCanvas}
  });
  expect(device.getDefaultCanvasContext().props.alphaMode).toBe('opaque');
  const destroyDevice = vi.spyOn(device, 'destroy');
  const resources = trackMapModels();
  const gpu = trackGpuCapture();
  const observe = vi.fn();
  const splitOverlay = {...OVERLAY, comparison: ['#1234c9', '#00ff00', 'blue']};
  try {
    map.render(
      device,
      {layers: [splitOverlay], split: 0.5, basemap: 'Paper'},
      createElement(ObserveDevice, {observe})
    );
    const handle = map.reference.current!;
    const transform = getTransform(handle.getCamera(), SIZE);
    expect(await readPixel(handle.capture(), transform.screen(CENTER))).toEqual([242, 61, 80, 255]);
    expect(await readPixel(handle.capture(), transform.screen(EMPTY_POINT))).toEqual(WATER);
    await vi.waitFor(() => {
      expect(map.container.querySelector('[data-renderer="webgpu"]')).not.toBeNull();
      expect(map.container.contains(borrowedCanvas)).toBe(true);
      expect(observe).toHaveBeenLastCalledWith(device);
    }, WAIT);
    await vi.waitFor(async () => {
      const capture = gpu.capture(handle);
      expect(await readPixel(capture, transform.screen(EMPTY_POINT))).toEqual(WATER);
      expect(await readPixel(capture, transform.screen(CENTER))).toEqual([242, 61, 80, 255]);
      expect(await readPixel(capture, transform.screen([1.25, 0]))).toEqual([0, 255, 0, 255]);
      expect(await readPixel(capture, transform.screen(POINT))).toEqual([0, 0, 255, 255]);
    }, WAIT);
    const divider = map.container.querySelector<HTMLInputElement>(
      '[aria-label="Comparison divider"]'
    );
    expect(divider?.value).toBe('50');
    flushSync(() => {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')?.set?.call(
        divider,
        '65'
      );
      divider?.dispatchEvent(new Event('input', {bubbles: true}));
    });
    expect(map.props.onSplit).toHaveBeenLastCalledWith(0.65);
    vi.spyOn(map.surface(), 'setPointerCapture').mockImplementation(() => {});
    map.moveThrough([transform.screen(CENTER), transform.screen(CENTER)]);
    await vi.waitFor(() => expect(map.props.onSelect).toHaveBeenLastCalledWith(0), WAIT);
    const filtered = {
      ...splitOverlay,
      fills: ['#ff000080', '#123', '#456'],
      included: new Set([0, 1])
    };
    const committed = {layers: [filtered], split: 0.5, basemap: 'Paper'} as const;
    map.render(device, committed);
    const immediate = handle.capture();
    map.moveThrough([transform.screen(POINT), transform.screen(POINT)]);
    await vi.waitFor(() => expect(map.props.onSelect).toHaveBeenLastCalledWith(null), WAIT);

    expectColorClose(await readPixel(immediate, transform.screen(CENTER)), [244, 115, 113, 255]);
    await vi.waitFor(async () => {
      const capture = gpu.capture(handle);
      expect(await readPixel(capture, transform.screen(EMPTY_POINT))).toEqual(WATER);
      expectColorClose(await readPixel(capture, transform.screen(CENTER)), [244, 115, 113, 255]);
      expectColorClose(await readPixel(capture, transform.screen(POINT)), [211, 210, 229, 255]);
    }, WAIT);

    const movedPoint: Coordinate = [2.5, 1.5];
    const movedFeatures: MapFeature[] = [
      FEATURES[0],
      FEATURES[1],
      {type: 'Feature', properties: {}, geometry: {type: 'Point', coordinates: movedPoint}}
    ];
    map.render(device, {layers: [{...splitOverlay, features: movedFeatures}], basemap: 'Paper'});
    map.moveThrough([transform.screen(movedPoint), transform.screen(movedPoint)]);
    await vi.waitFor(() => expect(map.props.onSelect).toHaveBeenLastCalledWith(2), WAIT);
    map.render(device, committed);

    const first = transform.screen([-2, -2.5]);
    const last = transform.screen([2.5, 1]);
    map.activate('Box select');
    map.moveThrough([first, last]);
    const boxMatches = selectMapRows(FEATURES, boxRing(first, last), transform.screen);
    expect(map.props.onFilter).toHaveBeenCalledExactlyOnceWith(boxMatches);

    const ring = [
      [0.9, -1.9],
      [2, -1.9],
      [2, -1],
      [1, -1]
    ].map(transform.screen);
    const lassoMatches = selectMapRows(FEATURES, ring, transform.screen);
    expect(lassoMatches).toEqual([2]);
    expect(lassoMatches).not.toEqual(boxMatches);
    map.activate('Lasso select');
    map.moveThrough(ring);
    expect(map.props.onFilter).toHaveBeenCalledTimes(2);
    expect(map.props.onFilter).toHaveBeenLastCalledWith(lassoMatches);

    map.activate('Box select');
    const rule = map.container.querySelector<HTMLSelectElement>(
      'select[aria-label="Selection rule"]'
    )!;
    flushSync(() => {
      rule.value = 'intersects';
      rule.dispatchEvent(new Event('change', {bubbles: true}));
    });
    const corner = transform.screen([-0.2, 1.4]);
    const opposite = transform.screen([0.2, 1.7]);
    const crossing = boxRing(corner, opposite);
    expect(selectMapRows(FEATURES, crossing, transform.screen)).toEqual([]);
    map.moveThrough([corner, opposite]);
    expect(map.props.onFilter).toHaveBeenCalledTimes(3);
    expect(map.props.onFilter).toHaveBeenLastCalledWith(
      selectMapRows(FEATURES, crossing, transform.screen, 'intersects')
    );

    map.activate('Draw polygon');
    map.press(' ', 'ArrowRight', ' ', 'ArrowDown', ' ');
    expect(map.container.querySelector('.gis-guide')).not.toBeNull();
    expect(await readPixel(handle.capture(), [327, 253])).not.toEqual(WATER);
    map.press('Enter');
    expect(map.props.onDraw).toHaveBeenCalledExactlyOnceWith(
      expect.objectContaining({
        geometry: {type: 'Polygon', coordinates: [expect.arrayContaining([expect.any(Array)])]}
      })
    );
    const bowTie: Coordinate[] = [
      [295, 225],
      [345, 275],
      [295, 275],
      [345, 225]
    ];
    map.activate('Measure area');
    for (const vertex of bowTie) map.moveThrough([vertex, vertex]);
    expect(map.container.querySelector('.gis-guidebar strong')).toBeNull();
    map.press('Enter');
    expect(map.container.querySelector('[role="status"]')?.textContent).toContain(
      'Edges must not cross'
    );
    map.press('Backspace');
    map.moveThrough([bowTie[2], bowTie[2]]);
    expect(map.container.querySelector('.gis-guidebar strong')).not.toBeNull();

    map.activate('Draw polygon');
    for (const vertex of bowTie) map.moveThrough([vertex, vertex]);
    map.press('Enter');
    expect(map.props.onDraw).toHaveBeenCalledTimes(1);
    expect(map.container.querySelector('[role="status"]')?.textContent).toContain(
      'Edges must not cross'
    );
    map.press('Escape');

    const bounds: [number, number, number, number] = [-2, -1, 3, 2];
    const previousCamera = handle.getCamera();
    flushSync(() => handle.fit(bounds));
    expect(map.reference.current!.getCamera()).toEqual(fitBounds(bounds, SIZE));
    expect(map.reference.current!.getBounds()).toEqual(
      getVisibleBounds(fitBounds(bounds, SIZE), SIZE)
    );
    map.press('[');
    expect(map.reference.current!.getCamera()).toEqual(previousCamera);
    map.press(']');
    expect(map.reference.current!.getCamera()).toEqual(fitBounds(bounds, SIZE));
    expect(map.props.onUnavailable).not.toHaveBeenCalled();

    map.destroy();
    await vi.waitFor(() => {
      expect(resources.observed.size).toBeGreaterThanOrEqual(6);
      expect(resources.live.size).toBe(0);
    }, WAIT);
    expect(destroyDevice).not.toHaveBeenCalled();
    expect(canvasHome.firstChild).toBe(borrowedCanvas);
    expect(borrowedCanvas.style.width).toBe('200px');
  } finally {
    if (map.container.isConnected) map.destroy();
    destroyDevice.mockRestore();
    resources.restore();
    gpu.restore();
    device.destroy();
    canvasHome.remove();
  }
}, 45000);

it('keeps startup leases and renders resident multipart rows, filters, and packed colors', async () => {
  const map = mountMap();
  const device = await luma.createDevice({type: 'webgpu', adapters: [webgpuAdapter]});
  const gpu = trackGpuCapture();
  const values = device.createBuffer({
    data: Float32Array.of(1, 0, 0.5),
    usage: Buffer.STORAGE | Buffer.COPY_DST
  });
  const packedColors = device.createBuffer({
    data: Uint8Array.of(255, 0, 0, 128, 0, 170, 255, 255, 170, 0, 255, 255),
    usage: Buffer.STORAGE | Buffer.COPY_DST
  });
  const readValues = vi.spyOn(values, 'readAsync');
  const readColors = vi.spyOn(packedColors, 'readAsync');
  const leases = createLeases('test map values', () => values.destroy());
  const packedLeases = createLeases('test map colors', () => packedColors.destroy());
  const extraPoint: Coordinate = [2.3, -1.7];
  const features: MapFeature[] = [
    FEATURES[0],
    FEATURES[1],
    {
      type: 'Feature',
      properties: {},
      geometry: {type: 'MultiPoint', coordinates: [[...POINT], extraPoint]}
    }
  ];
  const overlay: ResidentOverlay = {
    ...OVERLAY,
    features,
    resident: {
      format: 'float32',
      buffer: values,
      retain: leases.retain,
      scale: {domain: [0, 1], colors: ['#000', '#28c850']}
    }
  };
  const packed: ResidentOverlay = {
    ...overlay,
    resident: {format: 'rgba8unorm', buffer: packedColors, retain: packedLeases.retain}
  };
  let producerReleased = false;
  try {
    expect(device.canvasContext).toBeNull();
    map.render(device, {layers: [overlay], basemap: 'Paper'});
    leases.release();
    producerReleased = true;
    map.render(device, {layers: [{...overlay}], basemap: 'Paper'});
    expect(values.destroyed).toBe(false);
    const handle = map.reference.current!;
    const transform = getTransform(handle.getCamera(), SIZE);
    expect(handle.capture()).toBe('');
    await vi.waitFor(async () => {
      expect(device.canvasContext?.props.alphaMode).toBe('premultiplied');
      const capture = gpu.capture(handle);
      expect(await readPixel(capture, transform.screen(EMPTY_POINT))).toEqual(WATER);
      expect(await readPixel(capture, transform.screen(CENTER))).toEqual([40, 200, 80, 255]);
      expect(await readPixel(capture, transform.screen([1.25, 0]))).toEqual([0, 0, 0, 255]);
      expect(await readPixel(capture, transform.screen(POINT))).toEqual([20, 100, 40, 255]);
      expect(await readPixel(capture, transform.screen(extraPoint))).toEqual([20, 100, 40, 255]);
    }, WAIT);

    const filtered = {...overlay, included: new Set([0, 1])};
    map.render(device, {layers: [filtered], basemap: 'Paper'});
    expect(handle.capture()).toBe('');
    await vi.waitFor(async () => {
      const capture = gpu.capture(handle);
      expectColorClose(
        await readPixel(capture, transform.screen(extraPoint)),
        [213, 219, 209, 255]
      );
      expect(values.destroyed).toBe(false);
    }, WAIT);

    map.render(device, {layers: [packed], basemap: 'Paper'});
    await vi.waitFor(async () => {
      const capture = gpu.capture(handle);
      expectColorClose(await readPixel(capture, transform.screen(CENTER)), [244, 115, 113, 255]);
      expect(await readPixel(capture, transform.screen([1.25, 0]))).toEqual([0, 170, 255, 255]);
      expect(await readPixel(capture, transform.screen(extraPoint))).toEqual([170, 0, 255, 255]);
      expect(values.destroyed).toBe(true);
    }, WAIT);
    expect(readValues).not.toHaveBeenCalled();
    expect(readColors).not.toHaveBeenCalled();
    expect(map.props.onUnavailable).not.toHaveBeenCalled();
    map.destroy();
    await vi.waitFor(() => expect(device.canvasContext).toBeNull(), WAIT);
    expect(device.isLost).toBe(false);
  } finally {
    if (map.container.isConnected) map.destroy();
    if (!producerReleased) leases.release();
    packedLeases.release();
    gpu.restore();
    device.destroy();
  }
}, 45000);

it('replaces same-ID devices and changes active geometry and mixed highlights without stale layer state', async () => {
  const map = mountMap();
  const gpu = trackGpuCapture();
  const devices: Device[] = [];
  try {
    const settings = {
      id: 'workspace-deck-replacement',
      type: 'webgpu',
      adapters: [webgpuAdapter]
    } as const;
    const first = await luma.createDevice({...settings, adapters: [webgpuAdapter]});
    devices.push(first);
    const next = await luma.createDevice({...settings, adapters: [webgpuAdapter]});
    devices.push(next);
    const points = {...OVERLAY, id: 'points', features: [FEATURES[2]], fills: ['#e8fa10']};
    const lines = {...OVERLAY, id: 'lines', features: [FEATURES[1]], fills: ['#1c3280']};
    const props = {
      layers: [OVERLAY, points, lines],
      active: 'mixed',
      highlighted: 2,
      showGrid: true
    };
    map.render(first, props);
    const handle = map.reference.current!;
    const transform = getTransform(handle.getCamera(), SIZE);
    const interior = transform.screen([-1.35, 0.35]);
    await vi.waitFor(async () => {
      expect(await readPixel(gpu.capture(handle), interior)).toEqual([242, 61, 80, 255]);
    }, WAIT);
    const firstCanvas = first.getDefaultCanvasContext().htmlCanvas;
    map.render(next, props);
    await vi.waitFor(async () => {
      expect(map.container.contains(next.getDefaultCanvasContext().htmlCanvas ?? null)).toBe(true);
      expect(map.container.contains(firstCanvas ?? null)).toBe(false);
      expect(await readPixel(gpu.capture(handle), interior)).toEqual([242, 61, 80, 255]);
    }, WAIT);

    vi.spyOn(map.surface(), 'setPointerCapture').mockImplementation(() => {});
    map.render(next, {...props, active: 'points', highlighted: 0});
    await vi.waitFor(() => expect(gpu.capture(handle)).toMatch(/^data:image\/png/), WAIT);
    map.render(next, {...props, active: 'lines', highlighted: 0});
    await vi.waitFor(() => expect(gpu.capture(handle)).toMatch(/^data:image\/png/), WAIT);
    const midpoint = transform.screen([1.25, 0]);
    map.moveThrough([midpoint, midpoint]);
    await vi.waitFor(() => expect(map.props.onSelect).toHaveBeenLastCalledWith(0), WAIT);

    map.render(next, {...props, highlighted: 2});
    await vi.waitFor(() => expect(gpu.capture(handle)).toMatch(/^data:image\/png/), WAIT);
    map.render(next, {...props, highlighted: 0});
    await vi.waitFor(() => expect(gpu.capture(handle)).toMatch(/^data:image\/png/), WAIT);
    expect(map.props.onUnavailable).not.toHaveBeenCalled();
  } finally {
    map.destroy();
    gpu.restore();
    for (const device of devices) device.destroy();
  }
}, 45000);

it('preserves a connected React canvas sibling when its placement is incompatible', async () => {
  const host = document.createElement('div');
  document.body.append(host);
  const root = createRoot(host);
  const reference = createRef<HTMLCanvasElement>();
  const unavailable = vi.fn();
  const canvas = createElement('canvas', {ref: reference, key: 'analysis-canvas'});
  let device: Device | undefined;
  try {
    flushSync(() => root.render(createElement(StrictMode, null, canvas)));
    device = await luma.createDevice({
      type: 'webgpu',
      adapters: [webgpuAdapter],
      createCanvasContext: {canvas: reference.current!}
    });
    flushSync(() =>
      root.render(
        createElement(
          StrictMode,
          null,
          canvas,
          createElement(
            Analysis,
            {device, key: 'analysis'},
            createElement(DeckMapViewport, {
              initialBounds: [-3, -3, 3, 3],
              layers: [OVERLAY],
              active: 'mixed',
              selected: null,
              highlighted: null,
              labels: [],
              basemap: 'None',
              showGrid: false,
              showLabels: false,
              onSelect: vi.fn(),
              onFilter: vi.fn(),
              onDraw: vi.fn(),
              onUnavailable: unavailable
            })
          )
        )
      )
    );
    await vi.waitFor(() => expect(unavailable).toHaveBeenCalledOnce(), WAIT);
    expect(reference.current?.parentNode).toBe(host);
  } finally {
    expect(() => root.unmount()).not.toThrow();
    device?.destroy();
    host.remove();
  }
}, 45000);

it('picks the last of hundreds of overlapping mixed runs and skips it when filtered', async () => {
  const map = mountMap();
  const gpu = trackGpuCapture();
  const features: MapFeature[] = Array.from({length: 260}, (_, row) =>
    row % 2
      ? {
          type: 'Feature',
          properties: {},
          geometry: {
            type: 'LineString',
            coordinates: [
              [-2, 0],
              [2, 0]
            ]
          }
        }
      : {
          type: 'Feature',
          properties: {},
          geometry: {type: 'Point', coordinates: [0, 0]}
        }
  );
  const overlay = {...OVERLAY, features};
  try {
    map.render(undefined, {layers: [overlay]});
    const handle = map.reference.current!;
    await vi.waitFor(() => expect(gpu.capture(handle)).toMatch(/^data:image\/png/), WAIT);
    vi.spyOn(map.surface(), 'setPointerCapture').mockImplementation(() => {});
    map.moveThrough([
      [320, 250],
      [320, 250]
    ]);
    await vi.waitFor(() => expect(map.props.onSelect).toHaveBeenLastCalledWith(259), WAIT);
    map.render(undefined, {
      layers: [{...overlay, included: new Set(features.slice(0, -1).map((_feature, row) => row))}]
    });
    map.moveThrough([
      [320, 250],
      [320, 250]
    ]);
    await vi.waitFor(() => expect(map.props.onSelect).toHaveBeenLastCalledWith(258), WAIT);
    expect(map.props.onUnavailable).not.toHaveBeenCalled();
  } finally {
    map.destroy();
    gpu.restore();
  }
}, 45000);

it('supplies its own Analysis provider and reports device loss and startup failure once', async () => {
  const map = mountMap();
  const observe = vi.fn();
  let startup: ReturnType<typeof vi.spyOn> | undefined;
  try {
    map.render(undefined, undefined, createElement(ObserveDevice, {observe}));
    await vi.waitFor(() => expect(observe.mock.lastCall?.[0]?.type).toBe('webgpu'), WAIT);
    const [device] = observe.mock.lastCall! as [Device];
    device.destroy();
    await vi.waitFor(() => expect(map.props.onUnavailable).toHaveBeenCalledOnce(), WAIT);
  } finally {
    map.destroy();
  }
  const failedMap = mountMap();
  try {
    startup = vi
      .spyOn(webgpuAdapter, 'create')
      .mockRejectedValue(new Error('Adapter initialization rejected'));
    failedMap.render();
    await vi.waitFor(() => expect(failedMap.props.onUnavailable).toHaveBeenCalledOnce(), WAIT);
    expect(failedMap.props.onUnavailable.mock.lastCall?.[0]?.message).toContain(
      'Adapter initialization rejected'
    );
  } finally {
    startup?.mockRestore();
    failedMap.destroy();
  }
}, 45000);
