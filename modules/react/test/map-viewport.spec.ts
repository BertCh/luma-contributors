// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createElement, createRef} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, onTestFinished, test, vi} from 'vitest';
import {
  createMapStyle,
  getTransform,
  MapViewport,
  type Coordinate,
  type MapFeature,
  type MapHandle,
  type MapViewportProps
} from '../src/map';

function mountViewport(overrides: Partial<MapViewportProps> = {}) {
  const host = document.createElement('div');
  host.style.cssText = 'display:grid;width:640px;height:500px';
  document.body.append(host);
  const root = createRoot(host);
  onTestFinished(() => {
    root.unmount();
    host.remove();
  });
  const onDraw = vi.fn();
  const onFilter = vi.fn();
  const onSelect = vi.fn();
  const features: MapFeature[] = [-1, 0, 1].map(longitude => ({
    type: 'Feature',
    properties: {},
    geometry: {type: 'Point', coordinates: [longitude, 0]}
  }));
  const ref = createRef<MapHandle>();
  let props: MapViewportProps = {
    ref,
    active: 'stops',
    layers: [
      {
        id: 'stops',
        features,
        fills: [],
        style: createMapStyle(),
        included: new Set([1, 2])
      }
    ],
    labels: ['West', 'Center', 'East'],
    initialBounds: [-2, -2, 2, 2],
    selected: null,
    highlighted: null,
    basemap: 'None',
    showGrid: false,
    showLabels: false,
    onDraw,
    onFilter,
    onSelect
  };
  function update(change: Partial<MapViewportProps>) {
    props = {...props, ...change};
    flushSync(() => root.render(createElement(MapViewport, props)));
  }
  update(overrides);
  const canvas = host.querySelector('canvas')!;
  function activate(label: string) {
    const button = host.querySelector<HTMLButtonElement>(`button[aria-label="${label}"]`)!;
    flushSync(() => button.click());
    expect(document.activeElement).toBe(canvas);
  }
  function press(...keys: string[]) {
    for (const key of keys) {
      flushSync(() => canvas.dispatchEvent(new KeyboardEvent('keydown', {key, bubbles: true})));
    }
  }
  function pointer(type: string, [horizontal, vertical]: Coordinate, pointerId = 1) {
    const bounds = canvas.getBoundingClientRect();
    flushSync(() =>
      canvas.dispatchEvent(
        new PointerEvent(type, {
          bubbles: true,
          pointerId,
          clientX: bounds.left + horizontal,
          clientY: bounds.top + vertical
        })
      )
    );
  }
  function screen(coordinate: Coordinate) {
    const {width, height} = canvas.getBoundingClientRect();
    return getTransform(ref.current!.getCamera(), {width, height}).screen(coordinate);
  }
  return {
    host,
    canvas,
    ref,
    features,
    layer: props.layers[0],
    update,
    activate,
    press,
    pointer,
    screen,
    onDraw,
    onFilter,
    onSelect
  };
}

test('an unsplit viewport uses Canvas even when the browser exposes WebGPU', () => {
  const getWebGPU = vi.fn(() => ({requestAdapter: vi.fn(async () => null)}));
  const descriptor = Object.getOwnPropertyDescriptor(navigator, 'gpu');
  Object.defineProperty(navigator, 'gpu', {configurable: true, get: getWebGPU});
  onTestFinished(() => {
    if (descriptor) Object.defineProperty(navigator, 'gpu', descriptor);
    else Reflect.deleteProperty(navigator, 'gpu');
  });
  const {host, canvas, ref} = mountViewport();
  expect(host.querySelector('[data-renderer]')?.getAttribute('data-renderer')).toBe('canvas');
  expect(host.querySelectorAll('canvas')).toHaveLength(2);
  expect(getWebGPU).not.toHaveBeenCalled();
  expect(ref.current!.capture()).toBe(canvas.toDataURL('image/png'));
});

test('publishing a replacement map context also redraws the navigation overview', () => {
  function landRectangle(center: number): MapFeature {
    return {
      type: 'Feature',
      properties: {},
      geometry: {
        type: 'Polygon',
        coordinates: [
          [
            [center - 20, -20],
            [center + 20, -20],
            [center + 20, 20],
            [center - 20, 20],
            [center - 20, -20]
          ]
        ]
      }
    };
  }
  const land = [landRectangle(90)];
  const {host, update} = mountViewport({context: {land}});
  const open = host.querySelector<HTMLButtonElement>('button[aria-label="Map navigation"]')!;
  flushSync(() => open.click());
  const overview = host.querySelector<HTMLCanvasElement>('.gis-overview canvas')!;
  const pixel = () => [...overview.getContext('2d')!.getImageData(96, 96, 1, 1).data];
  const water = pixel();
  land[0] = landRectangle(0);
  update({context: {land}});
  expect(pixel()).not.toEqual(water);
});

test('keyboard inspection skips filtered rows, drawing supports undo and measurements announce results', () => {
  const {host, activate, press, onDraw, onSelect} = mountViewport();
  activate('Pan and inspect');
  press('PageDown');
  expect(onSelect).toHaveBeenLastCalledWith(1);
  press('Home');
  activate('Draw line');
  press(' ', 'ArrowRight', ' ', 'Backspace', 'Enter');
  expect(onDraw).not.toHaveBeenCalled();
  press(' ', 'Enter');
  expect(onDraw).toHaveBeenCalledTimes(1);
  const line = onDraw.mock.calls[0][0].geometry;
  expect(line.type).toBe('LineString');
  expect(line.coordinates).toHaveLength(2);
  expect(line.coordinates[1][0]).toBeGreaterThan(line.coordinates[0][0]);
  activate('Measure distance');
  press(' ', 'ArrowRight', ' ', 'Enter');
  expect(host.querySelector('[role="status"]')?.textContent).toMatch(/km/);
  press('Escape');
  expect(host.querySelector('.gis-guidebar')).toBeNull();
  expect(onDraw).toHaveBeenCalledTimes(1);
});

test('box selection uses the release position without a move event and ignores cancelled drags', () => {
  const {canvas, activate, press, onFilter} = mountViewport();
  vi.spyOn(canvas, 'setPointerCapture').mockImplementation(() => {});
  const bounds = canvas.getBoundingClientRect();
  function pointer(type: string, offset: number) {
    flushSync(() =>
      canvas.dispatchEvent(
        new PointerEvent(type, {
          bubbles: true,
          pointerId: 1,
          clientX: bounds.left + bounds.width / 2 + offset,
          clientY: bounds.top + bounds.height / 2 + offset
        })
      )
    );
  }
  activate('Box select');
  pointer('pointerdown', -10);
  pointer('pointercancel', 10);
  pointer('pointerup', 10);
  expect(onFilter).not.toHaveBeenCalled();
  pointer('pointerdown', -10);
  pointer('pointerup', 10);
  expect(onFilter).toHaveBeenCalledWith([1]);
  activate('Box select');
  press('ArrowLeft', 'ArrowUp', ' ', 'ArrowRight', 'ArrowRight', 'ArrowDown', 'ArrowDown', 'Enter');
  expect(onFilter).toHaveBeenCalledTimes(2);
  expect(onFilter).toHaveBeenLastCalledWith([1]);
});

function centerAlpha(canvas: HTMLCanvasElement) {
  return canvas
    .getContext('2d')!
    .getImageData(Math.floor(canvas.width / 2), Math.floor(canvas.height / 2), 1, 1).data[3];
}

test('Canvas repaints both bitmaps on DPR changes and on context restoration', async () => {
  vi.stubGlobal('devicePixelRatio', 1);
  onTestFinished(() => {
    vi.unstubAllGlobals();
  });
  const {host, canvas} = mountViewport({highlighted: 1});
  const marks = canvas.nextElementSibling as HTMLCanvasElement;
  const initialWidth = canvas.width;
  const initialHeight = canvas.height;
  expect(centerAlpha(canvas)).toBe(255);
  expect(centerAlpha(marks)).toBeGreaterThan(0);

  vi.stubGlobal('devicePixelRatio', 1.5);
  flushSync(() => window.dispatchEvent(new Event('resize')));
  await vi.waitFor(() => expect(canvas.width).toBe(Math.round(initialWidth * 1.5)));
  expect(canvas.height).toBe(Math.round(initialHeight * 1.5));
  expect(marks.width).toBe(canvas.width);
  expect(centerAlpha(canvas)).toBe(255);
  expect(centerAlpha(marks)).toBeGreaterThan(0);

  for (const surface of [canvas, marks]) surface.width = surface.width;
  expect(centerAlpha(canvas)).toBe(0);
  expect(centerAlpha(marks)).toBe(0);
  flushSync(() => canvas.dispatchEvent(new Event('contextrestored')));
  expect(centerAlpha(canvas)).toBe(255);
  expect(centerAlpha(marks)).toBeGreaterThan(0);
  expect(host.querySelector('[data-renderer]')?.getAttribute('data-renderer')).toBe('canvas');
});

test('coalesced pointer hover clears when filtering or replacing the hovered geometry', async () => {
  const {canvas, host, layer, features, update, pointer, screen} = mountViewport();
  const marks = canvas.nextElementSibling as HTMLCanvasElement;
  const checkMembership = vi.spyOn(layer.included!, 'has');
  checkMembership.mockClear();
  pointer('pointermove', screen([1, 0]));
  pointer('pointermove', screen([0, 0]));
  expect(checkMembership).not.toHaveBeenCalled();
  await vi.waitFor(() => expect(host.querySelector('.gis-tooltip')?.textContent).toBe('Center'));
  expect(centerAlpha(marks)).toBeGreaterThan(0);
  update({layers: [{...layer, included: new Set([2])}], selected: 1, highlighted: 1});
  expect(host.querySelector('.gis-tooltip')).toBeNull();
  expect(centerAlpha(marks)).toBe(0);

  update({layers: [layer], selected: null, highlighted: null});
  pointer('pointermove', screen([0, 0]));
  await vi.waitFor(() => expect(host.querySelector('.gis-tooltip')?.textContent).toBe('Center'));
  [features[1], features[2]] = [features[2], features[1]];
  update({layers: [{...layer}], labels: ['West', 'East', 'Center']});
  expect(host.querySelector('.gis-tooltip')).toBeNull();
  expect(centerAlpha(marks)).toBe(0);
  pointer('pointermove', screen([0, 0]));
  await vi.waitFor(() => expect(host.querySelector('.gis-tooltip')?.textContent).toBe('Center'));
});

test('pan applies the latest drag sample per frame and commits the exact release location', async () => {
  const {canvas, pointer, ref} = mountViewport();
  vi.spyOn(canvas, 'setPointerCapture').mockImplementation(() => {});
  const initialCamera = ref.current!.getCamera();
  const size = {width: 640, height: 500};
  const transform = getTransform(initialCamera, size);
  const start: Coordinate = [300, 240];
  pointer('pointerdown', start);
  pointer('pointermove', [310, 240]);
  pointer('pointermove', [330, 240]);
  expect(ref.current!.getCamera()).toEqual(initialCamera);
  await vi.waitFor(() =>
    expect(ref.current!.getCamera()).toEqual(transform.move(start, [330, 240]))
  );
  pointer('pointermove', [340, 240]);
  pointer('pointerup', [350, 240]);
  expect(ref.current!.getCamera()).toEqual(transform.move(start, [350, 240]));
});

test('a pinch beginning before the pending pan frame keeps the stationary finger anchored', () => {
  const {canvas, pointer, ref, screen} = mountViewport();
  vi.spyOn(canvas, 'setPointerCapture').mockImplementation(() => {});
  const camera = {longitude: 0, latitude: 0, zoom: 5};
  flushSync(() => ref.current!.setCamera(camera));
  const anchor = getTransform(camera, {width: 640, height: 500}).world([200, 250]);
  const requestFrame = vi.spyOn(globalThis, 'requestAnimationFrame').mockReturnValue(42);
  const cancelFrame = vi.spyOn(globalThis, 'cancelAnimationFrame').mockImplementation(() => {});
  onTestFinished(() => {
    requestFrame.mockRestore();
    cancelFrame.mockRestore();
  });

  pointer('pointerdown', [200, 250], 1);
  pointer('pointermove', [240, 250], 1);
  expect(requestFrame).toHaveBeenCalledTimes(1);
  expect(ref.current!.getCamera()).toEqual(camera);
  pointer('pointerdown', [440, 250], 2);
  pointer('pointermove', [460, 250], 2);
  const [horizontal, vertical] = screen(anchor);
  expect(horizontal).toBeCloseTo(240, 8);
  expect(vertical).toBeCloseTo(250, 8);
});

test('keyboard inspection and crosshair use the current center after pointer hover and resize', async () => {
  const {canvas, host, onSelect, pointer, press, screen} = mountViewport();
  pointer('pointermove', screen([1, 0]));
  await vi.waitFor(() => expect(host.querySelector('.gis-tooltip')?.textContent).toBe('East'));
  vi.spyOn(canvas, 'matches').mockImplementation(selector => selector === ':focus-visible');
  flushSync(() => canvas.focus());
  press('Enter');
  expect(onSelect).toHaveBeenLastCalledWith(1);
  const crosshair = host.querySelector<HTMLElement>('.gis-crosshair')!;
  expect(crosshair.style.left).toBe('320px');
  host.style.width = '560px';
  await vi.waitFor(() => expect(crosshair.style.left).toBe('280px'));
  press('Enter');
  expect(onSelect).toHaveBeenLastCalledWith(1);
});

test('both closed tools validate projected and geographic polygon geometry', async () => {
  const {activate, canvas, host, onDraw, pointer, press, ref, screen} = mountViewport();
  const streetCamera = {longitude: 0, latitude: 60, zoom: 5};
  flushSync(() => ref.current!.setCamera(streetCamera));
  vi.spyOn(canvas, 'setPointerCapture').mockImplementation(() => {});
  function placeVertices(points: Coordinate[]) {
    for (const point of points) {
      pointer('pointerdown', point);
      pointer('pointerup', point);
    }
  }
  const bowTie: Coordinate[] = [
    [310, 240],
    [330, 260],
    [310, 260],
    [330, 240]
  ];
  const straight: Coordinate[] = [
    [320, 250],
    [330, 260],
    [340, 270]
  ];
  const geographicCrossing: Coordinate[] = [
    [160, 430],
    [480, 70],
    [320, 254],
    [320, 270]
  ];
  const finish = () =>
    [...host.querySelectorAll('button')].find(button => button.textContent === 'Finish');
  const measurement = () => host.querySelector('.gis-guidebar strong');
  for (const tool of ['Draw polygon', 'Measure area']) {
    flushSync(() => ref.current!.setCamera(streetCamera));
    activate(tool);
    placeVertices(bowTie);
    press('Enter');
    expect(host.querySelector('[role="status"]')?.textContent).toMatch(/edges must not cross/i);
    expect(host.querySelector('.gis-guidebar')?.textContent).toMatch(/edges must not cross/i);
    expect(host.querySelector('.gis-guidebar strong')).toBeNull();
    expect(finish()?.disabled).toBe(false);
    activate(tool);
    placeVertices(geographicCrossing.slice(0, 3));
    if (tool === 'Measure area') {
      expect(measurement()).not.toBeNull();
      pointer('pointermove', geographicCrossing[3]);
      await vi.waitFor(() => expect(measurement()).toBeNull());
      pointer('pointermove', geographicCrossing[2]);
      await vi.waitFor(() => expect(measurement()).not.toBeNull());
    }
    placeVertices(geographicCrossing.slice(3));
    expect(measurement()).toBeNull();
    expect(finish()?.disabled).toBe(false);
    press('Enter');
    expect(host.querySelector('[role="status"]')?.textContent).toMatch(/edges must not cross/i);
    expect(host.querySelector('.gis-guidebar strong')).toBeNull();
    activate(tool);
    placeVertices(straight);
    expect(finish()?.disabled).toBe(true);
    press('Enter');
    expect(finish()).toBeDefined();
    expect(host.querySelector('.gis-guidebar strong')).toBeNull();
    activate(tool);
    placeVertices([-8, 0, 8].map(longitude => screen([longitude, 60 + longitude / 2])));
    expect(finish()?.disabled).toBe(false);
    press('Enter');
    expect(host.querySelector('[role="status"]')?.textContent).toMatch(
      /needs area in longitude and latitude/i
    );

    flushSync(() => ref.current!.setCamera({longitude: 0, latitude: 0, zoom: 1}));
    activate(tool);
    placeVertices(
      (
        [
          [-120, 0],
          [120, 0],
          [0, 45]
        ] as Coordinate[]
      ).map(screen)
    );
    press('Enter');
    expect(host.querySelector('[role="status"]')?.textContent).toMatch(/180° of longitude/i);
    expect(onDraw).not.toHaveBeenCalled();
  }
  flushSync(() => ref.current!.setCamera(streetCamera));
  activate('Draw polygon');
  placeVertices([
    [320, 250],
    [330, 260],
    [340, 269]
  ]);
  press('Enter');
  expect(onDraw).toHaveBeenCalledTimes(1);
  expect(onDraw.mock.calls[0][0].geometry.type).toBe('Polygon');
});
