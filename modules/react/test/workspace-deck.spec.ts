// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Deck} from '@deck.gl/core';
import {luma} from '@luma.gl/core';
import type {Device} from '@luma.gl/core/api';
import {webgpuAdapter} from '@luma.gl/core/webgpu';
import {createElement, createRef, StrictMode, useLayoutEffect} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, onTestFinished, test, vi} from 'vitest';
import {useAnalysisDevice} from '../src/core';
import {
  createMapStyle,
  DeckMapViewport,
  type DeckMapViewportProps,
  getTransform,
  type Coordinate,
  type MapCamera,
  type MapFeature,
  type MapHandle,
  MapViewport,
  parseMapFeatures
} from '../src/map';
import {
  MapWorkspaceView,
  type MapDataset,
  type MapRenderer,
  type MapSample,
  type MapWorkspace,
  saveMapLayers,
  useMapWorkspace
} from '../src/workspace';
import {acquireSharedDevice, provideSharedDevice} from '../src/workspace/processing/gpu/device';

const SITES = {
  name: 'Sites',
  features: parseMapFeatures('lon,lat,name,value\n0,0,Delta,5\n1,1,Bay,2\n2,2,Lake,8'),
  style: {field: '', color: '#ff0000', opacity: 1, size: 4, outline: false}
};

function mountViewport(renderer: 'deck' | 'canvas') {
  const host = document.createElement('div');
  host.style.cssText = 'width:640px;height:500px;display:grid';
  document.body.append(host);
  const root = createRoot(host);
  onTestFinished(() => {
    root.unmount();
    host.remove();
  });
  const ref = createRef<MapHandle>();
  const onDraw = vi.fn();
  const onSelect = vi.fn();
  const onUnavailable = vi.fn();
  function render(updates: Partial<DeckMapViewportProps> = {}) {
    const props: DeckMapViewportProps = {
      ref,
      active: 'counties',
      initialBounds: [-2, -2, 2, 2],
      labels: [],
      layers: [],
      selected: null,
      highlighted: null,
      onDraw,
      onSelect,
      onFilter: vi.fn(),
      onUnavailable,
      basemap: 'Light',
      showGrid: false,
      showLabels: true,
      ...updates
    };
    flushSync(() => {
      root.render(
        createElement(
          StrictMode,
          null,
          createElement(renderer === 'deck' ? DeckMapViewport : MapViewport, props)
        )
      );
    });
  }
  const surface = () =>
    host.querySelector<HTMLCanvasElement>('canvas[aria-label="Interactive map"]')!;
  function key(key: string) {
    flushSync(() => surface().dispatchEvent(new KeyboardEvent('keydown', {key, bubbles: true})));
  }
  function pointer(type: string, [horizontal, vertical]: Coordinate) {
    const canvas = surface();
    const bounds = canvas.getBoundingClientRect();
    flushSync(() =>
      canvas.dispatchEvent(
        new PointerEvent(type, {
          bubbles: true,
          pointerId: 1,
          clientX: bounds.left + horizontal,
          clientY: bounds.top + vertical
        })
      )
    );
  }
  function chooseTool(label: string) {
    flushSync(() =>
      host.querySelector<HTMLButtonElement>(`button[aria-label="${label}"]`)!.click()
    );
  }
  async function waitForRenderer() {
    await vi.waitFor(
      () => {
        expect(host.querySelector<HTMLElement>('.gis-viewport')?.dataset['renderer']).toBe(
          renderer === 'deck' ? 'webgpu' : 'canvas'
        );
        expect(onUnavailable).not.toHaveBeenCalled();
      },
      {timeout: 10000}
    );
  }
  return {host, ref, onDraw, onSelect, render, surface, key, pointer, chooseTool, waitForRenderer};
}

function mountWorkspace(dataset: MapDataset = SITES, samples?: readonly MapSample[]) {
  const host = document.createElement('div');
  host.style.cssText = 'width:1200px;height:680px';
  document.body.append(host);
  const root = createRoot(host);
  let mounted = true;
  let workspace: MapWorkspace;
  let device: Device | null = null;
  function unmount() {
    if (!mounted) return;
    mounted = false;
    root.unmount();
    host.remove();
  }
  onTestFinished(unmount);

  function AnalysisConsumer() {
    const current = useAnalysisDevice();
    useLayoutEffect(() => {
      device = current;
    }, [current]);
    return null;
  }
  function Host({renderer}: {renderer?: MapRenderer}) {
    workspace = useMapWorkspace([dataset]);
    return createElement(MapWorkspaceView, {
      workspace,
      renderer,
      samples,
      actions: createElement(AnalysisConsumer)
    });
  }
  function render(renderer?: MapRenderer) {
    flushSync(() => root.render(createElement(StrictMode, null, createElement(Host, {renderer}))));
  }
  function find<ElementType extends HTMLElement = HTMLElement>(selector: string) {
    const element = host.querySelector<ElementType>(selector);
    if (!element) throw new Error('Missing workspace element ' + selector);
    return element;
  }
  function click(selector: string) {
    flushSync(() => find(selector).click());
  }
  function clickButton(label: string, container: HTMLElement = host) {
    const button = Array.from(container.querySelectorAll('button')).find(
      candidate => (candidate.getAttribute('aria-label') ?? candidate.textContent?.trim()) === label
    );
    if (!button) throw new Error('Missing workspace button ' + label);
    flushSync(() => button.click());
  }
  function changeValue(control: HTMLInputElement | HTMLSelectElement, value: string) {
    const isInput = control instanceof HTMLInputElement;
    const prototype = isInput ? HTMLInputElement.prototype : HTMLSelectElement.prototype;
    Object.getOwnPropertyDescriptor(prototype, 'value')!.set!.call(control, value);
    flushSync(() =>
      control.dispatchEvent(new Event(isInput ? 'input' : 'change', {bubbles: true}))
    );
  }
  const rendererStatus = () => find('[role="status"][aria-label="Map renderer"]');
  async function waitForDeck() {
    await vi.waitFor(
      () => {
        expect(find('.gis-viewport').dataset['renderer']).toBe('webgpu');
        expect(rendererStatus().textContent).toBe('WebGPU');
      },
      {timeout: 10000}
    );
    expect(device?.canvasContext?.htmlCanvas).toBe(find('.gis-deck-surface canvas'));
    return device!;
  }
  async function checkReport() {
    let mapImage = '';
    const draw = CanvasRenderingContext2D.prototype.drawImage;
    const report = vi.spyOn(CanvasRenderingContext2D.prototype, 'drawImage');
    report.mockImplementation(function (this: CanvasRenderingContext2D, image, ...dimensions) {
      if (this.canvas.matches('.gis-report-sheet') && image instanceof HTMLImageElement) {
        mapImage = image.src;
      }
      Reflect.apply(draw, this, [image, ...dimensions]);
    });
    try {
      clickButton('Export');
      clickButton('Create map report');
      await vi.waitFor(() => {
        expect(find<HTMLCanvasElement>('canvas.gis-report-sheet').width).toBe(1920);
        expect(mapImage).toMatch(/^data:image\/png/);
      });
      clickButton('Close map report');
      return mapImage;
    } finally {
      report.mockRestore();
    }
  }
  function downloadMap() {
    let mapImage = '';
    const download = vi.spyOn(HTMLAnchorElement.prototype, 'click');
    download.mockImplementation(function (this: HTMLAnchorElement) {
      expect(this.download).toBe('Map.png');
      mapImage = this.href;
    });
    try {
      clickButton('Export');
      clickButton('Map image · PNG');
      expect(mapImage).toMatch(/^data:image\/png/);
      return mapImage;
    } finally {
      download.mockRestore();
    }
  }
  return {
    host,
    find,
    click,
    clickButton,
    changeValue,
    render,
    unmount,
    rendererStatus,
    waitForDeck,
    checkReport,
    downloadMap,
    get workspace() {
      return workspace!;
    }
  };
}

async function checkBaseMapPixels(source: string, cssWidth: number) {
  const image = new Image();
  image.src = source;
  await image.decode();
  const canvas = document.createElement('canvas');
  canvas.width = image.width;
  canvas.height = image.height;
  const bitmap = canvas.getContext('2d')!;
  bitmap.drawImage(image, 0, 0);
  const middle = Math.floor(canvas.width / 2);
  const vertical = Math.floor(canvas.height / 2);
  const ratio = canvas.width / cssWidth;
  const pixel = (offset: number) =>
    Array.from(bitmap.getImageData(middle + Math.round(offset * ratio), vertical, 1, 1).data);
  const water = [219, 234, 242, 255];
  expect(pixel(0)).toEqual([255, 0, 0, 255]);
  expect(pixel(7)).toEqual(water);
  expect(pixel(20)).toEqual(water);
}

test('Strict Mode shares one Deck device with analysis consumers and WebGPU tools', async () => {
  const requestDevice = vi.spyOn(GPUAdapter.prototype, 'requestDevice');
  onTestFinished(() => requestDevice.mockRestore());
  const view = mountWorkspace();
  view.render();
  const device = await view.waitForDeck();
  const lease = await acquireSharedDevice();
  onTestFinished(lease.release);
  expect(lease.device).toBe(device);
  const allocations = requestDevice.mock.calls.length;
  expect(allocations).toBeLessThanOrEqual(1);

  const createBuffer = vi.spyOn(device, 'createBuffer');
  onTestFinished(() => createBuffer.mockRestore());
  for (const engine of ['WebGPU', 'CPU']) {
    view.clickButton('Processing toolbox');
    const toolbox = await vi.waitFor(() => view.find('.gis-lab'));
    await vi.waitFor(() => view.find('.gis-lab [data-tool="rank"]'));
    view.click('.gis-lab [data-tool="rank"]');
    view.changeValue(view.find<HTMLSelectElement>('.gis-lab select[aria-label="Engine"]'), engine);
    view.clickButton('Run tool', toolbox);
    await vi.waitFor(
      () => {
        expect(view.host.querySelector('.gis-lab')).toBeNull();
        expect(view.find('.gis-result-engine').textContent).toBe('Engine · ' + engine);
      },
      {timeout: 10000}
    );
    expect(requestDevice).toHaveBeenCalledTimes(allocations);
    if (engine === 'WebGPU') {
      expect(createBuffer).toHaveBeenCalledWith(expect.objectContaining({id: 'moran-column-0'}));
    }
    view.clickButton('Undo layer change');
  }

  await view.checkReport();
  view.unmount();
  expect(lease.signal?.aborted).toBe(true);
  expect(lease.signal?.reason.message).toMatch(/withdrawn/i);
  expect(device.isLost).toBe(false);
  lease.release();
  await vi.waitFor(() => expect(device.isLost).toBe(true), {timeout: 4000});
}, 45000);

test('switching to Canvas preserves navigation, selection and the draft sketch', async () => {
  const view = mountWorkspace();
  view.render('deck');
  const device = await view.waitForDeck();
  const lease = await acquireSharedDevice();
  onTestFinished(lease.release);
  flushSync(() => view.workspace.selectRow(1));
  view.clickButton('Map navigation');
  view.changeValue(view.find<HTMLInputElement>('[aria-label="Go to coordinates"]'), '1, 1, 7');
  view.clickButton('Go to location');
  view.clickButton('Draw line');
  for (const key of ['ArrowRight', 'ArrowRight', ' ']) {
    flushSync(() =>
      view
        .find('canvas[aria-label="Interactive map"]')
        .dispatchEvent(new KeyboardEvent('keydown', {key, bubbles: true}))
    );
  }
  expect(view.find('.gis-guidebar').textContent).toContain('1 vertex');
  expect(view.find('.gis-guide circle')).toBeTruthy();
  const mapWidth = () => view.find('.gis-viewport').clientWidth;
  const redraw = vi.spyOn(Deck.prototype, 'redraw');
  onTestFinished(() => redraw.mockRestore());
  await vi.waitFor(
    async () => {
      const image = view.downloadMap();
      expect(redraw).toHaveBeenCalledWith('Restore map highlights');
      await checkBaseMapPixels(image, mapWidth());
    },
    {timeout: 10000}
  );
  await checkBaseMapPixels(await view.checkReport(), mapWidth());

  view.render('canvas');
  expect(view.rendererStatus().textContent).toContain('Canvas was selected by the host');
  expect(view.find('.gis-viewport').dataset['renderer']).toBe('canvas');
  expect(view.host.querySelector('.gis-deck-surface')).toBeNull();
  expect(view.workspace.selected).toBe(1);
  expect(view.find('.gis-properties').textContent).toContain('Bay');
  expect(view.find('[aria-label="Draw line"]').getAttribute('aria-pressed')).toBe('true');
  expect(view.find('.gis-guidebar').textContent).toContain('1 vertex');
  expect(lease.signal?.reason.message).toMatch(/withdrawn/i);
  expect(device.isLost).toBe(false);

  view.clickButton('Map navigation');
  expect(view.find('.gis-navigation-center').textContent).toContain('Zoom 7.00');
  expect(view.find('.gis-navigation-center b').textContent).toBe('1.00000000, 1.00000000');
  view.clickButton('Close navigation');
  const canvas = view.find<HTMLCanvasElement>('canvas[aria-label="Interactive map"]');
  const capture = vi.spyOn(canvas, 'toDataURL').mockReturnValueOnce('');
  onTestFinished(() => capture.mockRestore());
  view.clickButton('Export');
  view.clickButton('Create map report');
  expect(view.find('.gis-viewport [role="alert"]').textContent).toContain(
    'The map image is unavailable.'
  );
  expect(view.host.querySelector('.gis-report')).toBeNull();
  await checkBaseMapPixels(view.downloadMap(), mapWidth());
  await checkBaseMapPixels(await view.checkReport(), mapWidth());
  view.unmount();
  lease.release();
  await vi.waitFor(() => expect(device.isLost).toBe(true), {timeout: 4000});
}, 30000);

test('Deck reports device loss and the workspace announces Canvas fallback', async () => {
  const view = mountWorkspace();
  view.render();
  const device = await view.waitForDeck();
  const status = view.rendererStatus();
  const lease = await acquireSharedDevice();
  onTestFinished(lease.release);
  const loss = device.lost;
  device.destroy();
  const {message} = await loss;
  await vi.waitFor(
    () => {
      expect(view.rendererStatus()).toBe(status);
      expect(status.textContent).toContain('Canvas');
      if (message) expect(status.textContent).toContain(message);
      else expect(status.textContent).toMatch(/device.*lost/i);
      expect(view.find('.gis-viewport').dataset['renderer']).toBe('canvas');
      expect(view.host.querySelector('.gis-deck-surface')).toBeNull();
    },
    {timeout: 10000}
  );
  expect(lease.signal?.aborted).toBe(true);
});

test('withdrawing a host loan aborts active leases and leaves the host device alive', async () => {
  const device = await luma.createDevice({type: 'webgpu', adapters: [webgpuAdapter]});
  onTestFinished(() => device.destroy());
  const withdrawOriginal = provideSharedDevice(device);
  onTestFinished(() => {
    provideSharedDevice(null);
  });
  const original = await acquireSharedDevice();
  onTestFinished(original.release);
  const withdrawReplacement = provideSharedDevice(device);
  const replacement = await acquireSharedDevice();
  onTestFinished(replacement.release);

  expect(original.signal?.reason.message).toMatch(/withdrawn/i);
  withdrawOriginal();
  expect(replacement.signal?.aborted).toBe(false);
  withdrawReplacement();
  expect(replacement.signal?.reason.message).toMatch(/withdrawn/i);
  expect(device.isLost).toBe(false);
});

test('switching to Canvas withdraws startup leases before Deck attaches', async () => {
  const createDevice = luma.createDevice.bind(luma);
  let finishStartup!: (device: Device) => void;
  const pending = new Promise<Device>(resolve => {
    finishStartup = resolve;
  });
  let waitingForDeck = false;
  const startup = vi.spyOn(luma, 'createDevice').mockImplementation(options => {
    if (options?.adapters?.includes(webgpuAdapter)) return createDevice(options);
    waitingForDeck = true;
    return pending;
  });
  onTestFinished(() => startup.mockRestore());
  const view = mountWorkspace();
  view.render('deck');
  await vi.waitFor(() => expect(waitingForDeck).toBe(true), {timeout: 10000});
  expect(view.rendererStatus().textContent).toBe('Starting WebGPU…');

  const lease = await acquireSharedDevice();
  onTestFinished(lease.release);
  try {
    view.render('canvas');
    expect(lease.signal?.aborted).toBe(true);
    expect(lease.signal?.reason.message).toMatch(/withdrawn/i);
    expect(lease.device.isLost).toBe(false);
    expect(view.find('.gis-viewport').dataset['renderer']).toBe('canvas');
  } finally {
    finishStartup(lease.device);
  }
  lease.release();
  await vi.waitFor(() => expect(lease.device.isLost).toBe(true), {timeout: 4000});
}, 30000);

test('explicit Deck selection retries a failed automatic startup', async () => {
  const device = await luma.createDevice({type: 'webgpu', adapters: [webgpuAdapter]});
  const withdraw = provideSharedDevice(device);
  const createContext = vi.spyOn(device, 'createCanvasContext').mockImplementationOnce(() => {
    throw new Error('Simulated Deck startup failure');
  });
  onTestFinished(() => {
    createContext.mockRestore();
    withdraw();
    device.destroy();
  });
  const view = mountWorkspace();
  view.render('auto');
  await vi.waitFor(
    () => expect(view.rendererStatus().textContent).toBe('Canvas · Simulated Deck startup failure'),
    {timeout: 10000}
  );
  expect(createContext).toHaveBeenCalledTimes(1);
  view.render('deck');
  expect(await view.waitForDeck()).toBe(device);
  view.unmount();
  expect(device.isLost).toBe(false);
}, 30000);

test('the workspace preserves a host loan and drops Deck when the host replaces it', async () => {
  const device = await luma.createDevice({type: 'webgpu', adapters: [webgpuAdapter]});
  onTestFinished(() => device.destroy());
  const withdrawHost = provideSharedDevice(device);
  onTestFinished(withdrawHost);
  const before = await acquireSharedDevice();
  onTestFinished(before.release);
  const view = mountWorkspace();
  view.render('deck');
  expect(await view.waitForDeck()).toBe(device);
  expect(before.signal?.aborted).toBe(false);
  const workspaceLease = await acquireSharedDevice();
  onTestFinished(workspaceLease.release);
  expect(workspaceLease.device).toBe(device);

  view.render('canvas');
  expect(workspaceLease.signal?.aborted).toBe(true);
  expect(before.signal?.aborted).toBe(false);
  const after = await acquireSharedDevice();
  onTestFinished(after.release);
  expect(after.device).toBe(device);
  expect(after.signal).toBe(before.signal);

  view.render('deck');
  expect(await view.waitForDeck()).toBe(device);
  const replacement = await luma.createDevice({type: 'webgpu', adapters: [webgpuAdapter]});
  onTestFinished(() => replacement.destroy());
  const withdrawReplacement = provideSharedDevice(replacement);
  onTestFinished(withdrawReplacement);
  await vi.waitFor(() => {
    expect(view.find('.gis-viewport').dataset['renderer']).toBe('canvas');
    expect(view.rendererStatus().textContent).toContain(
      'The host changed the shared WebGPU device.'
    );
  });
  expect(after.signal?.aborted).toBe(true);
  withdrawHost();
  const tool = await acquireSharedDevice();
  onTestFinished(tool.release);
  expect(tool.device).toBe(replacement);
  expect(tool.signal?.aborted).toBe(false);
  expect(device.isLost).toBe(false);
}, 30000);

test('the example counties stay unlabeled while basemap place labels remain available', async () => {
  const view = mountViewport('deck');
  const {default: counties} = await import(
    '../../../examples/deck/spatial-analysis-showcase/public/data/us-counties/counties.geojson?raw'
  );
  const {features} = JSON.parse(counties) as {features: MapFeature[]};
  expect(features).toHaveLength(3109);
  const labels = features.map(feature => String(feature.properties.name) + '\nPopulation');
  const updates: Partial<DeckMapViewportProps> = {
    initialBounds: [-126, 24, -65, 50],
    labels,
    layers: [{id: 'counties', features, fills: [], style: createMapStyle()}],
    context: {labels: [{name: 'County seat', point: [-96, 38]}]}
  };
  const setProps = vi.spyOn(Deck.prototype, 'setProps');
  const fillText = vi.spyOn(CanvasRenderingContext2D.prototype, 'fillText');
  onTestFinished(() => {
    setProps.mockRestore();
    fillText.mockRestore();
  });
  const layerIds = () =>
    setProps.mock.calls.flatMap(([{layers}]) =>
      (layers ?? []).flatMap(layer => (layer && 'id' in layer ? [layer.id] : []))
    );
  view.render(updates);
  expect(view.ref.current!.capture()).toMatch(/^data:image\/png/);
  expect(fillText.mock.calls.map(([text]) => text)).not.toContain('Population');
  await view.waitForRenderer();
  await vi.waitFor(() => expect(layerIds()).toContain('workspace-place-labels'));
  expect(layerIds()).not.toContain('workspace-feature-labels');

  setProps.mockClear();
  fillText.mockClear();
  view.render({...updates, basemap: 'None'});
  expect(view.ref.current!.capture()).toMatch(/^data:image\/png/);
  expect(fillText.mock.calls.map(([text]) => text)).not.toContain('Population');
  await vi.waitFor(() => expect(layerIds()).toContain('workspace-basemap-background'));
  expect(layerIds()).not.toContain('workspace-place-labels');
  expect(layerIds()).not.toContain('workspace-feature-labels');
}, 20000);

test.each([
  'canvas',
  'deck'
] as const)('%s rejects geographic crossings, collapse and closing edges over 180°', async renderer => {
  const view = mountViewport(renderer);
  view.render();
  await view.waitForRenderer();
  const pointerCapture = vi.spyOn(view.surface(), 'setPointerCapture').mockImplementation(() => {});
  onTestFinished(() => pointerCapture.mockRestore());
  const highLatitude: MapCamera = {longitude: 0, latitude: 60, zoom: 5};
  const geographicCrossing: Coordinate[] = [
    [160, 430],
    [480, 70],
    [320, 254],
    [320, 270]
  ];
  const transform = (camera: MapCamera) => getTransform(camera, {width: 640, height: 500});
  const wideView: MapCamera = {longitude: 0, latitude: 0, zoom: 1};
  const cases = [
    {camera: highLatitude, points: geographicCrossing, error: /edges must not cross/i},
    {
      camera: highLatitude,
      points: [-8, 0, 8].map(longitude =>
        transform(highLatitude).screen([longitude, 60 + longitude / 2])
      ),
      error: /needs area in longitude and latitude/i
    },
    {
      camera: wideView,
      points: (
        [
          [-120, 0],
          [0, 45],
          [120, 0]
        ] as Coordinate[]
      ).map(transform(wideView).screen),
      error: /180° of longitude/i
    }
  ];
  for (const tool of ['Draw polygon', 'Measure area']) {
    for (const {camera, points, error} of cases) {
      flushSync(() => view.ref.current!.setCamera(camera));
      view.chooseTool(tool);
      for (const point of points) {
        view.pointer('pointerdown', point);
        view.pointer('pointerup', point);
      }
      if (renderer === 'deck') expect(view.host.querySelector('.gis-guidebar strong')).toBeNull();
      view.key('Enter');
      expect(view.host.querySelector('[role="status"]')?.textContent).toMatch(error);
      expect(view.host.querySelector('.gis-guidebar strong')).toBeNull();
      expect(view.onDraw).not.toHaveBeenCalled();
    }
  }
}, 20000);

test('Deck refreshes painted and picked geometry after replacement and shrink', async () => {
  const view = mountViewport('deck');
  const features = parseMapFeatures('lon,lat,name\n50,0,Far\n0,0,Center').slice();
  const style = {...createMapStyle(), color: '#ff0000', opacity: 1, outline: false};
  const overlay = {id: 'counties', features, style, fills: []};
  const labels = ['Far', 'Center'];
  const redraw = vi.spyOn(Deck.prototype, 'redraw');
  onTestFinished(() => redraw.mockRestore());
  view.render({layers: [overlay], labels});
  await view.waitForRenderer();
  flushSync(() => view.ref.current!.setCamera({longitude: 0, latitude: 0, zoom: 5}));
  async function verifyPixel(expected: readonly number[]) {
    await vi.waitFor(
      async () => {
        redraw.mockClear();
        const source = view.ref.current!.capture();
        expect(redraw).toHaveBeenCalledWith('Workspace map capture');
        const image = new Image();
        image.src = source;
        await image.decode();
        const canvas = document.createElement('canvas');
        canvas.width = image.width;
        canvas.height = image.height;
        const drawing = canvas.getContext('2d')!;
        drawing.drawImage(image, 0, 0);
        expect(
          Array.from(drawing.getImageData(canvas.width / 2, canvas.height / 2, 1, 1).data)
        ).toEqual(expected);
      },
      {timeout: 10000}
    );
  }
  await verifyPixel([255, 0, 0, 255]);
  view.pointer('pointermove', [320, 250]);
  await vi.waitFor(() =>
    expect(view.host.querySelector('.gis-tooltip')?.textContent).toContain('Center')
  );
  view.key('Enter');
  await vi.waitFor(() => expect(view.onSelect).toHaveBeenLastCalledWith(1));

  const center = features[1];
  features[1] = {...features[0]};
  const published = {...overlay};
  const layers = [published];
  view.render({layers, labels});
  expect(view.host.querySelector('.gis-tooltip')).toBeNull();
  await verifyPixel([219, 234, 242, 255]);
  view.key('Enter');
  await vi.waitFor(() => expect(view.onSelect).toHaveBeenLastCalledWith(null));

  // Shrink even when a host republishes the same overlay object and array.
  features[0] = center;
  features.length = 1;
  view.render({layers, labels: ['Center']});
  await verifyPixel([255, 0, 0, 255]);
  view.key('Enter');
  await vi.waitFor(() => expect(view.onSelect).toHaveBeenLastCalledWith(0));
}, 45000);

test('both workspace CSV commands report the exporter budget refusal', () => {
  const features: MapFeature[] = Array.from({length: 200}, (_, row) => ({
    type: 'Feature',
    properties: {name: row === 199 ? 'Exclude' : 'Keep'},
    geometry: {type: 'Point', coordinates: [0, 0]}
  }));
  const view = mountWorkspace({name: 'Wide rows', features});
  view.render('canvas');
  // Apply a wide schema after mounting so the test exercises the export budget
  // without building two unnecessarily large columns per attribute.
  features[0].properties = {
    ...features[0].properties,
    ...Object.fromEntries(Array.from({length: 19998}, (_, column) => ['field' + column, '']))
  };
  flushSync(() => view.workspace.updateFilters({query: 'Keep'}));
  expect(view.workspace.rows).toHaveLength(199);
  const download = vi.spyOn(HTMLAnchorElement.prototype, 'click');
  onTestFinished(() => download.mockRestore());
  for (const command of ['Attributes and centers · CSV', 'All attributes and centers · CSV']) {
    view.clickButton('Export');
    view.clickButton(command);
    expect(view.host.querySelector('.gis-menu.gis-export')).toBeNull();
    expect(view.find('.gis-viewport [role="alert"]').textContent).toContain(
      'CSV export exceeds the 4,000,000 cell limit'
    );
  }
  expect(download).not.toHaveBeenCalled();
});

test('project replacement discards a pending sample and closes a stale report', async () => {
  let resolveSample!: (dataset: MapDataset) => void;
  const sample = {
    name: 'Delayed sample',
    description: '',
    load: vi.fn(
      () =>
        new Promise<MapDataset>(resolve => {
          resolveSample = resolve;
        })
    )
  };
  const view = mountWorkspace(SITES, [sample]);
  view.render('canvas');
  const alternate = saveMapLayers([{...view.workspace.current!, name: 'Alternate project'}]);
  flushSync(() => view.workspace.restoreLayers(alternate));
  const addLayer = vi.spyOn(view.workspace, 'addLayer');
  onTestFinished(() => addLayer.mockRestore());

  view.clickButton('Add data');
  view.clickButton(sample.name);
  expect(sample.load).toHaveBeenCalledTimes(1);
  expect(view.find('.gis-viewport .gis-notice[role="status"]').textContent).toContain(
    'Loading data'
  );
  view.clickButton('Undo layer change');
  resolveSample({...SITES, name: sample.name});
  await Promise.resolve();
  expect(addLayer).not.toHaveBeenCalled();
  expect(view.workspace.layers.map(layer => layer.name)).toEqual(['Sites']);

  view.clickButton('Export');
  view.clickButton('Create map report');
  expect(view.host.querySelector('.gis-report')).toBeTruthy();
  flushSync(() => view.workspace.restoreLayers(alternate));
  expect(view.host.querySelector('.gis-report')).toBeNull();
  expect(view.workspace.layers.map(layer => layer.name)).toEqual(['Alternate project']);
});
