// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {type Deck, log, OrthographicView} from '@deck.gl/core';
import {ScatterplotLayer} from '@deck.gl/layers';
import {Choropleth} from '@luma-contributors/react/cartography';
import {
  Analysis,
  AnalysisDeckGL,
  type AnalysisDeckGLProps,
  AnalysisFrames,
  defineGraphPipeline,
  useAnalysisDevice,
  useAnalysisFrame
} from '@luma-contributors/react/core';
import {Buffer, type Device, luma} from '@luma.gl/core/api';
import {webgpuAdapter} from '@luma.gl/core/webgpu';
import {GPUGraph, gpuUpload} from '@luma.gl/graph/api';
import {
  Component,
  createElement,
  createRef,
  Fragment,
  type ReactNode,
  StrictMode,
  Suspense,
  useLayoutEffect
} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, expectTypeOf, it, vi} from 'vitest';

const WAIT_FOR_DECK = {timeout: 10000};
const deckView = new OrthographicView({id: 'map'});
const viewState = {target: [0, 0, 0] as [number, number, number], zoom: 0};
const polygon = {
  count: 1,
  vertices: Float32Array.of(-20, -20, 20, -20, 20, 20, -20, 20),
  ringOffsets: Uint32Array.of(0, 4),
  polygonOffsets: Uint32Array.of(0, 1),
  featureOffsets: Uint32Array.of(0, 1),
  columns: {}
};

const valuesPipeline = defineGraphPipeline({
  compile(device) {
    const graph = new GPUGraph({id: 'deck-integration-values'});
    graph.add(gpuUpload, {output: 'values', format: 'float32', data: Float32Array.of(0.5)});
    return graph.compile(device, {outputs: {values: {type: 'vector', format: 'float32'}}});
  },
  inputs: () => ({})
});

function createHost() {
  const container = document.createElement('div');
  container.style.position = 'relative';
  document.body.append(container);
  const root = createRoot(container);
  return {
    container,
    render(content: ReactNode) {
      flushSync(() => root.render(createElement(StrictMode, null, content)));
    },
    destroy() {
      root.unmount();
      container.remove();
    }
  };
}

function ObserveDevice({observe}: {observe(device: Device | null): void}) {
  const device = useAnalysisDevice();
  useLayoutEffect(() => {
    observe(device);
  }, [device, observe]);
  return createElement('button', {type: 'button'}, 'Analysis controls');
}

async function createBorrowedDevice(home: HTMLElement, id: string, devices: Device[]) {
  const onResize = vi.fn();
  const device = await luma.createDevice({
    id,
    type: 'webgpu',
    adapters: [webgpuAdapter],
    createCanvasContext: {container: home, useDevicePixels: true},
    onResize
  });
  devices.push(device);
  const canvas = device.getDefaultCanvasContext().htmlCanvas;
  if (!canvas) throw new Error('Expected luma to create an HTML canvas');
  return {canvas, device, onResize};
}

it('renders and picks a public map under Strict Mode, preserving borrowed resources through replacement', async () => {
  expectTypeOf<AnalysisDeckGLProps>().not.toHaveProperty('_canvases');
  const host = createHost();
  const canvasHome = document.createElement('div');
  document.body.append(canvasHome);
  const devices: Device[] = [];
  let session: Awaited<ReturnType<typeof valuesPipeline.create>> | undefined;
  try {
    const first = await createBorrowedDevice(canvasHome, 'shared-id', devices);
    const sameId = await createBorrowedDevice(canvasHome, first.device.id, devices);
    const differentId = await createBorrowedDevice(canvasHome, 'different-id', devices);
    const originalSizing = {width: '250px', height: '50px', position: 'relative'};
    Object.assign(first.canvas.style, originalSizing);
    const followingSibling = document.createElement('span');
    first.canvas.after(followingSibling);
    const addListener = vi.spyOn(first.canvas, 'addEventListener');
    const removeListener = vi.spyOn(first.canvas, 'removeEventListener');

    session = await valuesPipeline.create(first.device, undefined);
    const result = await session.run(undefined);
    const resultBuffer = result.outputs.values.data[0].buffer;
    if (!(resultBuffer instanceof Buffer)) throw new Error('Expected a fixed WebGPU buffer');
    const values = resultBuffer;
    const releaseLayer = vi.fn();
    const retainAnalysis = vi.fn(() => {
      const release = result.retain();
      return () => {
        releaseLayer(values.destroyed);
        release();
      };
    });
    const setupEffect = vi.fn();
    const cleanupEffect = vi.fn();
    const effects = [
      {id: 'lifecycle', props: {}, setup: setupEffect, preRender() {}, cleanup: cleanupEffect}
    ];
    const onSelect = vi.fn();
    const observe = vi.fn();
    const initializedPixelRatio = vi.fn();
    const onDeviceInitialized = vi.fn((device: Device) => {
      initializedPixelRatio(device.getDefaultCanvasContext().props.useDevicePixels);
    });
    const onError = vi.fn();
    let currentDeck: Deck | null = null;
    const onDeckChange = vi.fn((deck: Deck | null) => {
      currentDeck = deck;
    });

    function renderMap({
      provided,
      deckDevice,
      selected,
      showLayer = false,
      useDevicePixels = false
    }: {
      provided?: Device;
      deckDevice?: Device;
      selected?: number;
      showLayer?: boolean;
      useDevicePixels?: boolean | number;
    }) {
      host.render(
        createElement(
          Analysis,
          {device: provided},
          createElement(ObserveDevice, {observe}),
          createElement(
            AnalysisDeckGL<OrthographicView>,
            {
              device: deckDevice,
              views: deckView,
              initialViewState: viewState,
              width: 64,
              height: 64,
              useDevicePixels,
              effects,
              onDeckChange,
              onDeviceInitialized,
              onError
            },
            showLayer
              ? createElement(Choropleth, {
                  id: 'values',
                  data: polygon,
                  selected,
                  onSelect,
                  domain: [0, 1],
                  values,
                  retainAnalysis
                })
              : null
          )
        )
      );
    }

    renderMap({provided: first.device, showLayer: true});
    const startupResize = vi.fn();
    first.device.props.onResize = startupResize;
    await vi.waitFor(() => {
      expect(onDeviceInitialized).toHaveBeenCalledExactlyOnceWith(first.device);
      expect(initializedPixelRatio).toHaveBeenCalledExactlyOnceWith(false);
      expect(observe).toHaveBeenLastCalledWith(first.device);
      // Strict Mode replays the layout effect. The first lease has retired and
      // the mounted layer must still hold exactly one live producer lease.
      expect(retainAnalysis).toHaveBeenCalledTimes(2);
      expect(releaseLayer).toHaveBeenCalledExactlyOnceWith(false);
      expect(setupEffect).toHaveBeenCalledOnce();
    }, WAIT_FOR_DECK);
    const firstDeck = onDeckChange.mock.lastCall?.[0];
    if (!firstDeck) throw new Error('Deck did not mount');
    expect(firstDeck.getCanvasContext()?.device).toBe(first.device);
    expect(firstDeck.getCanvas()).toBe(first.canvas);
    expect([...host.container.querySelectorAll('canvas')]).toEqual([first.canvas]);
    await vi.waitFor(async () => {
      expect((await firstDeck.pickObjectAsync({x: 32, y: 32}))?.layer?.id).toBe('values-analysis');
    }, WAIT_FOR_DECK);

    session.destroy();
    expect(values.destroyed).toBe(false);

    renderMap({selected: 0, showLayer: true});
    await vi.waitFor(() => {
      expect(firstDeck.props.layers).toEqual(
        expect.arrayContaining([
          expect.objectContaining({
            id: 'values-selected'
          })
        ])
      );
      expect(observe).toHaveBeenLastCalledWith(first.device);
    }, WAIT_FOR_DECK);
    renderMap({provided: first.device, deckDevice: first.device, selected: 0, showLayer: true});
    expect(currentDeck).toBe(firstDeck);
    expect(onDeviceInitialized).toHaveBeenCalledOnce();
    expect(retainAnalysis).toHaveBeenCalledTimes(2);
    expect(releaseLayer).toHaveBeenCalledExactlyOnceWith(false);

    renderMap({provided: sameId.device, useDevicePixels: 1.5});
    await vi.waitFor(() => {
      expect(observe).toHaveBeenLastCalledWith(sameId.device);
      expect(onDeviceInitialized).toHaveBeenLastCalledWith(sameId.device);
      expect(initializedPixelRatio).toHaveBeenLastCalledWith(1.5);
      expect(currentDeck?.getCanvas()).toBe(sameId.canvas);
    }, WAIT_FOR_DECK);
    expect(currentDeck).not.toBe(firstDeck);
    expect(releaseLayer.mock.calls).toEqual([[false], [false]]);
    expect(values.destroyed).toBe(true);
    expect(cleanupEffect).toHaveBeenCalledOnce();
    expect(first.canvas.parentNode).toBe(canvasHome);
    expect(first.canvas.nextSibling).toBe(followingSibling);
    expect(first.canvas.style).toMatchObject(originalSizing);
    expect(first.device.isLost).toBe(false);
    expect(first.device.props.onResize).toBe(startupResize);
    for (const eventType of ['mousemove', 'mouseleave']) {
      const added = addListener.mock.calls.filter(([type]) => type === eventType);
      expect(added.length).toBeGreaterThan(0);
      for (const [, listener] of added) {
        expect(
          removeListener.mock.calls.some(
            ([type, removed]) => type === eventType && removed === listener
          )
        ).toBe(true);
      }
    }

    const secondDeck = currentDeck;
    sameId.canvas.style.setProperty('width', '71px', 'important');
    const activeResizeReplacement = vi.fn();
    sameId.device.props.onResize = activeResizeReplacement;
    renderMap({deckDevice: differentId.device});
    await vi.waitFor(() => {
      expect(observe).toHaveBeenLastCalledWith(differentId.device);
      expect(onDeviceInitialized).toHaveBeenLastCalledWith(differentId.device);
      expect(currentDeck?.getCanvas()).toBe(differentId.canvas);
    }, WAIT_FOR_DECK);
    expect(currentDeck).not.toBe(secondDeck);
    expect(cleanupEffect).toHaveBeenCalledTimes(2);
    expect(sameId.canvas.parentNode).toBe(canvasHome);
    expect(sameId.canvas.style.width).toBe('71px');
    expect(sameId.canvas.style.getPropertyPriority('width')).toBe('important');
    expect(sameId.device.isLost).toBe(false);
    expect(sameId.device.props.onResize).toBe(activeResizeReplacement);

    host.render(createElement(Analysis, null, createElement(ObserveDevice, {observe})));
    await vi.waitFor(() => expect(observe).toHaveBeenLastCalledWith(null), WAIT_FOR_DECK);
    expect(currentDeck).toBeNull();
    expect(cleanupEffect).toHaveBeenCalledTimes(3);
    expect(differentId.canvas.parentNode).toBe(canvasHome);
    expect(differentId.device.props.onResize).toBe(differentId.onResize);
    expect(onError).not.toHaveBeenCalled();
  } finally {
    host.destroy();
    session?.destroy();
    devices.forEach(device => device.destroy());
    canvasHome.remove();
    vi.restoreAllMocks();
  }
}, 60000);

it.each([
  'replace',
  'unmount'
] as const)('leases a result from the host commit through a suspended Deck handoff and %s', async action => {
  const host = createHost();
  const canvasHome = document.createElement('div');
  document.body.append(canvasHome);
  const devices: Device[] = [];
  let resolve = () => {};
  const promise = new Promise<void>(complete => {
    resolve = complete;
  });
  let ready = false;
  let session: Awaited<ReturnType<typeof valuesPipeline.create>> | undefined;
  try {
    const {device} = await createBorrowedDevice(canvasHome, 'delayed-renderer', devices);
    session = await valuesPipeline.create(device, undefined);
    const result = await session.run(undefined);
    const resultBuffer = result.outputs.values.data[0].buffer;
    if (!(resultBuffer instanceof Buffer)) throw new Error('Expected a fixed WebGPU buffer');
    const values = resultBuffer;
    const attached = vi.fn();
    const onError = vi.fn();
    const onSelect = vi.fn();
    const hostReleased = vi.fn();
    const retainInHost = vi.fn(() => {
      const release = result.retain();
      return () => {
        hostReleased();
        release();
      };
    });
    const renderAttempt = vi.fn();
    const onLayerCommit = vi.fn();
    let deck: Deck | null = null;
    const onDeckChange = (next: Deck | null) => {
      deck = next;
    };

    function DelayedMap() {
      useLayoutEffect(() => {
        onLayerCommit();
      }, []);
      renderAttempt();
      if (!ready) throw promise;
      return createElement(Choropleth, {
        id: 'delayed-values',
        data: polygon,
        onSelect,
        domain: [0, 1],
        values,
        retainAnalysis: result.retain
      });
    }

    function render(showMap: boolean) {
      host.render(
        createElement(
          Analysis,
          {device},
          createElement(
            AnalysisDeckGL<OrthographicView>,
            {
              views: deckView,
              initialViewState: viewState,
              width: 64,
              height: 64,
              useDevicePixels: false,
              onDeviceInitialized: attached,
              onDeckChange,
              onError,
              retainAnalysis: showMap ? retainInHost : undefined
            },
            showMap ? createElement(Suspense, {fallback: null}, createElement(DelayedMap)) : null
          )
        )
      );
    }

    render(false);
    await vi.waitFor(() => expect(attached).toHaveBeenCalledExactlyOnceWith(device), WAIT_FOR_DECK);
    render(true);
    expect(retainInHost).toHaveBeenCalledOnce();
    session.destroy();

    await vi.waitFor(() => expect(renderAttempt).toHaveBeenCalled(), WAIT_FOR_DECK);
    expect(onLayerCommit).not.toHaveBeenCalled();
    expect(values.destroyed).toBe(false);
    expect(hostReleased).not.toHaveBeenCalled();
    if (action === 'replace') {
      ready = true;
      resolve();
      await vi.waitFor(async () => {
        expect((await deck?.pickObjectAsync({x: 32, y: 32}))?.layer?.id).toBe(
          'delayed-values-analysis'
        );
      }, WAIT_FOR_DECK);
      expect(onLayerCommit).toHaveBeenCalled();
      render(false);
    } else {
      host.render(null);
    }
    await vi.waitFor(() => expect(values.destroyed).toBe(true), WAIT_FOR_DECK);
    expect(hostReleased).toHaveBeenCalledOnce();
    expect(onError).not.toHaveBeenCalled();
  } finally {
    resolve();
    host.destroy();
    session?.destroy();
    await Promise.resolve();
    devices.forEach(device => device.destroy());
    canvasHome.remove();
  }
}, 60000);

it.each([
  'restore',
  'preserve override'
] as const)('keeps React ownership and handles borrowed canvas settings on teardown (%s)', async mode => {
  const host = createHost();
  host.container.style.setProperty('cursor', 'wait', 'important');
  const canvasRef = createRef<HTMLCanvasElement>();
  const attached = vi.fn();
  const onDeckChange = vi.fn<(deck: Deck | null) => void>();
  const getCursor = () => 'crosshair';
  const canvasStyle = {
    cssText: '--map-hint: ready',
    opacity: '0.4',
    pointerEvents: 'none',
    margin: '3px'
  };
  let device: Device | undefined;
  function renderMap(device?: Device, pickingRadius = 0, style = canvasStyle) {
    host.render(
      createElement(
        Fragment,
        null,
        createElement('canvas', {ref: canvasRef}),
        device &&
          createElement(
            Analysis,
            {device},
            createElement(AnalysisDeckGL, {
              width: 64,
              height: 64,
              useDevicePixels: 1.5,
              style,
              pickingRadius,
              getCursor,
              onDeckChange,
              onDeviceInitialized: attached
            })
          )
      )
    );
  }
  try {
    renderMap();
    const canvas = canvasRef.current;
    if (!canvas) throw new Error('React did not mount the canvas');
    canvas.style.setProperty('width', '250px', 'important');
    canvas.style.height = '50px';
    canvas.style.position = 'relative';
    canvas.style.setProperty('opacity', '0.8', 'important');
    canvas.style.setProperty('pointer-events', 'auto', 'important');
    canvas.style.setProperty('margin-left', '7px', 'important');
    canvas.style.setProperty('--map-hint', 'ambient');
    canvas.style.backgroundColor = 'red';
    device = await luma.createDevice({
      type: 'webgpu',
      adapters: [webgpuAdapter],
      createCanvasContext: {canvas, useDevicePixels: 1.25}
    });
    const context = device.getDefaultCanvasContext();
    renderMap(device);
    await vi.waitFor(() => expect(attached).toHaveBeenCalledExactlyOnceWith(device), WAIT_FOR_DECK);
    const parentBeforeUnmount = canvas.parentNode;
    expect(canvas.style).toMatchObject({
      width: '64px',
      height: '64px',
      position: 'absolute',
      opacity: '0.4',
      pointerEvents: 'none',
      marginLeft: '3px',
      backgroundColor: 'red'
    });
    expect(canvas.style.getPropertyValue('--map-hint').trim()).toBe('ready');
    expect(context.props.useDevicePixels).toBe(1.5);
    await vi.waitFor(() => expect(host.container.style.cursor).toBe('crosshair'), WAIT_FOR_DECK);

    if (mode === 'preserve override') {
      canvas.style.setProperty('width', '72px', 'important');
      canvas.style.setProperty('opacity', '0.6', 'important');
      canvas.style.setProperty('margin-left', '12px', 'important');
      context.setProps({useDevicePixels: 2});
      renderMap(device, 3, {...canvasStyle, pointerEvents: 'auto'});
      expect(onDeckChange.mock.lastCall?.[0]?.props.pickingRadius).toBe(3);
      expect(canvas.style.width).toBe('72px');
      expect(canvas.style.opacity).toBe('0.6');
      expect(canvas.style.marginLeft).toBe('12px');
      expect(canvas.style.pointerEvents).toBe('auto');
      expect(context.props.useDevicePixels).toBe(2);
      host.container.style.setProperty('cursor', 'progress', 'important');
      await vi.waitFor(() => expect(host.container.style.cursor).toBe('crosshair'), WAIT_FOR_DECK);
    }

    expect(() => host.render(null)).not.toThrow();
    expect(parentBeforeUnmount).toBe(host.container);
    expect(canvasRef.current).toBeNull();
    expect(canvas.isConnected).toBe(false);
    expect(canvas.style).toMatchObject({
      height: '50px',
      position: 'relative',
      pointerEvents: 'auto',
      marginTop: '',
      backgroundColor: 'red'
    });
    expect(canvas.style.getPropertyValue('--map-hint').trim()).toBe('ambient');
    expect(canvas.style.width).toBe(mode === 'restore' ? '250px' : '72px');
    expect(canvas.style.getPropertyPriority('width')).toBe('important');
    expect(canvas.style.opacity).toBe(mode === 'restore' ? '0.8' : '0.6');
    expect(canvas.style.getPropertyPriority('opacity')).toBe('important');
    expect(canvas.style.getPropertyPriority('pointer-events')).toBe('important');
    expect(canvas.style.marginLeft).toBe(mode === 'restore' ? '7px' : '12px');
    expect(canvas.style.getPropertyPriority('margin-left')).toBe('important');
    expect(context.props.useDevicePixels).toBe(mode === 'restore' ? 1.25 : 2);
    expect(host.container.style.cursor).toBe(mode === 'restore' ? 'wait' : 'progress');
    expect(host.container.style.getPropertyPriority('cursor')).toBe('important');
  } finally {
    host.destroy();
    device?.destroy();
  }
}, 60000);

class FailingLayer extends ScatterplotLayer {
  override initializeState(): void {
    super.initializeState();
    throw new Error('integration layer failure');
  }
}

function FailingFrame({nextFrame}: {nextFrame: () => void}) {
  useAnalysisFrame(() => {
    throw new Error('integration frame failure');
  });
  useAnalysisFrame(() => {
    throw Object.defineProperty(new Error(), 'message', {
      get() {
        throw new Error('message getter');
      }
    });
  });
  useAnalysisFrame(() => {
    throw Object.defineProperty(new Error('integration frame cause'), 'cause', {
      get() {
        throw new Error('cause getter');
      }
    });
  });
  useAnalysisFrame(() => {
    nextFrame();
  });
  return null;
}

it('logs recoverable layer and frame errors and preserves a Deck-created root when its device becomes explicit', async () => {
  const host = createHost();
  const observe = vi.fn();
  const onDeviceInitialized = vi.fn();
  const nextFrame = vi.fn();
  const report = vi.spyOn(log, 'error');
  const onError = vi.fn();
  let currentDeck: Deck | null = null;
  const onDeckChange = (deck: Deck | null) => {
    currentDeck = deck;
  };
  const failingLayer = new FailingLayer({id: 'logged', data: [], visible: false});
  const silentLayer = new FailingLayer({id: 'silent', data: [], visible: false});
  const reportedLayer = new FailingLayer({id: 'reported', data: [], visible: false});

  function renderMap(
    layer: FailingLayer,
    errorHandler?: AnalysisDeckGLProps['onError'],
    device?: Device
  ) {
    host.render(
      createElement(
        Analysis,
        {device},
        createElement(ObserveDevice, {observe}),
        createElement(
          AnalysisDeckGL<OrthographicView>,
          {
            views: deckView,
            initialViewState: viewState,
            width: 64,
            height: 64,
            animate: true,
            layers: [layer],
            onDeckChange,
            onDeviceInitialized,
            onError: errorHandler
          },
          createElement(AnalysisFrames, null, createElement(FailingFrame, {nextFrame}))
        )
      )
    );
  }
  try {
    renderMap(failingLayer);
    await vi.waitFor(() => {
      expect(report).toHaveBeenCalledWith(
        expect.stringContaining('integration layer failure'),
        expect.anything()
      );
      expect(report).toHaveBeenCalledWith('integration frame failure', undefined);
      expect(report).toHaveBeenCalledWith('AnalysisDeckGL could not describe an error.', undefined);
      expect(report).toHaveBeenCalledWith('integration frame cause', undefined);
      expect(nextFrame.mock.calls.length).toBeGreaterThan(1);
    }, WAIT_FOR_DECK);
    expect(host.container.querySelector('button')?.textContent).toBe('Analysis controls');
    const firstDeck = currentDeck;
    const device = onDeviceInitialized.mock.calls[0][0] as Device;
    expect(observe).toHaveBeenLastCalledWith(device);
    report.mockClear();

    renderMap(silentLayer, null, device);
    await vi.waitFor(() => expect(silentLayer.context).toBeDefined(), WAIT_FOR_DECK);
    expect(report).not.toHaveBeenCalledWith(
      expect.stringContaining('integration layer failure'),
      expect.anything()
    );
    expect(currentDeck).toBe(firstDeck);

    renderMap(reportedLayer, onError);
    await vi.waitFor(() => {
      expect(onError).toHaveBeenCalledWith(
        expect.objectContaining({
          message: expect.stringContaining('integration layer failure')
        }),
        reportedLayer
      );
      expect(observe).toHaveBeenLastCalledWith(device);
    }, WAIT_FOR_DECK);
    expect(currentDeck).toBe(firstDeck);
    expect(onDeviceInitialized).toHaveBeenCalledOnce();
  } finally {
    host.destroy();
    report.mockRestore();
  }
}, 60000);

class CatchError extends Component<{children?: ReactNode}, {error: Error | null}> {
  override state: {error: Error | null} = {error: null};
  static getDerivedStateFromError(error: Error) {
    return {error};
  }
  override render() {
    const {error} = this.state;
    return error ? createElement('p', {role: 'alert'}, error.message) : this.props.children;
  }
}

it('reports fatal device initialization and rejects incompatible borrowed canvases at the bridge', async () => {
  const host = createHost();
  const canvasHome = document.createElement('div');
  document.body.append(canvasHome);
  const devices: Device[] = [];
  const reportCaughtError = vi.spyOn(console, 'error').mockImplementation(() => {});
  try {
    const computeOnly = await luma.createDevice({type: 'webgpu', adapters: [webgpuAdapter]});
    devices.push(computeOnly);
    const borrowed = await createBorrowedDevice(canvasHome, 'validation', devices);
    host.render(
      createElement(
        CatchError,
        {key: 'compute'},
        createElement(Analysis, {device: computeOnly}, createElement(AnalysisDeckGL))
      )
    );
    expect(host.container.querySelector('[role=alert]')?.textContent).toContain(
      'default HTML canvas context'
    );

    host.render(
      createElement(
        CatchError,
        {key: 'canvas'},
        createElement(
          Analysis,
          {device: borrowed.device},
          createElement(AnalysisDeckGL, {canvas: document.createElement('canvas')})
        )
      )
    );
    expect(host.container.querySelector('[role=alert]')?.textContent).toContain(
      'must be the device’s default canvas'
    );

    host.render(
      createElement(
        CatchError,
        {key: 'parent'},
        createElement(
          Analysis,
          {device: borrowed.device},
          createElement(AnalysisDeckGL, {canvas: borrowed.canvas, parent: host.container})
        )
      )
    );
    expect(host.container.querySelector('[role=alert]')?.textContent).toContain(
      'parent must contain the device’s default canvas'
    );

    vi.spyOn(webgpuAdapter, 'create').mockRejectedValue(new Error('WebGPU initialization failed'));
    host.render(
      createElement(
        CatchError,
        {key: 'startup'},
        createElement(Analysis, null, createElement(AnalysisDeckGL))
      )
    );
    await vi.waitFor(
      () =>
        expect(host.container.querySelector('[role=alert]')?.textContent).toContain(
          'WebGPU initialization failed'
        ),
      WAIT_FOR_DECK
    );
  } finally {
    host.destroy();
    reportCaughtError.mockRestore();
    vi.restoreAllMocks();
    devices.forEach(device => device.destroy());
    canvasHome.remove();
  }
}, 60000);
