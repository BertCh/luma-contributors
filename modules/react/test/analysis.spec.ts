// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {webgpuAdapter} from '@luma.gl/core/webgpu';
import {Activity, createElement, StrictMode, useEffect, useLayoutEffect} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, it, vi} from 'vitest';
import {
  Analysis,
  AnalysisPipeline,
  useAnalysisDevice,
  useAttachDevice,
  useOptionalAnalysisContext,
  usePipeline
} from '../src/core/analysis';
import {composePipeline} from '../src/core/composition';
import {AnalysisDeckGL} from '../src/core/deck';
import {definePipeline} from '../src/core/pipeline';

it('distinguishes a missing Analysis provider from one waiting for a device', () => {
  const container = document.createElement('div');
  const root = createRoot(container);
  const device = {id: 'explicit'} as Device;

  function ContextState() {
    const context = useOptionalAnalysisContext();
    return context ? (context.runtime?.device.id ?? 'waiting') : 'outside';
  }

  function draw(withProvider: boolean, providedDevice?: Device) {
    const consumer = createElement(ContextState);
    flushSync(() =>
      root.render(
        withProvider ? createElement(Analysis, {device: providedDevice}, consumer) : consumer
      )
    );
  }

  try {
    draw(false);
    expect(container.textContent).toBe('outside');
    draw(true);
    expect(container.textContent).toBe('waiting');
    draw(true, device);
    expect(container.textContent).toBe('explicit');
  } finally {
    root.unmount();
  }
});

it('keeps a manual composition alive when its attached device becomes explicit', async () => {
  const container = document.createElement('div');
  const root = createRoot(container);
  const device = {id: 'attached'} as Device;
  const destroy = vi.fn();
  const run = vi.fn((value: number) => value * 2);
  const create = vi.fn(() => ({run, destroy}));
  const pipeline = composePipeline<void, number>()
    .stage('double', definePipeline<void, number, number>({create}), {
      setup: () => undefined,
      input: value => value
    })
    .select(({double}) => double + 1);

  function Result({enabled}: {enabled: boolean}) {
    const attach = useAttachDevice();
    useLayoutEffect(() => {
      attach(device);
      return () => attach(null);
    }, [attach]);
    const state = usePipeline(pipeline, undefined, 3, {enabled, mode: 'manual'});
    return createElement('button', {onClick: state.run}, state.result ?? state.status);
  }
  function draw(explicit: boolean, enabled: boolean) {
    flushSync(() =>
      root.render(
        createElement(
          Analysis,
          {device: explicit ? device : undefined},
          createElement(Result, {enabled})
        )
      )
    );
  }
  try {
    draw(false, true);
    expect(container.textContent).toBe('idle');
    expect(create).not.toHaveBeenCalled();
    container.querySelector('button')!.click();
    await vi.waitFor(() => expect(container.textContent).toBe('7'));
    draw(true, true);
    expect(container.textContent).toBe('7');
    draw(false, true);
    expect(container.textContent).toBe('7');
    draw(false, false);
    expect(container.textContent).toBe('idle');
    await vi.waitFor(() => expect(destroy).toHaveBeenCalledOnce());
    expect(create).toHaveBeenCalledOnce();
    expect(run).toHaveBeenCalledOnce();
  } finally {
    root.unmount();
  }
});

it('Strict Mode sharing survives input changes and releases sessions on device replacement', async () => {
  const container = document.createElement('div');
  const root = createRoot(container);
  const first = {id: 'first'} as Device;
  const second = {id: 'second'} as Device;
  const destroy = vi.fn();
  const run = vi.fn((input: string) => input);
  const create = vi.fn(() => ({run, destroy}));
  const pipeline = definePipeline<void, string, string>({create});

  function Result({column}: {column: string}) {
    const device = useAnalysisDevice();
    const {status, result} = usePipeline(pipeline, undefined, column);
    return [device?.id, result ?? status].join('-');
  }

  function draw(device: Device | null, column: string) {
    flushSync(() =>
      root.render(
        createElement(
          StrictMode,
          null,
          createElement(
            Analysis,
            {device},
            createElement(Result, {column}),
            createElement(AnalysisPipeline<void, string, string>, {
              pipeline,
              setup: undefined,
              input: column,
              children: ({result, status}) => [device?.id, result ?? status].join('-')
            })
          )
        )
      )
    );
  }

  try {
    draw(first, 'income');
    await vi.waitFor(() => expect(container.textContent).toBe('first-incomefirst-income'));
    draw(first, 'density');
    await vi.waitFor(() => expect(container.textContent).toBe('first-densityfirst-density'));
    expect(create).toHaveBeenCalledOnce();
    expect(run).toHaveBeenCalledTimes(2);
    expect(destroy).not.toHaveBeenCalled();

    draw(second, 'density');
    await vi.waitFor(() => expect(container.textContent).toBe('second-densitysecond-density'));
    expect(create).toHaveBeenCalledTimes(2);
    expect(destroy).toHaveBeenCalledOnce();
    draw(null, 'income');
    expect(container.textContent).toBe('-idle-idle');
  } finally {
    root.unmount();
  }
  await vi.waitFor(() => expect(destroy).toHaveBeenCalledTimes(2));
});

it('keeps the manual run effect stable for fresh wrappers with equal logical keys', async () => {
  const container = document.createElement('div');
  const root = createRoot(container);
  const device = {} as Device;
  const effects = vi.fn();
  const run = vi.fn(({gain}: {gain: number}) => gain);
  const create = vi.fn(() => ({run, destroy: vi.fn()}));
  const pipeline = definePipeline<{geometry: object}, {gain: number}, number>({
    setupKey: ({geometry}) => [geometry],
    inputKey: ({gain}) => [gain],
    create
  });
  const geometry = {};

  function Result({label}: {label: string}) {
    const state = usePipeline(pipeline, {geometry}, {gain: 2}, {mode: 'manual'});
    const refresh = state.run;
    useEffect(() => {
      effects(refresh);
      if (effects.mock.calls.length === 1) refresh();
    }, [refresh]);
    return createElement('button', {onClick: refresh}, `${label}:${state.result ?? state.status}`);
  }

  function draw(label: string) {
    flushSync(() => root.render(createElement(Analysis, {device}, createElement(Result, {label}))));
  }

  try {
    draw('first');
    await vi.waitFor(() => expect(container.textContent).toBe('first:2'));
    const originalInput = run.mock.calls[0]?.[0];
    draw('second');
    expect(container.textContent).toBe('second:2');
    expect(effects).toHaveBeenCalledOnce();
    container.querySelector('button')?.click();
    await vi.waitFor(() => expect(run).toHaveBeenCalledTimes(2));
    expect(run.mock.calls[1]?.[0]).not.toBe(originalInput);
    expect(create).toHaveBeenCalledOnce();
    expect(effects).toHaveBeenCalledOnce();
  } finally {
    root.unmount();
  }
});

it('mounts a manual pipeline with an inline default-identity input without starting work', () => {
  const container = document.createElement('div');
  const root = createRoot(container);
  const device = {} as Device;
  const create = vi.fn(() => ({run: ({id}: {id: number}) => id, destroy: vi.fn()}));
  const pipeline = definePipeline<void, {id: number}, number>({create});

  function Result({label}: {label: string}) {
    const {status} = usePipeline(pipeline, undefined, {id: 7}, {mode: 'manual'});
    return `${label}:${status}`;
  }

  function draw(label: string) {
    flushSync(() => root.render(createElement(Analysis, {device}, createElement(Result, {label}))));
  }

  try {
    draw('first');
    expect(container.textContent).toBe('first:idle');
    draw('second');
    expect(container.textContent).toBe('second:idle');
    expect(create).not.toHaveBeenCalled();
  } finally {
    root.unmount();
  }
});

it('runs a pre-subscription layout request and recomputes a stable input object’s key on render', async () => {
  const container = document.createElement('div');
  const root = createRoot(container);
  const device = {} as Device;
  const input = {gain: 2};
  const run = vi.fn((value: typeof input) => value.gain);
  const pipeline = definePipeline<void, typeof input, number>({
    inputKey: ({gain}) => [gain],
    create: () => ({run, destroy: vi.fn()})
  });

  function Result() {
    const {result, run, status} = usePipeline(pipeline, undefined, input, {mode: 'manual'});
    useLayoutEffect(() => run(), [run]);
    return result ?? status;
  }

  function draw() {
    flushSync(() => root.render(createElement(Analysis, {device}, createElement(Result))));
  }

  try {
    draw();
    await vi.waitFor(() => expect(container.textContent).toBe('2'));
    input.gain = 9;
    draw();
    await vi.waitFor(() => expect(container.textContent).toBe('9'));
    expect(run).toHaveBeenCalledTimes(2);
  } finally {
    root.unmount();
  }
});

it('accepts a descendant layout refresh when React Activity reconnects a manual observer', async () => {
  const container = document.createElement('div');
  const root = createRoot(container);
  const device = {} as Device;
  const run = vi.fn((value: number) => value);
  const destroy = vi.fn();
  const layout = vi.fn();
  const pipeline = definePipeline<void, number, number>({create: () => ({run, destroy})});

  function Refresh({request}: {request: () => void}) {
    useLayoutEffect(() => {
      layout(request);
      request();
    }, [request]);
    return null;
  }

  function Result() {
    const state = usePipeline(pipeline, undefined, 7, {mode: 'manual'});
    return createElement(
      'span',
      null,
      state.result ?? state.status,
      createElement(Refresh, {
        request: state.run
      })
    );
  }

  function draw(mode: 'visible' | 'hidden') {
    flushSync(() =>
      root.render(
        createElement(
          Analysis,
          {device},
          createElement(Activity, {mode, children: createElement(Result)})
        )
      )
    );
  }

  try {
    draw('visible');
    await vi.waitFor(() => expect(container.textContent).toBe('7'));
    draw('hidden');
    await vi.waitFor(() => expect(destroy).toHaveBeenCalledOnce());
    draw('visible');
    await vi.waitFor(() => {
      expect(container.textContent).toBe('7');
      expect(run).toHaveBeenCalledTimes(2);
    });
    expect(layout).toHaveBeenCalledTimes(2);
    expect(layout.mock.calls[1]?.[0]).toBe(layout.mock.calls[0]?.[0]);
  } finally {
    root.unmount();
  }
});

it('ignores a removed observer callback invoked from a sibling layout effect', async () => {
  const container = document.createElement('div');
  const root = createRoot(container);
  const device = {} as Device;
  const run = vi.fn((value: number) => value);
  const pipeline = definePipeline<void, number, number>({
    create: () => ({run, destroy: vi.fn()})
  });
  let retiredRun: (() => void) | undefined;

  function Removed() {
    const state = usePipeline(pipeline, undefined, 7, {mode: 'manual'});
    useLayoutEffect(() => {
      retiredRun = state.run;
    }, [state.run]);
    return null;
  }

  function Survivor({invokeRetired}: {invokeRetired: boolean}) {
    const state = usePipeline(pipeline, undefined, 7, {mode: 'manual'});
    useLayoutEffect(() => {
      if (invokeRetired) retiredRun?.();
    }, [invokeRetired]);
    return createElement('button', {onClick: state.run}, state.result ?? state.status);
  }

  function draw(includeRemoved: boolean) {
    flushSync(() =>
      root.render(
        createElement(
          Analysis,
          {device},
          includeRemoved && createElement(Removed),
          createElement(Survivor, {invokeRetired: !includeRemoved})
        )
      )
    );
  }

  try {
    draw(true);
    expect(retiredRun).toBeTypeOf('function');
    draw(false);
    await new Promise<void>(resolve => setTimeout(resolve, 0));
    expect(container.textContent).toBe('idle');
    expect(run).not.toHaveBeenCalled();
    container.querySelector('button')?.click();
    await vi.waitFor(() => expect(container.textContent).toBe('7'));
    expect(run).toHaveBeenCalledOnce();
  } finally {
    root.unmount();
  }
});

it.each([
  false,
  true
])('falls back to an initially explicit Deck device with a matching bridge prop=%s', async explicitBridge => {
  const container = document.createElement('div');
  const parent = document.createElement('div');
  const canvas = document.createElement('canvas');
  parent.appendChild(canvas);
  document.body.append(container, parent);
  const root = createRoot(container);
  const initialized = vi.fn();
  const onError = vi.fn();
  const device = await webgpuAdapter.create({createCanvasContext: {canvas}});
  const run = vi.fn((value: number) => value);
  const destroy = vi.fn();
  const pipeline = definePipeline<void, number, number>({
    create: () => ({run, destroy})
  });

  function Result() {
    const current = useAnalysisDevice();
    const state = usePipeline(pipeline, undefined, 7);
    return current === device ? (state.result ?? state.status) : 'detached';
  }

  function draw(explicitProvider: boolean, showDeck = true) {
    flushSync(() =>
      root.render(
        createElement(
          Analysis,
          {device: explicitProvider ? device : undefined},
          createElement(Result),
          showDeck &&
            createElement(AnalysisDeckGL, {
              canvas,
              parent,
              device: explicitBridge ? device : undefined,
              onDeviceInitialized: initialized,
              onError
            })
        )
      )
    );
  }

  try {
    draw(true);
    await vi.waitFor(() => expect(initialized).toHaveBeenCalledWith(device), {timeout: 5000});
    await vi.waitFor(() => expect(container.textContent).toBe('7'));
    draw(false);
    expect(container.textContent).toBe('7');
    expect(initialized).toHaveBeenCalledOnce();
    expect(run).toHaveBeenCalledOnce();
    expect(destroy).not.toHaveBeenCalled();

    draw(false, false);
    await vi.waitFor(() => expect(container.textContent).toBe('detached'));
    await vi.waitFor(() => expect(destroy).toHaveBeenCalledOnce());
    expect(onError).not.toHaveBeenCalled();
    expect(device.isLost).toBe(false);
  } finally {
    root.unmount();
    device.destroy();
    container.remove();
    parent.remove();
  }
}, 15000);
