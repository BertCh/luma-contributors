// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {gzipSync} from 'node:zlib';
import {afterAll, afterEach, expect, test, vi} from 'vitest';
import {renderRun} from '../../../../website/scripts/snapshot-runs.mjs';
import {verifyRun} from '../../../../website/scripts/verify-runs.mjs';
import {fetchDisplayRaster} from '../../../../website/src/gpu/data/display-raster-fetch';
import {averageTerrainGrid} from '../../../../website/src/gpu/data/sample-grid';
import {DemoLayer, GraphRunner} from '../../../../website/src/gpu/demos/kit';
import {createGpuDevice} from '../../../../website/src/gpu/device';
import {
  defineOperationRun,
  type RunInstance,
  RUN_SETTLEMENT_FRAME_LIMIT
} from '../../../../website/src/gpu/runs/define-run';
import {getRunScene} from '../../../../website/src/gpu/runs/registry';
import {getDisplayRasterRows} from '../../../../website/src/gpu/runs/inputs';
import {loadFontPixels} from '../../../../website/src/gpu/runs/text/font';
import type {GpuSceneContext} from '../../../../website/src/gpu/types';

// The Node project shares its module cache. Load the run and text layer with this file's mocks
// even when another website spec has already loaded them.
vi.hoisted(() => vi.resetModules());

vi.mock('../../../../website/src/gpu/demos', () => ({getDemo: () => undefined}));
vi.mock('../../../../website/src/gpu/demos/kit', async importOriginal => ({
  ...(await importOriginal<typeof import('../../../../website/src/gpu/demos/kit')>()),
  DemoLayer: class {
    protected readonly model = {setBindings() {}, setInstanceCount() {}};

    constructor(protected readonly device: GpuSceneContext['device']) {}

    draw() {}
    destroy() {}
  }
}));
vi.mock('../../../../website/src/gpu/device', () => ({createGpuDevice: vi.fn()}));
vi.mock('../../../../website/src/gpu/runs/registry', () => ({
  getRunScene: vi.fn(),
  getRunParameters: () => [],
  listRunIds: () => []
}));
vi.mock('../../../../website/src/gpu/runs/text/font', () => ({
  getFontPixels: () => null,
  loadFontPixels: vi.fn()
}));

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

afterAll(() => vi.resetModules());

function createDevice(): GpuSceneContext['device'] {
  vi.spyOn(GraphRunner, 'create').mockImplementation(async (_, _name, build) => {
    build({} as GPUCommandGraph<void>);
    return {run() {}, destroy() {}} as GraphRunner;
  });
  return {
    type: 'webgpu',
    beginRenderPass: () => ({end() {}}),
    createBuffer: () => ({write() {}, destroy() {}}),
    getDefaultCanvasContext: () => ({
      initialized: Promise.resolve(),
      setDrawingBufferSize() {},
      getDrawingBufferSize: () => [320, 200]
    }),
    submit() {}
  } as unknown as GpuSceneContext['device'];
}

const yieldToMicrotasks = () => new Promise<void>(resolve => setImmediate(resolve));

function createDeferred<Value>() {
  let resolve!: (value: Value) => void;
  const promise = new Promise<Value>(resolvePromise => {
    resolve = resolvePromise;
  });
  return {promise, resolve};
}

function stubAnimationFrames(): (frame: number) => Promise<void> {
  let nextHandle = 0;
  const frameCallbacks = new Map<number, FrameRequestCallback>();
  vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => {
    frameCallbacks.set(++nextHandle, callback);
    return nextHandle;
  });
  vi.stubGlobal('cancelAnimationFrame', (handle: number) => frameCallbacks.delete(handle));

  return async frame => {
    const callbacks = [...frameCallbacks.values()];
    frameCallbacks.clear();
    for (const callback of callbacks) callback(frame);
    await yieldToMicrotasks();
  };
}

test('awaits raster inputs before building and preserves provider failures', async () => {
  const input = createDeferred<Float32Array>();
  const build = vi.fn(() => ({outputs: null}));
  const reportStartupStage = vi.fn();
  const createInputs = vi.fn(() => input.promise);
  const scene = defineOperationRun({createInputs, build, draw: []});
  const context: GpuSceneContext = {
    device: createDevice(),
    canvas: {} as HTMLCanvasElement,
    width: 320,
    height: 200,
    theme: 'light',
    reducedMotion: true,
    seed: 1,
    parameters: {},
    reportStartupStage
  };

  const ready = scene(context);
  expect(reportStartupStage).toHaveBeenLastCalledWith('inputs');
  expect(build).not.toHaveBeenCalled();
  const raster = Float32Array.of(1200, 1350);
  input.resolve(raster);
  const instance = await ready;
  expect(build).toHaveBeenCalledWith(expect.anything(), raster, {});
  instance.destroy();

  build.mockClear();
  const failure = new Error('AWS Terrain Tiles https://example.test/tile.png: HTTP 503');
  createInputs.mockRejectedValueOnce(failure);
  await expect(scene(context)).rejects.toBe(failure);
  expect(reportStartupStage).toHaveBeenLastCalledWith('inputs');
  expect(build).not.toHaveBeenCalled();
});

test('averages the wider terrain window before applying the interactive grid budget', () => {
  const elevation = Float32Array.of(2, 4, 40, 60, 6, 8, 60, 80);
  expect(averageTerrainGrid(elevation, 4, 2, 2, 1)).toEqual(Float32Array.of(5, 60));
  const reportInputNote = vi.fn();
  const context = {
    seed: 1,
    random: () => 0.5,
    world: {width: 2, height: 1},
    aspect: 2,
    pixelRows: 512,
    reportInputNote
  };
  expect(getDisplayRasterRows(context, 32768)).toBe(128);
  expect(reportInputNote).toHaveBeenCalledWith('Interactive analysis uses a 256 × 128 grid.');
});

test('shares a compressed raster request and retries after an invalid response', async () => {
  vi.stubGlobal('location', {href: 'https://gridlight.example/fn/temporal-composite'});
  const payload = Uint8Array.of(1, 2, 3, 4);
  const fetch = vi
    .fn()
    .mockResolvedValueOnce(new Response(Uint8Array.of(1)))
    .mockResolvedValueOnce(new Response(Uint8Array.from(gzipSync(payload))));
  vi.stubGlobal('fetch', fetch);
  await expect(fetchDisplayRaster('sample-test.bin.gz', payload.length)).rejects.toThrow(
    'expected 4 decoded bytes'
  );
  const first = fetchDisplayRaster('sample-test.bin.gz', payload.length);
  const second = fetchDisplayRaster('sample-test.bin.gz', payload.length);
  expect(first).toBe(second);
  expect(new Uint8Array(await second)).toEqual(payload);
  expect(fetch).toHaveBeenCalledTimes(2);
});

test.each([
  false,
  true
])('settles on the last frame only when afterRun completes (%s)', async completesAtDeadline => {
  const advanceFrame = stubAnimationFrames();
  const readback = createDeferred<string>();
  const draw = vi.fn(() => []);
  const afterRun = vi.fn(() => readback.promise).mockResolvedValueOnce('initial results');
  const scene = defineOperationRun({
    createInputs: () => null,
    build: () => ({outputs: null, update() {}}),
    afterRun,
    draw
  });

  const instance = (await scene({
    device: createDevice(),
    canvas: {} as HTMLCanvasElement,
    width: 320,
    height: 200,
    theme: 'light',
    reducedMotion: true,
    seed: 1,
    parameters: {}
  })) as RunInstance;
  try {
    instance.setParameters?.({value: 1});
    const settling = instance.debug.settle();
    for (let frame = 1; frame < RUN_SETTLEMENT_FRAME_LIMIT; frame++) await advanceFrame(frame);
    expect(afterRun).toHaveBeenCalledTimes(2);
    expect(draw).toHaveBeenLastCalledWith(expect.objectContaining({extra: 'initial results'}));

    if (completesAtDeadline) {
      readback.resolve('updated results');
      await yieldToMicrotasks();
    }
    await advanceFrame(RUN_SETTLEMENT_FRAME_LIMIT);
    if (completesAtDeadline) {
      // A successful settle gives its final draw one frame to reach the canvas.
      await advanceFrame(RUN_SETTLEMENT_FRAME_LIMIT + 1);
      await expect(settling).resolves.toEqual({status: 'settled'});
      expect(draw).toHaveBeenLastCalledWith(expect.objectContaining({extra: 'updated results'}));
    } else {
      await expect(settling).resolves.toEqual({status: 'pending', pendingWork: ['afterRun']});
      expect(draw).toHaveBeenLastCalledWith(expect.objectContaining({extra: 'initial results'}));
    }
  } finally {
    instance.destroy();
  }
});

test('reports the font atlas as pending when text first appears after startup', async () => {
  const advanceFrame = stubAnimationFrames();
  const fontPixels = createDeferred<Uint32Array>();
  vi.mocked(loadFontPixels).mockReturnValueOnce(fontPixels.promise);
  const drawText = vi.spyOn(DemoLayer.prototype, 'draw');
  const scene = defineOperationRun({
    createInputs: () => null,
    build: () => ({outputs: null}),
    draw: ({values}) =>
      values.showText ? [{layer: 'text', labels: [{text: 'Label', at: [0.5, 0.5]}]}] : []
  });

  const instance = (await scene({
    device: createDevice(),
    canvas: {} as HTMLCanvasElement,
    width: 320,
    height: 200,
    theme: 'light',
    reducedMotion: true,
    seed: 1,
    parameters: {}
  })) as RunInstance;
  try {
    expect(loadFontPixels).not.toHaveBeenCalled();
    instance.setParameters?.({showText: 1});
    const settling = instance.debug.settle();
    for (let frame = 1; frame <= RUN_SETTLEMENT_FRAME_LIMIT; frame++) await advanceFrame(frame);
    expect(instance.debug.getLayerKinds()).toEqual(['text']);
    expect(loadFontPixels).toHaveBeenCalledOnce();
    expect(drawText).not.toHaveBeenCalled();
    await expect(settling).resolves.toEqual({status: 'pending', pendingWork: ['font atlas']});

    const settlingAfterLoad = instance.debug.settle();
    fontPixels.resolve(Uint32Array.of(0));
    await yieldToMicrotasks();
    await advanceFrame(RUN_SETTLEMENT_FRAME_LIMIT + 1);
    await advanceFrame(RUN_SETTLEMENT_FRAME_LIMIT + 2);
    await expect(settlingAfterLoad).resolves.toEqual({status: 'settled'});
    expect(drawText).toHaveBeenCalled();
  } finally {
    instance.destroy();
  }
});

test('snapshot and verification refuse capture when the harness reports a pending startup afterRun', async () => {
  const runId = 'delayed-readback';
  const advanceFrame = stubAnimationFrames();
  const canvas = {width: 320, height: 200, style: {height: ''}};
  vi.stubGlobal('window', {addEventListener() {}});
  vi.stubGlobal('location', {search: `?id=${runId}&poster`});
  vi.stubGlobal('document', {
    documentElement: {dataset: {}},
    querySelector: () => canvas
  });
  vi.mocked(createGpuDevice).mockResolvedValue(createDevice());
  const afterRun = vi.fn(() => new Promise<never>(() => {}));
  vi.mocked(getRunScene).mockReturnValue(async () => ({
    default: defineOperationRun({
      createInputs: () => null,
      build: () => ({outputs: null}),
      afterRun,
      draw: []
    })
  }));

  const consoleError = Object.getOwnPropertyDescriptor(console, 'error')!;
  try {
    await import('../../../../website/src/gpu/runs/harness');
    await yieldToMicrotasks();
    expect(canvas).toEqual({width: 320, height: 180, style: {height: '180px'}});
    expect(afterRun).toHaveBeenCalledOnce();
    expect(window.runHarness.state.status).toBe('loading');
    for (let frame = 1; frame <= RUN_SETTLEMENT_FRAME_LIMIT; frame++) await advanceFrame(frame);
    expect(window.runHarness.state.settlement).toEqual({
      runId,
      status: 'pending',
      pendingWork: ['afterRun']
    });

    const page = {
      addInitScript: vi.fn(),
      goto: vi.fn(),
      waitForFunction: vi.fn(),
      evaluate: (evaluate: () => unknown) => evaluate(),
      locator: vi.fn(),
      close: vi.fn()
    };
    const context = {newPage: async () => page};
    const failure = 'Run delayed-readback still has pending work at the deadline: afterRun';
    await expect(renderRun(context, null, {port: 3302}, runId, 'dark', 1)).rejects.toThrow(failure);
    await expect(
      verifyRun(context, {port: 3301}, {group: 'test', id: runId}, 'dark')
    ).resolves.toMatchObject({passed: false, failures: [failure]});
    expect(page.locator).not.toHaveBeenCalled();
    expect(page.close).toHaveBeenCalledTimes(2);
  } finally {
    Object.defineProperty(console, 'error', consoleError);
  }
});
