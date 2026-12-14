// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readFileSync} from 'node:fs';
import type {Device} from '@luma.gl/core/api';
import {expect, it, vi} from 'vitest';
import {
  AnalysisDeviceLostError,
  definePipeline,
  type PipelineSession,
  PipelineRuntime
} from '../src/core/pipeline';
import {toError} from '../src/core/resources';

const DEVICE = {} as Device;
const settle = () => new Promise<void>(resolve => setTimeout(resolve, 0));

function deferred<Value>() {
  let finish!: (value: Value) => void;
  const promise = new Promise<Value>(resolve => {
    finish = resolve;
  });
  return {promise, finish};
}

it('reserves an exact-key manual result while a sibling changes input', async () => {
  const runtime = new PipelineRuntime(DEVICE);
  const run = vi.fn((input: string) => ({input}));
  const create = vi.fn(() => ({run, destroy: vi.fn()}));
  const pipeline = definePipeline<void, string, {input: string}>({create});
  const first = runtime.observe(pipeline, undefined, 'first', 'onChange');
  const manual = runtime.observe(pipeline, undefined, 'manual', 'manual');
  const releaseFirst = first.subscribe(vi.fn());
  const releaseManual = manual.subscribe(vi.fn());
  manual.run();
  await settle();
  const preserved = manual.getSnapshot();

  releaseFirst();
  releaseManual();
  const changed = runtime.observe(pipeline, undefined, 'changed', 'onChange');
  const replayed = runtime.observe(pipeline, undefined, 'manual', 'manual');
  const releaseChanged = changed.subscribe(vi.fn());
  const releaseReplayed = replayed.subscribe(vi.fn());
  await settle();
  expect(replayed.getSnapshot()).toBe(preserved);
  expect(changed.getSnapshot().result).toEqual({input: 'changed'});
  expect(run.mock.calls).toEqual([['first'], ['manual'], ['changed']]);
  expect(create).toHaveBeenCalledTimes(2);
  releaseChanged();
  releaseReplayed();
});

it.each([
  'start',
  'setup',
  'run'
] as const)('recovers automatic work across a listener gap at %s', async phase => {
  const runtime = new PipelineRuntime(DEVICE);
  const setup = deferred<PipelineSession<number, number>>();
  const computation = deferred<number>();
  const run = vi.fn<(input: number) => number | Promise<number>>(input => input);
  if (phase === 'run') run.mockImplementationOnce(() => computation.promise);
  const session = {run, destroy: vi.fn()};
  const create = vi.fn(() => (phase === 'setup' ? setup.promise : session));
  const pipeline = definePipeline<void, number, number>({create});
  const observe = () => runtime.observe(pipeline, undefined, 42, 'onChange');
  const release = observe().subscribe(vi.fn());
  if (phase !== 'start') await settle();
  if (phase === 'setup') setup.finish(session);
  if (phase === 'run') computation.finish(-1);
  const replacement = observe();
  let releaseReplacement: (() => void) | undefined;
  queueMicrotask(() => {
    releaseReplacement = replacement.subscribe(vi.fn());
  });
  release();
  await settle();
  expect(replacement.getSnapshot().result).toBe(42);
  expect(create).toHaveBeenCalledOnce();
  expect(run).toHaveBeenCalledTimes(phase === 'run' ? 2 : 1);
  releaseReplacement?.();
});

it('defers the first manual request and ignores callbacks from released observers', async () => {
  const runtime = new PipelineRuntime(DEVICE);
  const run = vi.fn((value: number) => value);
  const pipeline = definePipeline<void, number, number>({
    create: () => ({run, destroy: vi.fn()})
  });
  const requesting = runtime.observe(pipeline, undefined, 4, 'manual');
  const sibling = runtime.observe(pipeline, undefined, 4, 'manual');
  const releaseSibling = sibling.subscribe(vi.fn());
  requesting.run();
  await settle();
  expect(run).not.toHaveBeenCalled();
  const releaseRequesting = requesting.subscribe(vi.fn());
  await settle();
  expect(sibling.getSnapshot().result).toBe(4);

  releaseRequesting();
  requesting.run();
  await settle();
  expect(run).toHaveBeenCalledOnce();
  releaseSibling();
});

it('returns an interrupted manual request to idle until a new request', async () => {
  const runtime = new PipelineRuntime(DEVICE);
  const run = vi.fn((input: number) => input);
  const pipeline = definePipeline<void, number, number>({
    create: () => ({run, destroy: vi.fn()})
  });
  const observe = () => runtime.observe(pipeline, undefined, 42, 'manual');
  const first = observe();
  const release = first.subscribe(vi.fn());
  first.run();
  const replacement = observe();
  let releaseReplacement: (() => void) | undefined;
  queueMicrotask(() => {
    releaseReplacement = replacement.subscribe(vi.fn());
  });
  release();
  await settle();
  expect(replacement.getSnapshot().status).toBe('idle');
  expect(run).not.toHaveBeenCalled();
  replacement.run();
  await settle();
  expect(replacement.getSnapshot().result).toBe(42);
  releaseReplacement?.();
});

it('ignores a manual refresh under a mutated setup or input key', async () => {
  const runtime = new PipelineRuntime(DEVICE);
  const run = vi.fn(({gain}: {gain: number}) => gain);
  const pipeline = definePipeline<{geometry: number}, {gain: number}, number>({
    setupKey: ({geometry}) => [geometry],
    inputKey: ({gain}) => [gain],
    create: () => ({run, destroy: vi.fn()})
  });
  const setup = {geometry: 1};
  const input = {gain: 2};
  const requesting = runtime.observe(pipeline, setup, input, 'manual');
  const sibling = runtime.observe(pipeline, {...setup}, {...input}, 'onChange');
  const releaseRequesting = requesting.subscribe(vi.fn());
  const releaseSibling = sibling.subscribe(vi.fn());
  await settle();
  const initial = sibling.getSnapshot();
  input.gain = 9;
  requesting.run();
  await settle();
  input.gain = 2;
  setup.geometry = 3;
  requesting.run();
  await settle();
  expect(run).toHaveBeenCalledOnce();
  expect(sibling.getSnapshot()).toBe(initial);
  releaseRequesting();
  releaseSibling();
});

it('checks keys again after awaiting work', async () => {
  const runtime = new PipelineRuntime(DEVICE);
  const computation = deferred<number>();
  const input = {gain: 2};
  const run = vi.fn(() => computation.promise);
  const pipeline = definePipeline<void, typeof input, number>({
    inputKey: ({gain}) => [gain],
    create: () => ({run, destroy: vi.fn()})
  });
  const observer = runtime.observe(pipeline, undefined, input, 'onChange');
  const release = observer.subscribe(vi.fn());
  await settle();
  expect(run).toHaveBeenCalledOnce();
  input.gain = 9;
  computation.finish(input.gain);
  await settle();
  expect(observer.getSnapshot().error?.message).toMatch(/key changed/);
  release();
});

it('recreates a shared session when its original setup drifts before a sibling refresh', async () => {
  const runtime = new PipelineRuntime(DEVICE);
  const destroy = vi.fn();
  const create = vi.fn((device: Device, setup: {scale: number}) => ({
    run: (input: number) => setup.scale * input,
    destroy
  }));
  const pipeline = definePipeline({
    setupKey: ({scale}) => [scale],
    create
  });
  const original = {scale: 1};
  const first = runtime.observe(pipeline, original, 4, 'onChange');
  const sibling = runtime.observe(pipeline, {scale: 1}, 4, 'manual');
  const releaseFirst = first.subscribe(vi.fn());
  const releaseSibling = sibling.subscribe(vi.fn());
  await settle();
  expect(sibling.getSnapshot().result).toBe(4);

  releaseFirst();
  original.scale = 9;
  sibling.run();
  await settle();
  expect(sibling.getSnapshot().result).toBe(4);
  expect(create).toHaveBeenCalledTimes(2);
  expect(destroy).toHaveBeenCalledOnce();
  releaseSibling();
  await settle();
  expect(destroy).toHaveBeenCalledTimes(2);
});

it('checks the original session setup after storage moves to another input', async () => {
  const runtime = new PipelineRuntime(DEVICE);
  const destroy = vi.fn();
  const create = vi.fn((device: Device, setup: {scale: number}) => ({
    run: (input: number) => setup.scale * input,
    destroy
  }));
  const pipeline = definePipeline({
    setupKey: ({scale}) => [scale],
    create
  });
  const original = {scale: 1};
  const first = runtime.observe(pipeline, original, 4, 'onChange');
  const releaseFirst = first.subscribe(vi.fn());
  await settle();
  expect(first.getSnapshot().result).toBe(4);

  releaseFirst();
  const second = runtime.observe(pipeline, {scale: 1}, 5, 'onChange');
  const releaseSecond = second.subscribe(vi.fn());
  original.scale = 9;
  await settle();
  expect(second.getSnapshot().result).toBe(5);
  expect(create).toHaveBeenCalledTimes(2);
  expect(destroy).toHaveBeenCalledOnce();
  releaseSecond();
  await settle();
  expect(destroy).toHaveBeenCalledTimes(2);
});

it('discards a shared session when its captured setup drifts during a sibling run', async () => {
  const runtime = new PipelineRuntime(DEVICE);
  const gate = deferred<void>();
  const destroy = vi.fn();
  const run = vi.fn(async (setup: {scale: number}, input: number) => setup.scale * input);
  const create = vi.fn((device: Device, setup: {scale: number}) => ({
    run: (input: number) => run(setup, input),
    destroy
  }));
  const pipeline = definePipeline({setupKey: ({scale}) => [scale], create});
  const original = {scale: 1};
  const first = runtime.observe(pipeline, original, 4, 'onChange');
  const sibling = runtime.observe(pipeline, {scale: 1}, 4, 'manual');
  const releaseFirst = first.subscribe(vi.fn());
  const releaseSibling = sibling.subscribe(vi.fn());
  await settle();
  expect(sibling.getSnapshot().result).toBe(4);

  releaseFirst();
  run.mockImplementationOnce(async (setup, input) => {
    await gate.promise;
    return setup.scale * input;
  });
  sibling.run();
  await settle();
  expect(run).toHaveBeenCalledTimes(2);
  original.scale = 9;
  gate.finish();
  await settle();
  expect(sibling.getSnapshot().error?.message).toMatch(/session setup key changed/);
  expect(destroy).toHaveBeenCalledOnce();

  sibling.run();
  await settle();
  expect(sibling.getSnapshot().result).toBe(4);
  releaseSibling();
  await settle();
  expect(destroy).toHaveBeenCalledTimes(2);
});

it('leaves no ghost listener when key extraction throws during subscription', async () => {
  const runtime = new PipelineRuntime(DEVICE);
  const destroy = vi.fn();
  const pipeline = definePipeline<void, Uint8Array, number>({
    inputKey: input => [...input],
    create: () => ({run: input => input.length, destroy})
  });
  const input = Uint8Array.of(4);
  const invalid = runtime.observe(pipeline, undefined, input, 'onChange');
  structuredClone(input, {transfer: [input.buffer]});
  const notifyInvalid = vi.fn();
  expect(() => invalid.subscribe(notifyInvalid)).toThrow(TypeError);

  const valid = runtime.observe(pipeline, undefined, Uint8Array.of(4), 'onChange');
  const release = valid.subscribe(vi.fn());
  await settle();
  expect(valid.getSnapshot().result).toBe(1);
  release();
  await settle();
  expect(notifyInvalid).not.toHaveBeenCalled();
  expect(destroy).toHaveBeenCalledOnce();
  expect(valid.getSnapshot().status).toBe('idle');
});

it('retains non-stringifiable rejection causes, retries, and destroys the session', async () => {
  const runtime = new PipelineRuntime(DEVICE);
  const cause = Object.create(null);
  const proxy = Proxy.revocable({}, {});
  proxy.revoke();
  expect(toError(proxy.proxy).cause).toBe(proxy.proxy);
  const destroy = vi.fn();
  const run = vi
    .fn((value: number) => value)
    .mockImplementationOnce(() => {
      throw cause;
    });
  const pipeline = definePipeline<void, number, number>({create: () => ({run, destroy})});
  const observer = runtime.observe(pipeline, undefined, 3, 'onChange');
  const release = observer.subscribe(vi.fn());
  await settle();
  expect(observer.getSnapshot().error?.cause).toBe(cause);
  observer.run();
  await settle();
  expect(observer.getSnapshot().result).toBe(3);
  release();
  await settle();
  expect(destroy).toHaveBeenCalledOnce();
});

it.each([
  false,
  true
])('retires a borrowed wrapper on silent loss, with a refresh=%s', async refresh => {
  const borrowed = {isLost: false, lost: new Promise(() => {})};
  const runtime = new PipelineRuntime(borrowed as unknown as Device);
  const computation = deferred<number>();
  const destroy = vi.fn();
  const run = vi.fn((value: number) => (value === 2 ? computation.promise : value));
  const create = vi.fn(() => ({run, destroy}));
  const pipeline = definePipeline<void, number, number>({create});
  const ready = runtime.observe(pipeline, undefined, 1, 'onChange');
  const pending = runtime.observe(pipeline, undefined, 2, 'onChange');
  const releases = [ready.subscribe(vi.fn()), pending.subscribe(vi.fn())];
  await settle();
  expect(ready.getSnapshot().result).toBe(1);
  expect(pending.getSnapshot().status).toBe('pending');

  borrowed.isLost = true;
  if (refresh) ready.run();
  computation.finish(2);
  await settle();
  ready.run();
  const late = runtime.observe(pipeline, undefined, 3, 'onChange');
  releases.push(late.subscribe(vi.fn()));
  await settle();
  for (const observer of [ready, pending, late]) {
    expect(observer.getSnapshot().error).toBeInstanceOf(AnalysisDeviceLostError);
    expect(observer.getSnapshot().error?.name).toBe('AnalysisDeviceLostError');
  }
  expect(create).toHaveBeenCalledTimes(2);
  expect(run.mock.calls).toEqual([[1], [2]]);
  expect(destroy).toHaveBeenCalledTimes(2);
  releases.forEach(release => release());
});

it('reads registered snapshots without scanning queues and preserves Object.is keys', async () => {
  const runtime = new PipelineRuntime(DEVICE);
  const run = vi.fn((value: number) => value);
  const pipeline = definePipeline<void, number, number>({
    create: () => ({run, destroy: vi.fn()})
  });
  const values = [...Array.from({length: 100}, (_, index) => index), -0, NaN, NaN];
  const observers = values.map(value => runtime.observe(pipeline, undefined, value, 'onChange'));
  const releases = observers.map(observer => observer.subscribe(vi.fn()));
  await settle();
  const compare = vi.spyOn(Object, 'is');
  let comparisons: number;
  try {
    observers.forEach(observer => observer.getSnapshot());
    comparisons = compare.mock.calls.length;
  } finally {
    compare.mockRestore();
  }
  expect(comparisons).toBeLessThanOrEqual(observers.length);
  expect(run).toHaveBeenCalledTimes(values.length - 1);
  expect(observers[0]?.getSnapshot().result).toBe(0);
  expect(observers[100]?.getSnapshot().result).toBe(-0);
  expect(observers[101]?.getSnapshot()).toBe(observers[102]?.getSnapshot());
  releases.forEach(release => release());
});

it.each([
  new URL('../src/core/composition.ts', import.meta.url),
  new URL('../src/core/resources.ts', import.meta.url),
  new URL('./composition.node.spec.ts', import.meta.url)
])('declares the license and copyright at the top of %s', path => {
  const contents = readFileSync(path, 'utf8');
  expect(contents.split('\n', 2)).toEqual([
    '// SPDX-License-Identifier: MIT',
    '// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors'
  ]);
});
