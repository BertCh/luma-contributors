// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {expect, it, vi} from 'vitest';
import {definePipeline, PipelineRuntime} from '../src/core/pipeline';

const DEVICE = {} as Device;
const settle = () => new Promise<void>(resolve => setTimeout(resolve, 0));

function deferred() {
  let finish!: () => void;
  const promise = new Promise<void>(resolve => {
    finish = resolve;
  });
  return {promise, finish};
}

it('tracks independent subscriptions even when React reuses a listener', async () => {
  const runtime = new PipelineRuntime(DEVICE);
  const destroy = vi.fn();
  const pipeline = definePipeline<void, number, number>({
    create: () => ({run: value => value, destroy})
  });
  const observer = runtime.observe(pipeline, undefined, 2, 'manual');
  const notify = vi.fn();
  const releaseFirst = observer.subscribe(notify);
  const releaseSecond = observer.subscribe(notify);
  releaseFirst();
  releaseFirst();
  observer.run();
  await settle();
  expect(notify).toHaveBeenCalledTimes(2);
  expect(observer.getSnapshot().result).toBe(2);
  releaseSecond();
  await settle();
  expect(destroy).toHaveBeenCalledOnce();
});

it('reports retired session cleanup failures to the device and allows a fresh session', async () => {
  const report = vi.fn();
  const reportError = vi.fn(() => report);
  const runtime = new PipelineRuntime({reportError} as unknown as Device);
  const failure = new Error('failed to release output');
  const destroy = vi.fn().mockImplementationOnce(() => {
    throw failure;
  });
  const pipeline = definePipeline<void, number, number>({
    create: () => ({run: value => value, destroy})
  });
  const observer = runtime.observe(pipeline, undefined, 4, 'onChange');
  const release = observer.subscribe(vi.fn());
  await settle();
  release();
  await settle();
  expect(reportError).toHaveBeenCalledWith(failure, expect.anything());
  expect(report).toHaveBeenCalledOnce();
  const releaseNext = observer.subscribe(vi.fn());
  await settle();
  expect(observer.getSnapshot().result).toBe(4);
  releaseNext();
  await settle();
  expect(destroy).toHaveBeenCalledTimes(2);
  expect(report).toHaveBeenCalledOnce();
});

it('invalidates ready and pending results on device loss and drains each queue once', async () => {
  const lost = deferred();
  const work = deferred();
  const device = {
    lost: lost.promise.then(() => ({reason: 'destroyed', message: 'renderer closed'}))
  } as Device;
  const runtime = new PipelineRuntime(device);
  const destroy = vi.fn();
  const create = vi.fn(() => ({
    async run(value: number) {
      if (value === 2) await work.promise;
      return value;
    },
    destroy
  }));
  const pipeline = definePipeline<void, number, number>({create});
  const observe = (value: number) => runtime.observe(pipeline, undefined, value, 'onChange');
  const ready = observe(1);
  const pending = observe(2);
  const releases = [ready.subscribe(vi.fn()), pending.subscribe(vi.fn())];
  await settle();
  expect(ready.getSnapshot().result).toBe(1);
  expect(pending.getSnapshot().status).toBe('pending');
  lost.finish();
  await settle();
  expect(ready.getSnapshot().error?.message).toContain('renderer closed');
  expect(pending.getSnapshot().status).toBe('error');
  expect(destroy).toHaveBeenCalledOnce();
  work.finish();
  pending.run();
  const late = observe(3);
  releases.push(late.subscribe(vi.fn()));
  await settle();
  expect(pending.getSnapshot().status).toBe('error');
  expect(late.getSnapshot().status).toBe('error');
  expect(create).toHaveBeenCalledTimes(2);
  releases.forEach(release => release());
  await settle();
  expect(destroy).toHaveBeenCalledTimes(2);
});

it('deduplicates equal inputs, isolates concurrent columns and keeps the session on a column switch', async () => {
  const runtime = new PipelineRuntime(DEVICE);
  const destroy = vi.fn();
  let creations = 0;
  const pipeline = definePipeline<{geometry: object}, string, string>({
    setupKey: ({geometry}) => [geometry],
    create(device) {
      expect(device).toBe(DEVICE);
      const index = ++creations;
      return {run: column => index + column, destroy};
    }
  });
  const geometry = {};
  const observe = (column: string) => runtime.observe(pipeline, {geometry}, column, 'onChange');
  const first = observe('income');
  const duplicate = observe('income');
  const second = observe('population');
  expect(creations).toBe(0);
  const releaseFirst = first.subscribe(vi.fn());
  const releaseDuplicate = duplicate.subscribe(vi.fn());
  const releaseSecond = second.subscribe(vi.fn());
  await settle();
  expect(first.getSnapshot().result).toBe('1income');
  expect(duplicate.getSnapshot()).toBe(first.getSnapshot());
  expect(second.getSnapshot().result).toBe('2population');

  releaseFirst();
  releaseDuplicate();
  const next = observe('density');
  const releaseNext = next.subscribe(vi.fn());
  await settle();
  expect(next.getSnapshot().result).toBe('1density');
  expect(first.getSnapshot().status).toBe('idle');
  expect(destroy).not.toHaveBeenCalled();
  releaseNext();
  releaseSecond();
  await settle();
  expect(destroy).toHaveBeenCalledTimes(2);
});

it('serializes runs, skips superseded work and releases only after the last run settles', async () => {
  const runtime = new PipelineRuntime(DEVICE);
  const first = deferred();
  const last = deferred();
  const destroy = vi.fn();
  const inputs: number[] = [];
  const pipeline = definePipeline<void, number, number>({
    create: () => ({
      async run(input) {
        inputs.push(input);
        await (input === 1 ? first.promise : last.promise);
        return input;
      },
      destroy
    })
  });
  const observe = (input: number) => runtime.observe(pipeline, undefined, input, 'onChange');
  const initial = observe(1);
  const release = initial.subscribe(vi.fn());
  await settle();
  release();
  observe(2).subscribe(vi.fn())();
  const active = observe(3);
  const releaseActive = active.subscribe(vi.fn());
  await settle();
  expect(inputs).toEqual([1]);
  first.finish();
  await settle();
  expect(inputs).toEqual([1, 3]);
  expect(active.getSnapshot().status).toBe('pending');
  releaseActive();
  await settle();
  expect(destroy).not.toHaveBeenCalled();
  last.finish();
  await settle();
  expect(destroy).toHaveBeenCalledOnce();
  expect(active.getSnapshot().status).toBe('idle');
});

it('manual pipelines wait for a request and recover from setup and run failures', async () => {
  const runtime = new PipelineRuntime(DEVICE);
  let creations = 0;
  let runs = 0;
  const pipeline = definePipeline<void, number, number>({
    create() {
      if (++creations === 1) throw new Error('setup failed');
      return {
        run(input) {
          if (++runs === 1) throw new Error('run failed');
          return input;
        },
        destroy() {}
      };
    }
  });
  const observer = runtime.observe(pipeline, undefined, 4, 'manual');
  const release = observer.subscribe(vi.fn());
  await settle();
  expect(creations).toBe(0);
  expect(observer.getSnapshot().status).toBe('idle');
  observer.run();
  await settle();
  expect(observer.getSnapshot().error?.message).toBe('setup failed');
  observer.run();
  await settle();
  expect(observer.getSnapshot().error?.message).toBe('run failed');
  observer.run();
  await settle();
  expect(observer.getSnapshot().result).toBe(4);
  release();
});

it('destroys a late session after unmount without executing its input', async () => {
  const runtime = new PipelineRuntime(DEVICE);
  const setup = deferred();
  const run = vi.fn();
  const destroy = vi.fn();
  const pipeline = definePipeline<void, void, void>({
    async create() {
      await setup.promise;
      return {run, destroy};
    }
  });
  const release = runtime.observe(pipeline, undefined, undefined, 'onChange').subscribe(vi.fn());
  await settle();
  release();
  setup.finish();
  await settle();
  expect(run).not.toHaveBeenCalled();
  expect(destroy).toHaveBeenCalledOnce();
});

it('shares equal scalar controls across components and respects buffer identity and revisions', async () => {
  const runtime = new PipelineRuntime(DEVICE);
  type Input = {buffer: object; gain: number; revision: number};
  const run = vi.fn((input: Input) => input.gain);
  const pipeline = definePipeline<void, Input, number>({
    inputKey: ({buffer, gain, revision}) => [buffer, gain, revision],
    create: () => ({run, destroy: vi.fn()})
  });
  const buffer = {};
  const observe = (input: Input) => runtime.observe(pipeline, undefined, input, 'onChange');
  const first = observe({buffer, gain: 2, revision: 0});
  const second = observe({buffer, gain: 2, revision: 0});
  const releaseFirst = first.subscribe(vi.fn());
  const releaseSecond = second.subscribe(vi.fn());
  await settle();
  expect(first.getSnapshot()).toBe(second.getSnapshot());
  expect(run).toHaveBeenCalledTimes(1);
  const others = [
    observe({buffer: {}, gain: 2, revision: 0}),
    observe({buffer, gain: 2, revision: 1}),
    observe({buffer, gain: 3, revision: 0})
  ].map(observer => observer.subscribe(vi.fn()));
  await settle();
  expect(run).toHaveBeenCalledTimes(4);
  releaseFirst();
  releaseSecond();
  others.forEach(release => release());
});
