// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {expect, expectTypeOf, it, vi} from 'vitest';
import {composePipeline} from '../src/core/composition';
import {definePipeline, type Pipeline, PipelineRuntime} from '../src/core/pipeline';

const DEVICE = {} as Device;

it('shares a typed branch and join, forwards handles by identity and retires consumers first', async () => {
  type Controls = {column: object; scale: number};
  const column = {};
  const cleanup: string[] = [];
  const prepare = vi.fn((device: Device, count: number) => {
    expect(device).toBe(DEVICE);
    return {
      run: (values: object) => ({values, count}),
      destroy: () => cleanup.push('source')
    };
  });
  const source = definePipeline({create: prepare});
  const measure = definePipeline<string, {values: object; factor: number}, number>({
    create: (device, name) => ({
      async run({values, factor}) {
        expect(values).toBe(column);
        return factor;
      },
      destroy: () => cleanup.push(name)
    })
  });
  const prefix = composePipeline<number, Controls>({
    inputKey: ({column, scale}) => [column, scale]
  }).stage('source', source, {setup: count => count, input: controls => controls.column});
  const comparison = prefix
    .stage('baseline', measure, {
      setup: () => 'baseline',
      input: (controls, {source}) => ({values: source.values, factor: source.count})
    })
    .stage('scaled', measure, {
      setup: () => 'scaled',
      input: ({scale}, {source}) => ({values: source.values, factor: source.count * scale})
    })
    .select(({baseline, scaled}) => ({delta: scaled - baseline}));
  expectTypeOf(comparison).toEqualTypeOf<Pipeline<number, Controls, {delta: number}>>();
  const runtime = new PipelineRuntime(DEVICE);
  const observe = (scale: number) => runtime.observe(comparison, 3, {column, scale}, 'onChange');
  const first = observe(2);
  const second = observe(2);
  expect(prepare).not.toHaveBeenCalled();
  const releaseFirst = first.subscribe(vi.fn());
  const releaseSecond = second.subscribe(vi.fn());
  await vi.waitFor(() => expect(first.getSnapshot().result).toEqual({delta: 3}));
  expect(second.getSnapshot()).toBe(first.getSnapshot());
  releaseFirst();
  releaseSecond();
  const next = observe(4);
  const releaseNext = next.subscribe(vi.fn());
  await vi.waitFor(() => expect(next.getSnapshot().result).toEqual({delta: 9}));
  expect(prepare).toHaveBeenCalledOnce();
  releaseNext();
  await vi.waitFor(() => expect(cleanup).toEqual(['scaled', 'baseline', 'source']));

  const independent = await prefix.select(({source}) => source.values).create(DEVICE, 1);
  expect(await independent.run({column, scale: 1})).toBe(column);
  independent.destroy();
  expect(cleanup).toEqual(['scaled', 'baseline', 'source', 'source']);
});

const identity = definePipeline<void, number, number>({
  create: () => ({run: value => value, destroy() {}})
});
const bindings = {setup: () => undefined, input: (value: number) => value};

it('rejects duplicate stages and checks connections at definition time', () => {
  const prefix = composePipeline<void, number>().stage('first', identity, bindings);
  // @ts-expect-error The new stage cannot overwrite an earlier result.
  expect(() => prefix.stage('first', identity, bindings)).toThrow('duplicate');
  expect(() => prefix.stage(' ', identity, bindings)).toThrow('Invalid');
  for (const name of ['left', 'right'] as const) {
    // @ts-expect-error A dynamic name cannot guarantee both properties exist.
    prefix.stage(name, identity, bindings);
  }
  const numeric = definePipeline<number, number, number>({
    create: (device, factor) => ({run: value => factor * value, destroy() {}})
  });
  prefix.stage('wrongSetup', numeric, {
    // @ts-expect-error The setup mapper must supply a numeric factor.
    setup: () => '42',
    input: value => value
  });
  prefix.stage('invalid', identity, {
    setup: () => undefined,
    // @ts-expect-error Only previously declared stage names are available.
    input: (input, results) => results.future
  });
  prefix.stage('wrong', identity, {
    setup: () => undefined,
    // @ts-expect-error Destination expects a number.
    input: (input, {first}) => String(first)
  });
});

it('rolls back a partial build, preserving the setup failure if cleanup also fails', async () => {
  const cleanup: string[] = [];
  const failed = new Error('compile failed');
  function step(name: string) {
    return definePipeline<void, number, number>({
      async create() {
        if (name === 'third') throw failed;
        return {
          run: value => value,
          destroy() {
            cleanup.push(name);
            if (name === 'second') throw new Error('cleanup failed');
          }
        };
      }
    });
  }
  const pipeline = composePipeline<void, number>()
    .stage('first', step('first'), bindings)
    .stage('second', step('second'), bindings)
    .stage('third', step('third'), bindings)
    .select(({third}) => third);
  await expect(pipeline.create(DEVICE, undefined)).rejects.toMatchObject({cause: failed});
  expect(cleanup).toEqual(['second', 'first']);
});

it('stops on failure, retries in place and drains an in-flight stage before destruction', async () => {
  const destroy = vi.fn();
  const project = vi.fn((results: {final: number}) => results.final);
  let finish!: () => void;
  const pending = new Promise<void>(resolve => {
    finish = resolve;
  });
  const first = definePipeline<void, number, number>({
    create: () => ({
      async run(value) {
        if (value < 0) throw new Error('negative');
        if (value === 0) await pending;
        return value;
      },
      destroy
    })
  });
  const forward = vi.fn((input: number, results: {first: number}) => results.first);
  const pipeline = composePipeline<void, number>()
    .stage('first', first, bindings)
    .stage('final', identity, {setup: bindings.setup, input: forward})
    .select(project);
  const session = await pipeline.create(DEVICE, undefined);
  await expect(session.run(-1)).rejects.toThrow('negative');
  expect(forward).not.toHaveBeenCalled();
  expect(await session.run(3)).toBe(3);
  const running = session.run(0);
  await expect(session.run(1)).rejects.toThrow('already running');
  session.destroy();
  session.destroy();
  expect(destroy).not.toHaveBeenCalled();
  finish();
  await expect(running).rejects.toThrow('unavailable');
  expect(forward).toHaveBeenCalledOnce();
  expect(project).toHaveBeenCalledOnce();
  expect(destroy).toHaveBeenCalledOnce();
});

it('shares keys supplied as prototype methods with a receiver', async () => {
  type Setup = {factor: number};
  type Input = {value: number};
  class Keys {
    private readonly offset = 1;
    setupKey({factor}: Setup) {
      return [factor + this.offset];
    }
    inputKey({value}: Input) {
      return [value + this.offset];
    }
  }
  const run = vi.fn((value: number) => value);
  const inner = definePipeline<void, number, number>({
    create: () => ({run, destroy() {}})
  });
  const pipeline = composePipeline<Setup, Input>(new Keys())
    .stage('value', inner, {setup: () => undefined, input: ({value}) => value})
    .select(({value}) => value);
  const runtime = new PipelineRuntime(DEVICE);
  const observe = () => runtime.observe(pipeline, {factor: 2}, {value: 4}, 'onChange');
  const first = observe();
  const second = observe();
  const releases = [first.subscribe(vi.fn()), second.subscribe(vi.fn())];
  await vi.waitFor(() => expect(first.getSnapshot().result).toBe(4));
  expect(second.getSnapshot()).toBe(first.getSnapshot());
  expect(run).toHaveBeenCalledOnce();
  releases.forEach(release => release());
});

it('preserves an in-flight stage rejection when its deferred cleanup also fails', async () => {
  const stageFailure = new Error('stage failed');
  const cleanupFailure = new Error('cleanup failed');
  let rejectStage!: (error: unknown) => void;
  const pending = new Promise<number>((resolve, reject) => {
    rejectStage = reject;
  });
  const destroy = vi.fn(() => {
    throw cleanupFailure;
  });
  const inner = definePipeline<void, number, number>({
    create: () => ({run: () => pending, destroy})
  });
  const pipeline = composePipeline<void, number>()
    .stage('value', inner, bindings)
    .select(({value}) => value);
  const session = await pipeline.create(DEVICE, undefined);
  const running = session.run(1);
  session.destroy();
  rejectStage(stageFailure);
  await expect(running).rejects.toMatchObject({
    cause: stageFailure,
    errors: [stageFailure, expect.objectContaining({errors: [cleanupFailure]})]
  });
  expect(destroy).toHaveBeenCalledOnce();
});
