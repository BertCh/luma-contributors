// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {createElement, StrictMode} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {Analysis} from '../src/core/analysis';
import {PipelineRuntime} from '../src/core/pipeline';
import {expect, it, vi} from 'vitest';
import {
  createDataframeSession,
  Dataframe,
  dataframePipeline,
  type DataframeInput
} from '../src/dataframe';

it('filters once on the GPU, shares the resulting selection across profiles and dense group statistics', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Dataframe requires WebGPU');
  const usage = Buffer.STORAGE;
  const values = device.createBuffer({
    usage,
    data: new Float32Array([2, 4, 6, 8, 10, 12, 14, NaN])
  });
  const groups = device.createBuffer({usage, data: new Uint32Array([0, 0, 1, 1, 1, 2, 0, 0])});
  const timestamps = device.createBuffer({usage, data: new Float32Array([0, 1, 2, 3, 4, 5, 6, 7])});
  const mask = device.createBuffer({usage, data: new Uint32Array([1, 1, 1, 0, 1, 1, 1, 1])});
  const session = await createDataframeSession(device, {
    rowCount: 8,
    columnCount: 1,
    masked: true,
    timeWindow: true,
    groupCount: 4,
    histogramBinCount: 4,
    statistics: ['mean', 'count', 'zScore', 'percentiles'],
    variance: 'population',
    percentileCount: 2
  });
  const input = {
    columns: [values],
    groups,
    timestamps,
    mask,
    window: [1, 7],
    domains: [[0, 16]],
    probabilities: [0, 1]
  } as const;
  const reads = vi.spyOn(values, 'readAsync');
  const submit = vi.spyOn(device, 'submit');
  try {
    const first = session.run(input);
    expect(first.isCurrent()).toBe(true);
    expect(submit).toHaveBeenCalledOnce();
    const [profile, duplicate] = await Promise.all([first.readProfile(0), first.readProfile(0)]);
    expect(duplicate).toBe(profile);
    expect(profile.count).toBe(5);
    expect(profile.nullCount).toBe(1);
    expect(profile.mean).toBeCloseTo(9.2, 4);
    expect(await first.readProfile(0)).toBe(profile);
    expect(submit).toHaveBeenCalledTimes(2);
    const histograms = await first.profile!.histograms.readAsync();
    expect([...new Uint32Array(histograms.buffer, histograms.byteOffset, 4)]).toEqual([0, 2, 1, 2]);
    expect(await first.readGroup(0, 0)).toEqual({
      rowCount: 3,
      count: 2,
      mean: 9,
      percentiles: [4, 14]
    });
    expect((await first.readGroup(1, 0)).mean).toBeCloseTo(8, 4);
    expect((await first.readGroup(3, 0)).mean).toBeNaN();
    const scores = await first.groups!.columns[0].zScore!.readAsync();
    const standardized = new Float32Array(scores.buffer, scores.byteOffset, 8);
    expect(standardized[1]).toBeCloseTo(-1, 4);
    expect(standardized[3]).toBeNaN();
    const encoder = device.createCommandEncoder();
    const pending = first.readProfile(0);
    const next = session.encode(encoder, {...input, window: [0, 2], probabilities: [0.5, 1]});
    device.submit(encoder.finish());
    await expect(pending).rejects.toThrow('no longer current');
    expect(first.isCurrent()).toBe(false);
    expect(next.profile!.statistics).toBe(first.profile!.statistics);
    expect(next.groups!.columns[0].mean).toBe(first.groups!.columns[0].mean);
    expect(next.selection!.mask).toBe(first.selection!.mask);
    expect((await next.readProfile(0)).count).toBe(3);
    const updatedGroup = await next.readGroup(0, 0);
    expect(updatedGroup.mean).toBeCloseTo(3, 4);
    expect(updatedGroup.percentiles).toEqual([3, 4]);
    await expect(first.readProfile(0)).rejects.toThrow('no longer current');
    await expect(first.readGroup(0, 0)).rejects.toThrow('no longer current');
    await expect(next.readGroup(4, 0)).rejects.toThrow(RangeError);
    expect(reads).not.toHaveBeenCalled();
    const release = next.retain();
    session.destroy();
    expect(next.isCurrent()).toBe(false);
    expect(next.groups!.columns[0].mean!.destroyed).toBe(false);
    release();
    release();
    expect(next.groups!.columns[0].mean!.destroyed).toBe(true);
    expect(values.destroyed).toBe(false);
  } finally {
    vi.restoreAllMocks();
    session.destroy();
    for (const buffer of [values, groups, mask, timestamps]) buffer.destroy();
  }
}, 60000);

it('supports profile-only tables, rebinding and explicit inspection without group allocations', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Dataframe requires WebGPU');
  const usage = Buffer.STORAGE;
  const one = device.createBuffer({usage, data: new Float32Array([1, 2, 3, 4])});
  const two = device.createBuffer({usage, data: new Float32Array([2, 4, 6, 8])});
  const session = await createDataframeSession(device, {rowCount: 4, columnCount: 2});
  const allocate = vi.spyOn(device, 'createBuffer');
  try {
    const first = session.run({columns: [one, two]});
    expect(first.groups).toBeUndefined();
    expect(first.selection).toBeUndefined();
    expect(first.profile!.histogramBinCount).toBe(32);
    allocate.mockImplementationOnce(() => {
      throw new Error('Profile staging unavailable');
    });
    await expect(first.readProfile(1)).rejects.toThrow('Profile staging unavailable');
    expect((await first.readProfile(1)).mean).toBeCloseTo(5, 4);
    await expect(first.readProfile(2)).rejects.toThrow(RangeError);
    const second = session.run({columns: [two, one]});
    expect((await second.readProfile(1)).mean).toBeCloseTo(2.5, 4);
    expect(() => session.run({columns: [one]})).toThrow('columnCount');
    expect(() => session.run({columns: [one, two], groups: one})).toThrow('setup');
    expect(() => session.run({columns: [one, second.profile!.statistics]})).toThrow('non-aliasing');
    await expect(
      createDataframeSession(device, {rowCount: 4, columnCount: 5, groupCount: 2})
    ).rejects.toThrow('columnCount');
  } finally {
    allocate.mockRestore();
    session.destroy();
    one.destroy();
    two.destroy();
  }
}, 30000);

it('selects packed timestamps inside decimal endpoints and leaves unrepresentable point windows empty', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Dataframe requires WebGPU');
  const session = await createDataframeSession(device, {
    rowCount: 5,
    columnCount: 1,
    timeWindow: true
  });
  const timestamps = device.createBuffer({
    usage: Buffer.STORAGE,
    data: Float32Array.of(0.7, 0.7000000476837158, 1, 12.09999942779541, 12.1)
  });
  const input = {columns: [timestamps], timestamps};
  try {
    const selected = session.run({...input, window: [0.7, 12.1]});
    const mask = await selected.selection!.mask.readAsync();
    expect([...new Uint32Array(mask.buffer, mask.byteOffset, 5)]).toEqual([0, 1, 1, 1, 0]);
    const empty = session.run({...input, window: [0.7, 0.7]});
    const count = await empty.selection!.count.readAsync();
    expect(new DataView(count.buffer, count.byteOffset).getUint32(0, true)).toBe(0);
  } finally {
    session.destroy();
    timestamps.destroy();
  }
}, 30000);

it('reruns the same dataframe pipeline when a sparse histogram domain moves columns', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Dataframe requires WebGPU');
  const runtime = new PipelineRuntime(device);
  const setup = {rowCount: 3, columnCount: 2, histogramBinCount: 2};
  const columns = [Float32Array.of(2, 3, 4), Float32Array.of(6, 7, 8)].map(data =>
    device.createBuffer({data, usage: Buffer.STORAGE})
  );
  const bounds = [0, 10] as const;
  const second: NonNullable<DataframeInput['domains']> = [, bounds];
  const first: NonNullable<DataframeInput['domains']> = [bounds, ,];
  const observe = (domains: DataframeInput['domains']) =>
    runtime.observe(dataframePipeline, setup, {columns, domains}, 'onChange');
  const initial = observe(second);
  const unsubscribeInitial = initial.subscribe(() => {});
  let unsubscribeUpdated: (() => void) | undefined;
  async function readHistogram(observer: ReturnType<typeof observe>) {
    await vi.waitFor(() => expect(observer.getSnapshot().status).toBe('ready'), {timeout: 10000});
    const result = observer.getSnapshot().result!;
    const bytes = await result.profile!.histograms.readAsync();
    return [...new Uint32Array(bytes.buffer, bytes.byteOffset, 4)];
  }
  try {
    expect(await readHistogram(initial)).toEqual([1, 2, 0, 3]);
    unsubscribeInitial();
    const updated = observe(first);
    unsubscribeUpdated = updated.subscribe(() => {});
    expect(await readHistogram(updated)).toEqual([3, 0, 1, 2]);
  } finally {
    unsubscribeInitial();
    unsubscribeUpdated?.();
    columns.forEach(column => column.destroy());
  }
}, 30000);

it('shares grouped columns across views while a display change never resubmits the graph', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Dataframe requires WebGPU');
  const usage = Buffer.STORAGE;
  const values = device.createBuffer({usage, data: new Float32Array([1, 2, 3, 4])});
  const groups = device.createBuffer({usage, data: new Uint32Array([0, 0, 1, 1])});
  const container = document.createElement('div');
  const root = createRoot(container);
  const create = vi.spyOn(dataframePipeline, 'create');
  function display(measure: 'mean' | 'maximum', revision: number) {
    return createElement(Dataframe, {
      setup: {rowCount: 4, columnCount: 1, groupCount: 2, statistics: ['mean', 'maximum']},
      input: {columns: [values], groups, revision},
      children: ({result, error}) => {
        if (error) throw error;
        if (result?.profile) throw new Error('Unexpected profile allocation');
        return result?.groups?.columns[0][measure] ? measure + result.revision : null;
      }
    });
  }
  function render(measure: 'mean' | 'maximum', revision: number) {
    flushSync(() =>
      root.render(
        createElement(
          StrictMode,
          null,
          createElement(Analysis, {device}, display(measure, revision), display('mean', revision))
        )
      )
    );
  }
  try {
    render('mean', 0);
    await vi.waitFor(() => expect(container.textContent).toBe('mean1mean1'), {timeout: 20000});
    render('maximum', 0);
    expect(container.textContent).toBe('maximum1mean1');
    render('maximum', 1);
    await vi.waitFor(() => expect(container.textContent).toBe('maximum2mean2'));
    expect(create).toHaveBeenCalledOnce();
  } finally {
    root.unmount();
    create.mockRestore();
    values.destroy();
    groups.destroy();
  }
}, 30000);
