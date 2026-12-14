// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {createElement} from 'react';
import {flushSync} from 'react-dom';
import {createRoot} from 'react-dom/client';
import {expect, test, vi} from 'vitest';
import {LinkedInspector} from '../src/inspection';
import {provideSharedDevice} from '../src/workspace/processing/gpu/device';
import {hasBrushMask, rememberBrushMask} from '../src/inspection/brush-mask';
import {createInspectorSession} from '../src/inspection/profile-session';
import {createMapRangeSession} from '../src/workspace/gpu-filter';

test('inspector borrows current brush masks, maps only a summary and handles stale snapshots', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Inspector requires WebGPU.');
  const values = [NaN, -10, 1, 2, 4, 5, 16777216, 16777218];
  const brush = await createMapRangeSession(device, {values});
  const createBuffer = vi.spyOn(device, 'createBuffer');
  const signal = new AbortController().signal;
  const session = await createInspectorSession(device, Float32Array.from(values));
  try {
    const first = brush.run({minimum: 1, maximum: 5});
    const rows = Array.from(await first.readRows());
    rememberBrushMask(rows, values, first);
    expect(hasBrushMask(rows)).toBe(true);
    const reads = vi.spyOn(first.mask, 'readAsync');
    const retain = vi.spyOn(first, 'retain');
    const submitted = vi.spyOn(device, 'submit');
    const result = await session.read(rows, signal);
    expect(result).toMatchObject({
      count: 4,
      missingCount: 0,
      min: 1,
      max: 5,
      mean: 3,
      median: 3,
      firstQuartile: 1.75,
      thirdQuartile: 4.25,
      interquartileRange: 2.5
    });
    expect(result.standardDeviation).toBeCloseTo(Math.sqrt(2.5), 5);
    expect(retain).toHaveBeenCalledOnce();
    expect(reads).not.toHaveBeenCalled();
    expect(submitted).toHaveBeenCalledOnce();
    const allocations = () =>
      createBuffer.mock.calls.flatMap(([props]) =>
        'id' in props && props.id?.startsWith('inspector-') ? [props] : []
      );
    expect(allocations().some(props => props.id === 'inspector-row-mask')).toBe(false);
    const staging = allocations().filter(props => props.id === 'inspector-summary');
    expect(staging).toHaveLength(1);
    expect(staging[0].byteLength).toBe(68);
    brush.run({minimum: 100});
    expect(hasBrushMask(rows)).toBe(false);
    expect(await session.read(rows, signal)).toEqual(result);
    expect(retain).toHaveBeenCalledOnce();
    const maskIndex = createBuffer.mock.calls.findIndex(
      ([props]) => 'id' in props && props.id === 'inspector-row-mask'
    );
    const maskWrite = vi.spyOn(createBuffer.mock.results[maskIndex].value, 'write');
    expect(await session.read(rows, signal)).toEqual(result);
    expect(maskWrite).not.toHaveBeenCalled();
    expect(await session.read([0, 6, 7], signal)).toMatchObject({
      count: 2,
      missingCount: 1,
      min: 16777216,
      max: 16777218,
      median: 16777217,
      firstQuartile: 16777216.5,
      thirdQuartile: 16777217.5
    });
    const [empty, single] = await Promise.all([
      session.read([], signal),
      session.read([4], signal)
    ]);
    expect(empty).toMatchObject({count: 0, missingCount: 0, median: NaN});
    expect(single).toMatchObject({count: 1, min: 4, max: 4, median: 4});
    await expect(session.read(rows, AbortSignal.abort())).rejects.toMatchObject({
      name: 'AbortError'
    });
    await expect(session.read([0, 0], signal)).rejects.toThrow(/distinct/);
    expect(allocations().filter(props => props.id === 'inspector-row-mask')).toHaveLength(1);
    expect(allocations().filter(props => props.id === 'inspector-values')).toHaveLength(1);
    await session.destroy();
    await expect(session.read(rows, signal)).rejects.toThrow(/unavailable/);
  } finally {
    vi.restoreAllMocks();
    await session.destroy();
    brush.destroy();
  }
}, 60000);

test('withdrawal during profile compilation settles the host summary before GPU setup completes', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Inspector requires WebGPU.');
  const withdraw = provideSharedDevice(device);
  const values = new Float32Array(65536);
  const rows = Array.from(values.keys());
  const host = document.createElement('div');
  const root = createRoot(host);
  const original = GPUCommandGraph.prototype.compileAsync;
  let finish!: () => void;
  const held = new Promise<void>(resolve => {
    finish = resolve;
  });
  const started = vi.fn();
  const compile = vi
    .spyOn(GPUCommandGraph.prototype, 'compileAsync')
    .mockImplementation(async function (this: GPUCommandGraph<unknown>, options) {
      if (this.id === 'linked-inspector') {
        started();
        await held;
      }
      return original.call(this, options);
    });
  const allocations = vi.spyOn(device, 'createBuffer');
  try {
    flushSync(() =>
      root.render(
        createElement(LinkedInspector, {
          columns: [{key: 'Value', values}],
          field: 'Value',
          labels: [],
          rows,
          rowsWithoutRange: rows,
          range: null,
          selected: null,
          breaks: [],
          colors: ['blue'],
          onRangeChange() {},
          onSelect() {},
          onHover() {}
        })
      )
    );
    await vi.waitFor(() => expect(started).toHaveBeenCalledOnce());
    const index = allocations.mock.calls.findIndex(
      ([props]) => 'id' in props && props.id === 'inspector-values'
    );
    const buffer = allocations.mock.results[index].value;
    withdraw();
    await vi.waitFor(() => expect(host.querySelector('dd[title="65536"]')).not.toBeNull());
    expect(buffer.destroyed).toBe(false);
    finish();
    await vi.waitFor(() => expect(buffer.destroyed).toBe(true), {timeout: 20000});
    expect(device.isLost).toBe(false);
    expect(host.textContent).not.toContain('WebGPU');
  } finally {
    finish();
    root.unmount();
    withdraw();
    compile.mockRestore();
    allocations.mockRestore();
  }
}, 60000);

test('LinkedInspector updates the selected population without replacing its reference quantiles', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Inspector requires WebGPU.');
  provideSharedDevice(device);
  const container = document.createElement('div');
  document.body.appendChild(container);
  const root = createRoot(container);
  const values = Float64Array.from({length: 131072}, (_, index) => index);
  const rowsWithoutRange = Array.from(values);
  const onRangeChange = vi.fn();
  const render = (rows: readonly number[]) =>
    flushSync(() => {
      root.render(
        createElement(LinkedInspector, {
          columns: [{key: 'Value', values}],
          field: 'Value',
          labels: [],
          rows,
          rowsWithoutRange,
          range: null,
          selected: null,
          breaks: [],
          colors: ['blue'],
          onRangeChange,
          onSelect() {},
          onHover() {}
        })
      );
    });
  function median() {
    return [...container.querySelectorAll('dt')]
      .find(element => element.textContent === 'Median')
      ?.nextElementSibling?.getAttribute('title');
  }
  function bounds() {
    return Array.from(
      container.querySelectorAll('[aria-label="Value range filters"] button strong'),
      element => element.textContent
    );
  }
  try {
    render(rowsWithoutRange);
    await vi.waitFor(() => expect(median()).toBe('65535.5'), {timeout: 20000});
    expect(container.textContent).toContain('WebGPU');
    const quartiles = container.querySelectorAll<HTMLButtonElement>('[role=tab]')[2];
    flushSync(() => quartiles.click());
    const original = bounds();
    expect(original).toHaveLength(4);
    render([0, 1, 2]);
    render(rowsWithoutRange.slice(0, 65536));
    await vi.waitFor(() => expect(median()).toBe('32767.5'), {timeout: 10000});
    await vi.waitFor(() =>
      expect(container.querySelector('[aria-label="Value range filters"]')).not.toBeNull()
    );
    expect(container.textContent).toContain('WebGPU');
    expect(median()).toBe('32767.5');
    expect(bounds()).toEqual(original);
    container
      .querySelector<HTMLButtonElement>('[aria-label="Value range filters"] button')!
      .click();
    expect(onRangeChange).toHaveBeenLastCalledWith([0, 32767.75]);
  } finally {
    root.unmount();
    container.remove();
    provideSharedDevice(null);
  }
}, 60000);

test('an exact high outlier remains selectable after profiling and after live loan withdrawal', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Inspector requires WebGPU.');
  const withdraw = provideSharedDevice(device);
  const container = document.createElement('div');
  document.body.append(container);
  const root = createRoot(container);
  const maximum = 2.5 * 2 ** 36;
  const values = new Float32Array(65_537);
  values.fill(2 ** -20, 0, 32_768);
  values.fill(2 ** 36, 32_768, values.length - 1);
  values[values.length - 1] = maximum;
  const rows = Array.from(values.keys());
  const onRangeChange = vi.fn();
  const outlierButton = () =>
    [...container.querySelectorAll('button')].find(button =>
      button.textContent?.startsWith('High outliers (1)')
    );
  try {
    flushSync(() =>
      root.render(
        createElement(LinkedInspector, {
          columns: [{key: 'Value', values}],
          field: 'Value',
          labels: [],
          rows,
          rowsWithoutRange: rows,
          range: null,
          selected: null,
          breaks: [],
          colors: ['blue'],
          onRangeChange,
          onSelect() {},
          onHover() {}
        })
      )
    );
    flushSync(() => container.querySelectorAll<HTMLButtonElement>('[role=tab]')[2].click());
    await vi.waitFor(() => expect(container.textContent).toContain('WebGPU'), {timeout: 20000});
    expect(outlierButton()).toBeDefined();
    outlierButton()!.click();
    expect(onRangeChange).toHaveBeenLastCalledWith([maximum, maximum]);
    withdraw();
    await vi.waitFor(() => {
      expect(container.textContent).not.toContain('WebGPU');
      const median = [...container.querySelectorAll('dt')].find(
        element => element.textContent === 'Median'
      )?.nextElementSibling;
      expect(median?.getAttribute('title')).toBe(String(2 ** 36));
      expect(outlierButton()).toBeDefined();
    });
    onRangeChange.mockClear();
    outlierButton()!.click();
    expect(onRangeChange).toHaveBeenCalledExactlyOnceWith([maximum, maximum]);
    expect(device.isLost).toBe(false);
  } finally {
    root.unmount();
    container.remove();
    withdraw();
  }
}, 60000);
