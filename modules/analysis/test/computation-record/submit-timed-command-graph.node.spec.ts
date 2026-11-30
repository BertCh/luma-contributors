// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {expect, test, vi} from 'vitest';
import type {CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {submitGPUCommandGraphWithTimings} from '../../src/computation-record/index';

test('DPC-127: the timestamp query set is destroyed when encoder creation throws', () => {
  let destroyCount = 0;
  const device = {
    features: new Set(['timestamp-query']),
    createQuerySet: () => ({
      destroy: () => {
        destroyCount++;
      }
    }),
    createCommandEncoder: () => {
      throw new Error('encoder creation failed');
    }
  } as unknown as Device;
  const compiled = {stats: {nodeOrder: ['a']}} as never;
  expect(() => submitGPUCommandGraphWithTimings(device, compiled, {} as never)).toThrow(
    'encoder creation failed'
  );
  expect(destroyCount).toBe(1);
});

test.each([
  'success',
  'unavailable',
  'rejected'
] as const)('timed submission owns its query set through a %s timing read', async result => {
  const timingReport = {nodes: []};
  const readTimings = vi.fn(async () => {
    if (result === 'rejected') throw new Error('timing read failed');
    return timingReport;
  });
  const querySet = {destroy: vi.fn()};
  const commandBuffer = {};
  const encoder = {finish: vi.fn(() => commandBuffer), destroy: vi.fn()};
  const device = {
    features: new Set(result === 'unavailable' ? [] : ['timestamp-query']),
    createQuerySet: vi.fn(() => querySet),
    createCommandEncoder: vi.fn(() => encoder),
    submit: vi.fn()
  };
  const compiled = {
    stats: {nodeOrder: ['first']},
    encode: vi.fn(() => ({canReadGPUTimings: true, readTimings}))
  };
  const options = {parameters: undefined};
  const submission = submitGPUCommandGraphWithTimings(
    device as unknown as Device,
    compiled as unknown as CompiledGPUCommandGraph,
    options
  );
  expect(compiled.encode).toHaveBeenCalledExactlyOnceWith(encoder, options);
  expect(device.submit).toHaveBeenCalledExactlyOnceWith(commandBuffer);
  expect(encoder.destroy).toHaveBeenCalledTimes(1);
  expect(querySet.destroy).not.toHaveBeenCalled();
  expect(submission.timestamped).toBe(result !== 'unavailable');
  if (result === 'unavailable') {
    expect(device.createQuerySet).not.toHaveBeenCalled();
    expect(device.createCommandEncoder).toHaveBeenCalledExactlyOnceWith({});
    await expect(submission.readTimings()).resolves.toBeUndefined();
    expect(readTimings).not.toHaveBeenCalled();
  } else {
    expect(device.createQuerySet).toHaveBeenCalledExactlyOnceWith({type: 'timestamp', count: 2});
    expect(device.createCommandEncoder).toHaveBeenCalledExactlyOnceWith({
      timeProfilingQuerySet: querySet
    });
    if (result === 'rejected') {
      await expect(submission.readTimings()).rejects.toThrow('timing read failed');
    } else {
      await expect(submission.readTimings()).resolves.toBe(timingReport);
    }
    expect(readTimings).toHaveBeenCalledTimes(1);
    expect(querySet.destroy).toHaveBeenCalledTimes(1);
  }
  submission.destroy();
  expect(querySet.destroy).toHaveBeenCalledTimes(result === 'unavailable' ? 0 : 1);
});
