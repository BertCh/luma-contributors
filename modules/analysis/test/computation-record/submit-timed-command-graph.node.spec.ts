// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {expect, test, vi} from 'vitest';
import type {CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {submitGPUCommandGraphWithTimings} from '../../src/computation-record/index';
import {createNullWebGPUDevice} from '../../src/testing/gpu-contributor-test-utils';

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
  'inside finish',
  'after submit'
] as const)('LUMA-117: releases the timestamp query set when encoder teardown throws %s', stage => {
  const resourceDevice = createNullWebGPUDevice();
  const querySet = resourceDevice.createQuerySet({type: 'timestamp', count: 2});
  const failure = new Error('encoder teardown failed');
  const commandBuffer = {};
  const submit = vi.fn();
  const destroyEncoder = vi.fn().mockImplementationOnce(() => {
    throw failure;
  });
  const device = {
    features: new Set(['timestamp-query']),
    createQuerySet: () => querySet,
    createCommandEncoder: () => ({
      finish: () => {
        // WebGPU destroys the encoder before returning the command buffer to the caller.
        if (stage === 'inside finish') destroyEncoder();
        return commandBuffer;
      },
      destroy: destroyEncoder
    }),
    submit
  } as unknown as Device;
  const compiled = {
    stats: {nodeOrder: ['first']},
    encode: () => ({canReadGPUTimings: true})
  } as unknown as CompiledGPUCommandGraph;
  try {
    const run = vi.fn(() =>
      submitGPUCommandGraphWithTimings(device, compiled, {parameters: undefined})
    );
    expect(run).toThrow(failure);
    expect(run.mock.results[0].value).toBe(failure);
    if (stage === 'inside finish') {
      expect(submit).not.toHaveBeenCalled();
      expect(destroyEncoder).toHaveBeenCalledTimes(2);
    } else {
      expect(submit).toHaveBeenCalledExactlyOnceWith(commandBuffer);
      expect(destroyEncoder).toHaveBeenCalledTimes(1);
    }
    expect(querySet.destroyed).toBe(true);
  } finally {
    if (!querySet.destroyed) querySet.destroy();
    resourceDevice.destroy();
  }
});

test.each([
  'encoder creation',
  'encoding'
] as const)('preserves the %s error and releases a query set whose first teardown was refused', stage => {
  const resourceDevice = createNullWebGPUDevice();
  const querySet = resourceDevice.createQuerySet({type: 'timestamp', count: 2});
  const replacement = resourceDevice.createQuerySet({type: 'timestamp', count: 2});
  const primaryFailure = new Error(`${stage} failed`);
  const encoderCleanupFailure = new Error('encoder cleanup failed');
  const queryCleanupFailure = new Error('query set cleanup temporarily refused');
  const release = vi.spyOn(querySet, 'destroy').mockImplementationOnce(() => {
    throw queryCleanupFailure;
  });
  const createQuerySet = vi
    .fn(() => {
      expect(querySet.destroyed).toBe(true);
      return replacement;
    })
    .mockReturnValueOnce(querySet);
  const destroyEncoder = vi.fn();
  const createCommandEncoder = vi.fn(() => ({finish: () => ({}), destroy: destroyEncoder}));
  const encode = vi.fn(() => ({canReadGPUTimings: false}));
  if (stage === 'encoder creation') {
    createCommandEncoder.mockImplementationOnce(() => {
      throw primaryFailure;
    });
  } else {
    encode.mockImplementationOnce(() => {
      throw primaryFailure;
    });
    destroyEncoder.mockImplementationOnce(() => {
      throw encoderCleanupFailure;
    });
  }
  const device = {
    features: new Set(['timestamp-query']),
    createQuerySet,
    createCommandEncoder,
    submit: vi.fn()
  } as unknown as Device;
  const compiled = {
    stats: {nodeOrder: ['first']},
    encode
  } as unknown as CompiledGPUCommandGraph;
  try {
    const run = vi.fn(() =>
      submitGPUCommandGraphWithTimings(device, compiled, {parameters: undefined})
    );
    expect(run).toThrow(AggregateError);
    const failure = run.mock.results[0].value as AggregateError;
    expect(failure.cause).toBe(primaryFailure);
    const expectedErrors =
      stage === 'encoder creation'
        ? [primaryFailure, queryCleanupFailure]
        : [primaryFailure, encoderCleanupFailure, queryCleanupFailure];
    expect(failure.errors).toHaveLength(expectedErrors.length);
    for (const [index, error] of expectedErrors.entries()) {
      expect(failure.errors[index]).toBe(error);
    }
    expect(querySet.destroyed).toBe(false);
    expect(release).toHaveBeenCalledTimes(1);

    run().destroy();
    expect(querySet.destroyed).toBe(true);
    expect(release).toHaveBeenCalledTimes(2);
    expect(createQuerySet).toHaveBeenCalledTimes(2);
    expect(replacement.destroyed).toBe(true);
  } finally {
    if (!querySet.destroyed) querySet.destroy();
    if (!replacement.destroyed) replacement.destroy();
    resourceDevice.destroy();
  }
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
