// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {CommandBuffer, Device} from '@luma.gl/core';
import {expect, test, vi} from 'vitest';
import {
  type CompiledGPUCommandGraph,
  GPUCommandGraph,
  GPUGraphFrameHistory
} from '@luma.gl/graph/api';
import {submitGPUCommandGraphWithTimings} from '../../src/computation-record/index';
import {createNullWebGPUDevice} from '../../src/testing/gpu-contributor-test-utils';

test.each([
  2048, 2049
])('respects the WebGPU query limit with %i passes plus copies', async count => {
  const device = createNullWebGPUDevice();
  vi.spyOn(device.features, 'has').mockImplementation(feature => feature === 'timestamp-query');
  const createQuerySet = vi.spyOn(device, 'createQuerySet');
  const nodes = Array.from({length: count}, (_, index) => ({
    type: index % 2 ? 'compute' : 'render',
    id: `pass-${index}`
  }));
  nodes.push({type: 'copy', id: 'snapshot'});
  const compiled = {
    stats: {nodeOrder: nodes.map(node => node.id)},
    preflight: {nodes},
    encode: vi.fn(() => ({canReadGPUTimings: true}))
  };
  try {
    const submission = submitGPUCommandGraphWithTimings(
      device,
      compiled as unknown as CompiledGPUCommandGraph,
      {parameters: undefined}
    );
    try {
      expect(compiled.encode).toHaveBeenCalledTimes(1);
      if (count === 2048) {
        expect(createQuerySet).toHaveBeenCalledExactlyOnceWith({type: 'timestamp', count: 4096});
        expect(submission.timestamped).toBe(true);
      } else {
        expect(createQuerySet).not.toHaveBeenCalled();
        expect(submission.timestamped).toBe(false);
        await expect(submission.readTimings()).resolves.toBeUndefined();
      }
    } finally {
      submission.destroy();
    }
  } finally {
    device.destroy();
  }
});

test.each([
  'encoding',
  'validation',
  'success'
] as const)('checked frame settles history and timing ownership on %s', async stage => {
  const device = createNullWebGPUDevice();
  const history = new GPUGraphFrameHistory<number>(device, [], 0);
  const failure = new Error(`${stage} failed`);
  const querySet = device.createQuerySet({type: 'timestamp', count: 2});
  vi.spyOn(device.features, 'has').mockImplementation(feature => feature === 'timestamp-query');
  vi.spyOn(device, 'createQuerySet').mockReturnValue(querySet);
  const submitChecked = vi.fn(async (commands: CommandBuffer) => {
    if (stage === 'validation') throw failure;
    device.submit(commands);
  });
  Object.assign(device, {submitChecked});
  const graph = new GPUCommandGraph(device);
  graph.addCopyPass({
    id: 'record-history',
    requiresFrame: true,
    compile: () => ({
      encode: ({frame, commandEncoder}) => {
        if (!frame) throw new Error('Missing graph frame');
        expect(frame.commandEncoder).toBe(commandEncoder);
        expect(commandEncoder).not.toBe(device.commandEncoder);
        expect(commandEncoder.getTimeProfilingQuerySet()).toBe(querySet);
        history.beginFrame(frame, 1);
        if (stage === 'encoding') throw failure;
      }
    })
  });
  const compiled = graph.compile();
  try {
    const pending = submitGPUCommandGraphWithTimings(
      device,
      compiled,
      {parameters: undefined},
      {checked: true}
    );
    expect(history.previousState).toBe(0);
    if (stage === 'success') {
      const submission = await pending;
      expect(history.previousState).toBe(1);
      expect(querySet.destroyed).toBe(false);
      // Copy-only graphs do not write timestamp pairs.
      await expect(submission.readTimings()).resolves.toBeUndefined();
    } else {
      await expect(pending).rejects.toBe(failure);
      expect(history.previousState).toBe(0);
    }
    expect(submitChecked).toHaveBeenCalledTimes(stage === 'encoding' ? 0 : 1);
    expect(querySet.destroyed).toBe(true);
    expect(device.commandEncoder.destroyed).toBe(false);
    expect(() => history.invalidate()).not.toThrow();
  } finally {
    compiled.destroy();
    if (!querySet.destroyed) querySet.destroy();
    device.destroy();
  }
});

test('overlapping rejected frames retry every live query set on the next timed submission', async () => {
  const device = createNullWebGPUDevice();
  vi.spyOn(device.features, 'has').mockImplementation(feature => feature === 'timestamp-query');
  const rejectedQueries = [0, 1].map(() => {
    const querySet = device.createQuerySet({type: 'timestamp', count: 2});
    vi.spyOn(querySet, 'destroy').mockImplementationOnce(() => {
      throw new Error('cleanup refused');
    });
    return querySet;
  });
  vi.spyOn(device, 'createQuerySet')
    .mockReturnValueOnce(rejectedQueries[0])
    .mockReturnValueOnce(rejectedQueries[1]);
  const failure = new Error('queue rejected submission');
  Object.assign(device, {submitChecked: vi.fn().mockRejectedValue(failure)});
  const graph = new GPUCommandGraph(device);
  graph.addCopyPass({id: 'copy', compile: () => ({encode() {}})});
  const compiled = graph.compile();
  try {
    const pending = rejectedQueries.map(() =>
      submitGPUCommandGraphWithTimings(device, compiled, {parameters: undefined}, {checked: true})
    );
    for (const submission of pending) {
      await expect(submission).rejects.toMatchObject({cause: failure});
    }
    expect(rejectedQueries.map(querySet => querySet.destroyed)).toEqual([false, false]);
    submitGPUCommandGraphWithTimings(device, compiled, {parameters: undefined}).destroy();
    expect(rejectedQueries.map(querySet => querySet.destroyed)).toEqual([true, true]);
  } finally {
    compiled.destroy();
    for (const querySet of rejectedQueries) if (!querySet.destroyed) querySet.destroy();
    device.destroy();
  }
});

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
