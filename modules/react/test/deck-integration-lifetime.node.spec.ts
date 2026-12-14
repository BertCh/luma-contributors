// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core/api';
import {type CompiledGPUGraph, GPUVector} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {defineGraphPipeline} from '../src/core/logical-graph';

type Outputs = {value: GPUVector<'float32'>};

const device = {isLost: false} as Device;

function pendingFailure() {
  let reject = (_cause: unknown) => {};
  const promise = new Promise<never>((_resolve, fail) => {
    reject = fail;
  });
  return {promise, reject};
}

function createSession(run: CompiledGPUGraph<Outputs>['run'], destroy: () => void) {
  return defineGraphPipeline({
    compile: () =>
      ({device, supportsCallerOwnedEncoding: true, run, destroy}) as CompiledGPUGraph<Outputs>,
    inputs: () => ({})
  }).create(device, undefined);
}

function createOutput(readAsync?: Buffer['readAsync']) {
  return new GPUVector({
    type: 'buffer',
    name: 'readback-result',
    format: 'float32',
    length: 1,
    buffer: {byteLength: 4, readAsync} as Buffer
  });
}

it('preserves a pending graph rejection when retirement also fails', async () => {
  const pending = pendingFailure();
  const executionError = new Error('graph execution failed');
  const cleanupError = new Error('compiled graph disposal failed');
  const vector = createOutput();
  const run = vi
    .fn<CompiledGPUGraph<Outputs>['run']>()
    .mockResolvedValueOnce({value: vector})
    .mockReturnValueOnce(pending.promise);
  const destroy = vi.fn(() => {
    throw cleanupError;
  });
  const session = await createSession(run, destroy);
  await session.run(undefined);
  const execution = session.run(undefined);
  const rejected = expect(execution).rejects.toMatchObject({
    cause: executionError,
    errors: [executionError, expect.objectContaining({errors: [cleanupError]})]
  });

  session.destroy();
  expect(destroy).not.toHaveBeenCalled();
  expect(vector.destroyed).toBe(false);
  pending.reject(executionError);
  await rejected;
  session.destroy();
  expect(destroy).toHaveBeenCalledOnce();
  expect(vector.destroyed).toBe(true);
});

it('preserves a row read rejection when its final storage release also fails', async () => {
  const pending = pendingFailure();
  const readError = new Error('row read failed');
  const cleanupError = new Error('vector disposal failed');
  const readAsync = vi.fn(() => pending.promise);
  const vector = createOutput(readAsync);
  const destroyVector = vector.destroy.bind(vector);
  const cleanup = vi.spyOn(vector, 'destroy').mockImplementation(() => {
    destroyVector();
    throw cleanupError;
  });
  const destroy = vi.fn();
  const session = await createSession(async () => ({value: vector}), destroy);
  const result = await session.run(undefined);
  const read = result.readRow('value', 0);
  const rejected = expect(read).rejects.toMatchObject({
    cause: readError,
    errors: [
      readError,
      expect.objectContaining({errors: [expect.objectContaining({errors: [cleanupError]})]})
    ]
  });

  session.destroy();
  expect(cleanup).not.toHaveBeenCalled();
  pending.reject(readError);
  await rejected;
  expect(readAsync).toHaveBeenCalledExactlyOnceWith(0, 4);
  expect(vector.destroyed).toBe(true);
  expect(cleanup).toHaveBeenCalledOnce();
  expect(destroy).toHaveBeenCalledOnce();
});
