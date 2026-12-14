// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/// <reference lib="es2024.arraybuffer" />

import {Buffer} from '@luma.gl/core/api';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it, vi} from 'vitest';
import {acquireColumn, columnPipeline, markColumnDirty} from '../src/statistics/columns';

it('shares host uploads across sessions and pins downstream consumers through Deck teardown', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Resident columns require WebGPU');
  const values = new Float32Array([1, 2, 3]);
  const first = await columnPipeline.create(device, 3);
  const second = await columnPipeline.create(device, 3);
  const {buffer} = await first.run(values);
  const writes = vi.spyOn(buffer, 'write');
  expect((await second.run(values)).buffer).toBe(buffer);
  expect(writes).not.toHaveBeenCalled();
  const downstream = acquireColumn(device, buffer, 3);
  const release = downstream.retain();
  values[1] = 9;
  await first.run(values);
  expect(writes).toHaveBeenCalledOnce();
  expect(new Float32Array((await buffer.readAsync()).buffer)[1]).toEqual(9);
  await first.run(values.slice());
  values[2] = 12;
  expect((await first.run(values)).buffer).toBe(buffer);
  expect(writes).toHaveBeenCalledTimes(2);
  expect(new Float32Array((await buffer.readAsync()).buffer)[2]).toBe(12);
  second.destroy();
  first.destroy();
  downstream.release();
  downstream.release();
  expect(buffer.destroyed).toBe(false);
  release();
  release();
  expect(buffer.destroyed).toBe(true);
  expect(() => acquireColumn(device, buffer, 3)).toThrow('live buffer');
});

it('rejects a resized host view before refresh can write a partial column', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Resident columns require WebGPU');
  const storage = new ArrayBuffer(12, {maxByteLength: 16});
  const values = new Float32Array(storage);
  values.set([1, 2, 3]);
  const lease = acquireColumn(device, values, 3);
  try {
    const writes = vi.spyOn(lease.buffer, 'write');
    storage.resize(8);
    values[0] = 9;
    expect(() => lease.refresh()).toThrow('3 values');
    storage.resize(16);
    expect(() => lease.refresh()).toThrow('3 values');
    expect(writes).not.toHaveBeenCalled();
    storage.resize(12);
    lease.refresh();
    expect(writes).toHaveBeenCalledOnce();
  } finally {
    lease.release();
  }
});

it('refreshes a dirty column on the next binding and shares the refreshed upload', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Resident columns require WebGPU');
  const values = Float32Array.of(1, 2, 3);
  const first = acquireColumn(device, values, 3);
  const writes = vi.spyOn(first.buffer, 'write');
  try {
    values[0] = 9;
    markColumnDirty(values);
    const second = acquireColumn(device, values, 3);
    const third = acquireColumn(device, values, 3);
    try {
      expect(second.buffer).toBe(first.buffer);
      expect(third.buffer).toBe(first.buffer);
      expect(writes).toHaveBeenCalledOnce();
      expect(new Float32Array((await third.buffer.readAsync()).buffer)[0]).toBe(9);
    } finally {
      third.release();
      second.release();
    }
  } finally {
    first.release();
  }
});

it('borrows external storage without reading, rewriting or destroying it', async () => {
  const device = await getWebGPUTestDevice();
  if (!device) throw new Error('Resident columns require WebGPU');
  const buffer = device.createBuffer({byteLength: 12, usage: Buffer.STORAGE});
  try {
    const lease = acquireColumn(device, buffer, 3);
    expect(lease.buffer).toBe(buffer);
    lease.refresh();
    lease.release();
    expect(buffer.destroyed).toBe(false);
    expect(() => acquireColumn(device, new Float32Array(1), 3)).toThrow('3 values');
    expect(() => acquireColumn(device, buffer, 4)).toThrow('4 float32');
  } finally {
    buffer.destroy();
  }
});
