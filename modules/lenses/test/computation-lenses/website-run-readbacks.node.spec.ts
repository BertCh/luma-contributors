// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {expect, test} from 'vitest';
import {RunReadbacks} from '../../../../website/src/gpu/runs/run-readbacks';

class MemoryBuffer {
  destroyed = false;
  readonly bytes: Uint8Array;

  constructor(
    readonly device: Device,
    readonly byteLength: number,
    readonly usage: number
  ) {
    this.bytes = new Uint8Array(byteLength);
  }

  readAsync(offset = 0, length = this.byteLength - offset): Promise<Uint8Array> {
    return Promise.resolve(this.bytes.slice(offset, offset + length));
  }

  destroy(): void {
    this.destroyed = true;
  }
}

type Copy = {
  sourceBuffer: MemoryBuffer;
  destinationBuffer: MemoryBuffer;
  sourceOffset: number;
  destinationOffset: number;
  size: number;
};

function makeReadbackDevice(maxBufferSize = 64) {
  const submissions: Copy[][] = [];
  const maps: {buffer: MemoryBuffer; resolve(): void; reject(error: Error): void}[] = [];
  const device = {
    limits: {maxBufferSize},
    lost: new Promise<never>(() => {}),
    createBuffer: ({byteLength, usage}: {byteLength: number; usage: number}) => {
      const buffer = new MemoryBuffer(device, byteLength, usage);
      buffer.readAsync = (offset = 0, length = byteLength - offset) =>
        new Promise<Uint8Array>((resolve, reject) => {
          maps.push({
            buffer,
            resolve: () => resolve(buffer.bytes.slice(offset, offset + length)),
            reject
          });
        });
      return buffer;
    },
    createCommandEncoder: () => {
      const copies: Copy[] = [];
      return {
        copyBufferToBuffer: (copy: Copy) => copies.push(copy),
        finish: () => copies,
        destroy: () => {}
      };
    },
    submit: (copies: Copy[]) => {
      submissions.push(copies);
      for (const copy of copies) {
        copy.destinationBuffer.bytes.set(
          copy.sourceBuffer.bytes.subarray(copy.sourceOffset, copy.sourceOffset + copy.size),
          copy.destinationOffset
        );
      }
    }
  } as unknown as Device;
  return {device, submissions, maps};
}

function source(device: Device, bytes: number[], usage = Buffer.COPY_SRC) {
  const memory = new MemoryBuffer(device, bytes.length, usage);
  memory.bytes.set(bytes);
  return {memory, buffer: memory as unknown as Buffer};
}

test('run readback packs distinct requests in arrival order and isolates cached bytes', async () => {
  const {device, submissions, maps} = makeReadbackDevice();
  const readbacks = new RunReadbacks(device);
  const first = source(device, [1, 2, 3, 4, 11, 12, 13, 14, 21, 22, 23, 24]);
  const second = source(device, [31, 32, 33, 34, 41, 42, 43, 44]);
  try {
    await expect(readbacks.capture()(first)).rejects.toThrow('current settled execution');
    readbacks.settle();
    const read = readbacks.capture();
    const pending = Promise.all([
      read(first, 4, 4),
      read(second),
      read(first, 4, 4),
      read(first, 0, 4)
    ]);
    await Promise.resolve();
    expect(submissions).toHaveLength(1);
    expect(maps).toHaveLength(1);
    expect(
      submissions[0].map(copy => [copy.sourceOffset, copy.destinationOffset, copy.size])
    ).toEqual([
      [4, 0, 4],
      [0, 4, 8],
      [0, 12, 4]
    ]);
    maps[0].resolve();
    const results = await pending;
    expect(results).toEqual([
      await first.memory.readAsync(4, 4),
      await second.memory.readAsync(),
      await first.memory.readAsync(4, 4),
      await first.memory.readAsync(0, 4)
    ]);
    results[0][0] = 0;
    expect(results[2][0]).toBe(11);
    expect((await read(first, 4, 4))[0]).toBe(11);
    expect(submissions).toHaveLength(1);
    await expect(read(first, 2, 4)).rejects.toThrow(
      'byteOffset and byteLength must be word-aligned'
    );
    await expect(read(first, 8, 8)).rejects.toThrow('within the buffer');
    expect(await read(first, 12, 0)).toEqual(new Uint8Array(0));
  } finally {
    readbacks.destroy();
  }
});

test('run readback releases rejected slots and retries in the same execution', async () => {
  const {device, submissions, maps} = makeReadbackDevice();
  const readbacks = new RunReadbacks(device);
  const input = source(device, [1, 2, 3, 4]);
  try {
    readbacks.settle();
    const read = readbacks.capture();
    const rejected = expect(read(input)).rejects.toThrow('mapping failed');
    await Promise.resolve();
    maps[0].reject(new Error('mapping failed'));
    await rejected;
    const retry = read(input);
    await Promise.resolve();
    expect(submissions).toHaveLength(2);
    maps[1].resolve();
    expect(await retry).toEqual(await input.memory.readAsync());
    const another = read(source(device, [5, 6, 7, 8]));
    await Promise.resolve();
    expect(maps[2].buffer).toBe(maps[0].buffer);
    maps[2].resolve();
    expect(await another).toEqual(Uint8Array.of(5, 6, 7, 8));
  } finally {
    readbacks.destroy();
  }
});

test('run readback discards old request results after restart or disposal during mapping', async () => {
  const {device, submissions, maps} = makeReadbackDevice();
  const readbacks = new RunReadbacks(device);
  const input = source(device, [1, 2, 3, 4]);
  readbacks.settle();
  const oldRead = readbacks.capture();
  const superseded = expect(oldRead(input)).rejects.toThrow('execution was superseded');
  await Promise.resolve();
  readbacks.restart();
  await superseded;
  input.memory.bytes[0] = 19;
  readbacks.settle();
  const read = readbacks.capture();
  await expect(oldRead(input)).rejects.toThrow('current settled execution');
  const next = read(input);
  await Promise.resolve();
  expect(maps[1].buffer).not.toBe(maps[0].buffer);
  maps[1].resolve();
  expect(await next).toEqual(Uint8Array.of(19, 2, 3, 4));
  maps[0].resolve();
  await Promise.resolve();
  expect(await read(input)).toEqual(Uint8Array.of(19, 2, 3, 4));

  readbacks.settle();
  const disposed = expect(readbacks.capture()(input)).rejects.toThrow('disposed');
  await Promise.resolve();
  readbacks.destroy();
  await disposed;
  expect(maps[2].buffer.destroyed).toBe(false);
  maps[2].resolve();
  await Promise.resolve();
  expect(maps[2].buffer.destroyed).toBe(true);
  await expect(readbacks.capture()(input)).rejects.toThrow('disposed');
  expect(submissions).toHaveLength(3);
});

test('run readback splits oversized batches and leaves individual reads available', async () => {
  const {device, submissions, maps} = makeReadbackDevice(8);
  const readbacks = new RunReadbacks(device);
  try {
    readbacks.settle();
    const read = readbacks.capture();
    const first = source(device, [1, 2, 3, 4, 5, 6, 7, 8]);
    const second = source(device, [9, 10, 11, 12]);
    const individual = source(device, [13, 14, 15, 16], Buffer.MAP_READ);
    const pending = Promise.all([read(first), read(second), read(individual)]);
    await Promise.resolve();
    expect(submissions.map(copies => copies.map(copy => copy.destinationOffset))).toEqual([
      [0],
      [0]
    ]);
    maps.forEach(map => map.resolve());
    expect(await pending).toEqual([first, second, individual].map(input => input.memory.bytes));
  } finally {
    readbacks.destroy();
  }
});

test('a render-only buffer can be sampled again within the same execution', async () => {
  const {device, maps} = makeReadbackDevice();
  const readbacks = new RunReadbacks(device);
  const input = source(device, [1, 2, 3, 4]);
  try {
    readbacks.settle();
    const read = readbacks.capture({cache: false});
    const before = read(input);
    await Promise.resolve();
    maps[0].resolve();
    expect((await before)[0]).toBe(1);
    input.memory.bytes[0] = 5;
    const after = read(input);
    await Promise.resolve();
    maps[1].resolve();
    expect((await after)[0]).toBe(5);
  } finally {
    readbacks.destroy();
  }
});

test('disjoint ranges of one mappable source share one native map', async () => {
  const {device, submissions} = makeReadbackDevice();
  const input = source(
    device,
    [1, 2, 3, 4, 11, 12, 13, 14, 21, 22, 23, 24, 31, 32, 33, 34],
    Buffer.MAP_READ | Buffer.COPY_DST
  );
  const nativeMaps: number[][] = [];
  const mapping: {finish?: () => void} = {};
  input.memory.readAsync = async (offset = 0, length = input.memory.byteLength) => {
    if (mapping.finish) throw new Error('native mapping already pending');
    nativeMaps.push([offset, length]);
    return new Promise<Uint8Array>(resolve => {
      mapping.finish = () => {
        mapping.finish = undefined;
        resolve(input.memory.bytes.slice(offset, offset + length));
      };
    });
  };
  const readbacks = new RunReadbacks(device);
  try {
    readbacks.settle();
    const read = readbacks.capture();
    const simultaneous = Promise.all([read(input, 0, 4), read(input, 8, 4)]);
    const checked = expect(simultaneous).resolves.toEqual([
      Uint8Array.of(1, 2, 3, 4),
      Uint8Array.of(21, 22, 23, 24)
    ]);
    await Promise.resolve();
    expect(nativeMaps).toEqual([[0, 12]]);

    // A later turn must wait for the outstanding native map of this source.
    const subsequent = read(input, 12, 4);
    await Promise.resolve();
    expect(nativeMaps).toEqual([[0, 12]]);
    mapping.finish?.();
    await checked;
    expect(nativeMaps).toEqual([
      [0, 12],
      [12, 4]
    ]);
    mapping.finish?.();
    expect(await subsequent).toEqual(Uint8Array.of(31, 32, 33, 34));
    expect(submissions).toHaveLength(0);
  } finally {
    mapping.finish?.();
    readbacks.destroy();
  }
});

test('foreign or unreadable inputs fail independently of a valid staged copy', async () => {
  const {device, submissions, maps} = makeReadbackDevice();
  const otherDevice = makeReadbackDevice().device;
  const foreign = source(otherDevice, [1, 2, 3, 4]);
  const unreadable = source(device, [5, 6, 7, 8], Buffer.STORAGE);
  const local = source(device, [9, 10, 11, 12]);
  const readbacks = new RunReadbacks(device);
  try {
    readbacks.settle();
    const read = readbacks.capture();
    const invalid = Promise.all([
      expect(read(foreign)).rejects.toThrow('must belong to the run device'),
      expect(read(unreadable)).rejects.toThrow('must have MAP_READ or COPY_SRC usage')
    ]);
    const valid = read(local);
    await invalid;
    expect(submissions).toHaveLength(1);
    expect(submissions[0].map(copy => copy.sourceBuffer)).toEqual([local.memory]);
    maps[0].resolve();
    expect(await valid).toEqual(Uint8Array.of(9, 10, 11, 12));
  } finally {
    readbacks.destroy();
  }
});
