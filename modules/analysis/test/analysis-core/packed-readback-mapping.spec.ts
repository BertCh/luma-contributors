// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it, vi} from 'vitest';
import {
  getPackedFloat32Values,
  getPackedUint32Values,
  readPackedBuffer
} from '../../src/analysis-core/kernels/packed-readback';
import {requireTestDevice} from '../../src/testing/require-test-device';

it.each([
  {route: 'staging', usage: Buffer.COPY_SRC | Buffer.COPY_DST},
  {route: 'direct MAP_READ', usage: Buffer.MAP_READ | Buffer.COPY_DST}
])('decodes owned words on the $route route and permits another mapping after a decode error', async ({
  usage
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const data = Uint8Array.of(0, 0, 0, 128, 0, 0, 96, 64, 1, 2, 3, 4, 0, 0, 32, 192);
  const buffer = device.createBuffer({usage, data});
  const map = buffer.mapAndReadAsync.bind(buffer);
  const readOriginalBytes = buffer.readAsync.bind(buffer);
  const mapping = vi.spyOn(buffer, 'mapAndReadAsync');
  const read = vi.spyOn(buffer, 'readAsync');
  try {
    const retained = [];
    for (const byteOffset of [0, 1, 4, 8]) {
      const unsignedValues = await readPackedBuffer(buffer, byteOffset, 'uint32', 2);
      expect(mapping).toHaveBeenLastCalledWith(expect.any(Function), byteOffset, 8);
      const floatValues = await readPackedBuffer(buffer, byteOffset, 'float32', 2);
      const oldBytes = await readOriginalBytes(byteOffset, 8);
      expect(unsignedValues).toEqual(getPackedUint32Values(oldBytes));
      expect(floatValues).toEqual(getPackedFloat32Values(oldBytes));
      retained.push({unsignedValues, floatValues, oldBytes});
    }
    mapping.mockImplementationOnce((callback, byteOffset, byteLength) =>
      map(
        (mappedRange, lifetime) => callback(mappedRange.slice(0, 4), lifetime),
        byteOffset,
        byteLength
      )
    );
    await expect(readPackedBuffer(buffer, 0, 'uint32', 2)).rejects.toMatchObject({
      code: 'VIEW_LENGTH',
      message: expect.stringContaining('returned 4 bytes; expected 8')
    });
    expect(await readPackedBuffer(buffer, 0, 'uint32', 2)).toEqual(retained[0].unsignedValues);
    buffer.write(new Uint8Array(data.length));
    expect(await readPackedBuffer(buffer, 0, 'uint32', 2)).toEqual(new Uint32Array(2));
    for (const {unsignedValues, floatValues, oldBytes} of retained) {
      expect(unsignedValues).toEqual(getPackedUint32Values(oldBytes));
      expect(floatValues).toEqual(getPackedFloat32Values(oldBytes));
    }
    expect(read).not.toHaveBeenCalled();
  } finally {
    read.mockRestore();
    mapping.mockRestore();
    buffer.destroy();
  }
});
