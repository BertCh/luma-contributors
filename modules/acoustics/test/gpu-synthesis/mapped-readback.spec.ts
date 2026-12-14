// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, test} from 'vitest';
import {requireTestDevice} from '../../../analysis/test/utils/require-test-device';
import {MappedReadbackRing} from '../../src/gpu-synthesis/mapped-readback';

test('reads concurrent staging slots into persistent Float32Array targets and reuses a slot', async () => {
  const testDevice = await getWebGPUTestDevice();
  requireTestDevice(testDevice);
  const device = testDevice;
  const ordinary = new Float32Array(5).fill(-1);
  // A test page without cross-origin isolation can still create local shared WebAssembly memory.
  const sharedMemory = new WebAssembly.Memory({initial: 1, maximum: 1, shared: true});
  const shared = new Float32Array(sharedMemory.buffer, 0, 5).fill(-1);
  const ring = new MappedReadbackRing(device, [ordinary.subarray(1, 4), shared.subarray(1, 4)]);
  const source = device.createBuffer({byteLength: 12, usage: Buffer.COPY_SRC | Buffer.COPY_DST});

  function submit(slot: number, samples: Float32Array): Promise<void> {
    source.write(samples);
    const encoder = device.createCommandEncoder();
    ring.copyToStaging(encoder, source, slot);
    device.submit(encoder.finish());
    return ring.read(slot);
  }

  try {
    const reads = await Promise.allSettled([
      submit(0, Float32Array.of(1.25, -3.5, 0)),
      submit(1, Float32Array.of(0, 2.5, -4))
    ]);
    expect(reads).toEqual([
      {status: 'fulfilled', value: undefined},
      {status: 'fulfilled', value: undefined}
    ]);
    expect(ordinary).toEqual(Float32Array.of(-1, 1.25, -3.5, 0, -1));
    expect(shared).toEqual(Float32Array.of(-1, 0, 2.5, -4, -1));
    await submit(0, Float32Array.of(7, 8, 9));
    expect(ordinary).toEqual(Float32Array.of(-1, 7, 8, 9, -1));
    expect(shared).toEqual(Float32Array.of(-1, 0, 2.5, -4, -1));
  } finally {
    ring.destroy();
    source.destroy();
  }
});
