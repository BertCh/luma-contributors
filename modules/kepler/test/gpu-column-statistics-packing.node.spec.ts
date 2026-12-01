// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {NullDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUData, GPUVector} from '@luma.gl/graph/gpu-data';
import {expect, test, vi} from 'vitest';
import {readGPUColumnStatistics} from '../src/exploration/gpu-column-statistics';

test.each([
  'data',
  'interleaved',
  'interleaved with an attribute offset',
  'non-word-aligned stride'
] as const)('profile packing handles %s storage and releases owned buffers on compile error', async layout => {
  const device = new NullDevice({});
  Object.defineProperty(device, 'type', {value: 'webgpu'});
  Object.defineProperty(device.limits, 'maxComputeWorkgroupsPerDimension', {
    value: 65535
  });
  Object.defineProperty(device.limits, 'maxComputeWorkgroupSizeX', {value: 256});
  Object.defineProperty(device.limits, 'maxComputeInvocationsPerWorkgroup', {value: 256});
  Object.defineProperty(device.limits, 'maxBufferSize', {value: 2 ** 30});
  Object.defineProperty(device.limits, 'maxStorageBufferBindingSize', {
    value: 2 ** 28
  });
  Object.defineProperty(device.limits, 'maxStorageBuffersPerShaderStage', {
    value: 16
  });
  const source = device.createBuffer({
    data: new Float32Array([99, 1, 99, 2, 99, 3]),
    usage: Buffer.COPY_SRC
  });
  const hasAttributeOffset = layout === 'interleaved with an attribute offset';
  const hasUnalignedStride = layout === 'non-word-aligned stride';
  const values =
    layout === 'interleaved' || hasAttributeOffset
      ? new GPUVector({
          name: 'interleaved',
          type: 'interleaved',
          format: 'float32',
          buffer: source,
          byteOffset: hasAttributeOffset ? 0 : 4,
          byteStride: 8,
          length: 2,
          attributes: [
            {
              attribute: 'value',
              format: 'float32',
              byteOffset: hasAttributeOffset ? 4 : 0
            }
          ]
        })
      : new GPUVector({
          name: 'sliced',
          type: 'data',
          format: 'float32',
          data: [
            new GPUData({
              format: 'float32',
              buffer: source,
              byteOffset: hasUnalignedStride ? 0 : 4,
              byteStride: hasUnalignedStride ? 6 : 8,
              length: 2
            }),
            new GPUData({
              format: 'float32',
              buffer: source,
              byteOffset: 20,
              length: 1
            })
          ]
        });
  const encoder = device.createCommandEncoder();
  const copyBufferToBuffer = encoder.copyBufferToBuffer.bind(encoder);
  const copy = vi.spyOn(encoder, 'copyBufferToBuffer').mockImplementation(options => {
    if (
      [options.sourceOffset ?? 0, options.destinationOffset ?? 0, options.size].some(
        value => value % 4 !== 0
      )
    ) {
      throw new Error('WebGPU buffer copy must be word-aligned');
    }
    copyBufferToBuffer(options);
  });
  const createEncoder = vi.spyOn(device, 'createCommandEncoder').mockReturnValue(encoder);
  const allocations = vi.spyOn(device, 'createBuffer');
  const failure = new Error('Profile compile failed');
  let packedRows: number[] | undefined;
  const compile = vi
    .spyOn(GPUCommandGraph.prototype, 'compileAsync')
    .mockImplementation(async () => {
      const packed = allocations.mock.results[0].value as Buffer;
      const bytes = await packed.readAsync();
      packedRows = [...new Float32Array(bytes.buffer, bytes.byteOffset, values.length)];
      throw failure;
    });
  try {
    await expect(
      readGPUColumnStatistics({
        device,
        values,
        populationRows: values.length,
        isCurrent: () => true
      })
    ).rejects.toBe(failure);
    expect(compile).toHaveBeenCalledTimes(1);
    expect(packedRows).toEqual(
      hasUnalignedStride ? [99, 1, 3] : layout === 'data' ? [1, 2, 3] : [1, 2]
    );
    if (hasUnalignedStride) {
      expect(
        copy.mock.calls.map(([options]) => [
          options.sourceOffset,
          options.destinationOffset,
          options.size
        ])
      ).toEqual([
        [0, 0, 8],
        [20, 8, 4]
      ]);
    }
    for (const allocation of allocations.mock.results)
      expect(allocation.value.destroyed).toBe(true);
    expect(source.destroyed).toBe(false);
  } finally {
    compile.mockRestore();
    allocations.mockRestore();
    createEncoder.mockRestore();
    encoder.destroy();
    source.destroy();
    device.destroy();
  }
});
