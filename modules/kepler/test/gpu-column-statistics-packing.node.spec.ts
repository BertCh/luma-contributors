// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {NullDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPUData, GPUVector} from '@luma.gl/graph/gpu-data';
import * as arrow from 'apache-arrow';
import {expect, test, vi} from 'vitest';
import {ResidentTableWideStatistics} from '../../../examples/deck/kepler-compute/src/resident-table-wide-statistics';
import {
  planGPUColumnStatistics,
  readGPUColumnStatistics
} from '../src/exploration/gpu-column-statistics';
import {KeplerComputeSession, type KeplerSessionExplorer} from '../src/session/compute-session';

test.each([
  'data',
  'interleaved',
  'interleaved with an attribute offset',
  'named attribute',
  'one-row stride'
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
  const named = layout === 'named attribute';
  const oneRow = layout === 'one-row stride';
  const values =
    layout === 'interleaved' || hasAttributeOffset || named
      ? new GPUVector({
          name: named ? 'reading' : 'interleaved',
          type: 'interleaved',
          format: 'float32',
          buffer: source,
          byteOffset: hasAttributeOffset || named ? 0 : 4,
          byteStride: 8,
          length: 2,
          attributes: named
            ? [
                {attribute: 'noise', format: 'float32', byteOffset: 0},
                {attribute: 'reading', format: 'float32', byteOffset: 4}
              ]
            : [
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
              byteOffset: 4,
              byteStride: oneRow ? 6 : 8,
              length: oneRow ? 1 : 2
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
  vi.spyOn(encoder, 'copyBufferToBuffer').mockImplementation(options => {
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
    expect(packedRows).toEqual(layout === 'data' ? [1, 2, 3] : oneRow ? [1, 3] : [1, 2]);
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

test('wide dictionary statistics reject unaligned validity before widening or reserving', async () => {
  const device = new NullDevice({});
  const session = new KeplerComputeSession({device, memoryBudgetBytes: 16 * 1024 * 1024});
  const buffer = device.createBuffer({byteLength: 12, usage: Buffer.STORAGE});
  const mask = new GPUVector({
    name: 'dictionary-validity',
    type: 'data',
    format: 'uint32',
    data: [new GPUData({format: 'uint32', buffer, byteOffset: 1, length: 2})]
  });
  const dataset = session.importArrowDataset({
    id: 'dictionary',
    table: new arrow.Table({label: arrow.vectorFromArray(['one', null])})
  });
  Object.assign(dataset.value.analytics.validity, {label: mask});
  const readSelectedCount = vi.fn();
  const explorer = {
    dataset,
    isCurrent: true,
    allowIncompletePopulation: false,
    readSelectedCount
  } as unknown as KeplerSessionExplorer;
  const wide = new ResidentTableWideStatistics({
    session,
    explorer,
    memoryBudgetBytes: 16 * 1024 * 1024
  });
  const allocate = vi.spyOn(device, 'createBuffer');
  const reserve = vi.spyOn(session.registry, 'reserveMemory');
  try {
    const route = wide.plan('label');
    expect(route).toMatchObject({
      supported: false,
      reason: expect.stringMatching(/validity.*32-bit-aligned/i)
    });
    await expect(wide.read({column: 'label', population: 'all'})).rejects.toThrow(/validity/);
    expect(readSelectedCount).not.toHaveBeenCalled();
    expect(reserve).not.toHaveBeenCalled();
    expect(allocate).not.toHaveBeenCalled();
  } finally {
    reserve.mockRestore();
    allocate.mockRestore();
    await wide.destroy();
    await session.destroy(Promise.resolve());
    buffer.destroy();
    device.destroy();
  }
});

test.each([
  {layout: 'unaligned stride', byteOffset: 0, byteStride: 6, attributeOffset: 0},
  {layout: 'unaligned chunk offset', byteOffset: 1, byteStride: 8, attributeOffset: 0},
  {layout: 'unaligned attribute start', byteOffset: 0, byteStride: 8, attributeOffset: 1},
  {
    layout: 'unaligned attribute start past the buffer',
    byteOffset: 8,
    byteStride: 8,
    attributeOffset: 1
  }
])('profile planner and reader refuse $layout before allocation', async ({
  byteOffset,
  byteStride,
  attributeOffset
}) => {
  const device = new NullDevice({});
  const source = device.createBuffer({byteLength: 20, usage: Buffer.COPY_SRC});
  const values = new GPUVector({
    name: 'value',
    type: 'interleaved',
    format: 'float32',
    buffer: source,
    byteOffset,
    byteStride,
    length: 2,
    attributes: [{attribute: 'value', format: 'float32', byteOffset: attributeOffset}]
  });
  const allocations = vi.spyOn(device, 'createBuffer');
  const createEncoder = vi.spyOn(device, 'createCommandEncoder');
  try {
    const profile = readGPUColumnStatistics({
      device,
      values,
      populationRows: values.length,
      isCurrent: () => true
    });
    await expect(profile).rejects.toThrow(/32-bit-aligned/);
    expect(allocations).not.toHaveBeenCalled();
    expect(createEncoder).not.toHaveBeenCalled();
    expect(
      planGPUColumnStatistics({format: values.format, rowCount: values.length, values})
    ).toMatchObject({supported: false, reason: expect.stringMatching(/32-bit-aligned/)});
  } finally {
    createEncoder.mockRestore();
    allocations.mockRestore();
    source.destroy();
    device.destroy();
  }
});

test('profile planning checks every nonempty chunk and ignores an unaligned empty chunk', () => {
  const device = new NullDevice({});
  const buffer = device.createBuffer({byteLength: 16, usage: Buffer.COPY_SRC});
  const plan = (length: number) => {
    const values = new GPUVector({
      name: 'value',
      type: 'data',
      format: 'float32',
      data: [
        new GPUData({format: 'float32', buffer, byteOffset: 4, length: 1, ownsBuffer: false}),
        new GPUData({format: 'float32', buffer, byteOffset: 9, length, ownsBuffer: false})
      ]
    });
    return planGPUColumnStatistics({format: values.format, rowCount: values.length, values});
  };
  try {
    expect(plan(0)).toEqual({supported: true});
    expect(plan(1)).toMatchObject({
      supported: false,
      reason: expect.stringMatching(/32-bit-aligned/)
    });
  } finally {
    buffer.destroy();
    device.destroy();
  }
});

test.each([
  'validity',
  'selection'
] as const)('profile refuses an unaligned %s before creating an encoder or buffer', async operand => {
  const device = new NullDevice({});
  const buffer = device.createBuffer({byteLength: 12, usage: Buffer.COPY_SRC | Buffer.STORAGE});
  const makeVector = <Format extends 'float32' | 'uint32'>(format: Format, byteOffset: number) =>
    new GPUVector({
      name: format,
      type: 'data',
      format,
      data: [new GPUData({format, buffer, byteOffset, length: 2})]
    });
  const values = makeVector('float32', 0);
  const mask = makeVector('uint32', 1);
  const options = {[operand]: mask};
  const allocate = vi.spyOn(device, 'createBuffer');
  const encode = vi.spyOn(device, 'createCommandEncoder');
  const reason = new RegExp(`${operand}.*32-bit-aligned`, 'i');
  try {
    await expect(
      readGPUColumnStatistics({
        device,
        values,
        populationRows: 2,
        isCurrent: () => true,
        ...options
      })
    ).rejects.toThrow(reason);
    expect(allocate).not.toHaveBeenCalled();
    expect(encode).not.toHaveBeenCalled();
    expect(
      planGPUColumnStatistics({format: 'float32', rowCount: 2, values, ...options})
    ).toMatchObject({supported: false, reason: expect.stringMatching(reason)});
  } finally {
    allocate.mockRestore();
    encode.mockRestore();
    buffer.destroy();
    device.destroy();
  }
});

test.each([
  {name: 'ambiguous', byteLength: 16, reason: /ambiguous float32 attribute/i},
  {name: 'reading', byteLength: 12, reason: /outside.*source buffer/i}
])('profile refuses an unusable $name attribute', async ({name, byteLength, reason}) => {
  const device = new NullDevice({});
  const buffer = device.createBuffer({byteLength, usage: Buffer.COPY_SRC});
  const values = new GPUVector({
    name,
    type: 'interleaved',
    format: 'float32',
    buffer,
    byteStride: 8,
    length: 2,
    attributes: [
      {attribute: 'noise', format: 'float32', byteOffset: 0},
      {attribute: 'reading', format: 'float32', byteOffset: 4}
    ]
  });
  const allocate = vi.spyOn(device, 'createBuffer');
  try {
    expect(planGPUColumnStatistics({format: 'float32', rowCount: 2, values})).toMatchObject({
      supported: false,
      reason: expect.stringMatching(reason)
    });
    await expect(
      readGPUColumnStatistics({device, values, populationRows: 2, isCurrent: () => true})
    ).rejects.toThrow(reason);
    expect(allocate).not.toHaveBeenCalled();
  } finally {
    allocate.mockRestore();
    buffer.destroy();
    device.destroy();
  }
});

test.each([
  {stride: 8, rowCount: 65_536, supported: true},
  {stride: 8, rowCount: 65_537, supported: false},
  {stride: 4, rowCount: 2 ** 24, supported: true}
])('profile planner admits $rowCount rows at stride $stride when within the copy limit', ({
  stride,
  rowCount,
  supported
}) => {
  const device = new NullDevice({});
  const buffer = device.createBuffer({byteLength: 4, usage: Buffer.COPY_SRC});
  // Planning needs buffer extent and chunk descriptors only.
  Object.defineProperty(buffer, 'byteLength', {value: stride * rowCount});
  const values = new GPUVector({
    name: 'value',
    type: 'data',
    format: 'float32',
    data: [new GPUData({format: 'float32', buffer, byteStride: stride, length: rowCount})]
  });
  try {
    expect(planGPUColumnStatistics({format: 'float32', rowCount, values})).toMatchObject(
      supported
        ? {supported: true}
        : {supported: false, reason: expect.stringMatching(/strided.*65,536/i)}
    );
  } finally {
    buffer.destroy();
    device.destroy();
  }
});
