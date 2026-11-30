// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {Model} from '@luma.gl/engine';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {addGraphCopy} from '../../../../examples/deck/spatial-analysis-shared/graph-buffers';
import {
  addRackPickPasses,
  createRackPickBuffers
} from '../../../../examples/deck/spatial-analysis-shared/rack-pick';
import {SpatialAnalysisResources} from '../../../../examples/deck/spatial-analysis-shared/resources';
import {createNullWebGPUDevice} from '../../../analysis/src/testing/gpu-contributor-test-utils';

it.each<{
  format: 'uint32' | 'float32' | 'float32x4';
  sourceLength: number;
  sinkLength: number;
  copyBytes: number;
  sourceStride?: number;
}>([
  {format: 'uint32', sourceLength: 4096, sinkLength: 4096, copyBytes: 16384},
  {format: 'float32x4', sourceLength: 1, sinkLength: 1, copyBytes: 16},
  {format: 'float32', sourceLength: 1, sinkLength: 1, copyBytes: 4},
  {format: 'float32x4', sourceLength: 128, sinkLength: 128, copyBytes: 2048},
  {format: 'float32x4', sourceLength: 3, sinkLength: 2, copyBytes: 32},
  {format: 'float32x4', sourceLength: 2, sinkLength: 3, copyBytes: 32},
  {format: 'float32x4', sourceLength: 0, sinkLength: 3, copyBytes: 0},
  {format: 'uint32', sourceLength: 2, sinkLength: 2, copyBytes: 8, sourceStride: 8}
])('publishes $copyBytes bytes of $format from $sourceLength to $sinkLength rows', async ({
  format,
  sourceLength,
  sinkLength,
  copyBytes,
  sourceStride
}) => {
  const device = createNullWebGPUDevice();
  const resources = new SpatialAnalysisResources(device, 'copy-test');
  try {
    const graph = new GPUCommandGraph<void>(device);
    const sourceOffset = 4;
    const sinkOffset = 8;
    const rowByteLength = format === 'float32x4' ? 16 : 4;
    const sourceBytes = Uint8Array.from(
      {length: sourceOffset + sourceLength * (sourceStride ?? rowByteLength) + 4},
      (_, index) => index % 251
    );
    const sinkBytes = new Uint8Array(sinkOffset + sinkLength * rowByteLength + 4).fill(255);
    const sourceBuffer = resources.track(
      device.createBuffer({data: sourceBytes, usage: Buffer.COPY_SRC})
    );
    const sinkBuffer = resources.track(
      device.createBuffer({data: sinkBytes, usage: Buffer.COPY_DST})
    );
    const source = graph.createDataView(
      graph.importBuffer(
        {id: 'source', byteLength: sourceBytes.length, usage: Buffer.COPY_SRC},
        sourceBuffer
      ),
      {format, length: sourceLength, byteOffset: sourceOffset, byteStride: sourceStride}
    );
    const sink = graph.createDataView(
      graph.importBuffer(
        {id: 'sink', byteLength: sinkBytes.length, usage: Buffer.COPY_DST},
        sinkBuffer
      ),
      {format, length: sinkLength, byteOffset: sinkOffset}
    );
    const addCopyPass = vi.spyOn(graph, 'addCopyPass');
    addGraphCopy(graph, source, sink, {id: 'publish', afterNode: 'marker'});
    const [publish] = addCopyPass.mock.calls[0];
    expect(publish.dependsOn).toEqual(['marker']);
    expect(publish.workload?.operation).toBe(
      copyBytes && sourceStride === undefined ? 'GPUBufferCapture' : undefined
    );
    graph.addCopyPass({id: 'marker', compile: () => ({encode: () => {}})});

    const compiled = resources.track(graph.compile());
    expect(compiled.stats.nodeOrder).toEqual(['marker', 'publish']);
    const encoder = device.createCommandEncoder();
    const copy = vi.spyOn(encoder, 'copyBufferToBuffer');
    try {
      compiled.encode(encoder, {parameters: undefined});
      expect(copy).toHaveBeenCalledExactlyOnceWith({
        sourceBuffer,
        sourceOffset,
        destinationBuffer: sinkBuffer,
        destinationOffset: sinkOffset,
        size: copyBytes
      });
      sinkBytes.set(sourceBytes.subarray(sourceOffset, sourceOffset + copyBytes), sinkOffset);
      expect(await sinkBuffer.readAsync()).toEqual(sinkBytes);
    } finally {
      encoder.destroy();
    }
  } finally {
    resources.destroy();
    device.destroy();
  }
});

it.each(['source', 'sink'] as const)('preserves the graph error for a foreign %s', foreignRole => {
  const device = createNullWebGPUDevice();
  const resources = new SpatialAnalysisResources(device, 'copy-test');
  try {
    const graph = new GPUCommandGraph<void>(device, {id: 'copy'});
    const otherGraph = new GPUCommandGraph<void>(device, {id: 'other'});
    const sourceGraph = foreignRole === 'source' ? otherGraph : graph;
    const sinkGraph = foreignRole === 'sink' ? otherGraph : graph;
    const source = sourceGraph.createDataView(
      sourceGraph.createTransientBuffer({id: 'source', byteLength: 4, usage: Buffer.COPY_SRC}),
      {format: 'uint32', length: 1}
    );
    const sinkBuffer = resources.createBuffer('sink', 4);
    const sink = sinkGraph.createDataView(
      sinkGraph.importBuffer({id: 'sink', byteLength: 4, usage: Buffer.COPY_DST}, sinkBuffer),
      {format: 'uint32', length: 1}
    );
    expect(() => addGraphCopy(graph, source, sink, {id: 'publish'})).toThrowError(
      `Graph buffer "${foreignRole}" does not belong to copy`
    );
  } finally {
    resources.destroy();
    device.destroy();
  }
});

it.each([
  {count: 0, trailingBytes: 0},
  {count: 2, trailingBytes: 0},
  {count: 1, trailingBytes: 1}
])('binds $count picking points with $trailingBytes trailing bytes', ({count, trailingBytes}) => {
  const device = createNullWebGPUDevice();
  Object.defineProperty(device, 'info', {value: {...device.info, shadingLanguage: 'wgsl'}});
  const resources = new SpatialAnalysisResources(device, 'pick-test');
  const setBindings = vi.spyOn(Model.prototype, 'setBindings');
  const draw = vi.spyOn(Model.prototype, 'draw').mockReturnValue(true);
  try {
    const graph = new GPUCommandGraph<void>(device);
    const addRenderPass = vi.spyOn(graph, 'addRenderPass');
    const addComputePass = vi.spyOn(graph, 'addComputePass');
    const data = Float32Array.of(-0.25, 0, 0.25, 0).subarray(0, count * 2);
    const positions = trailingBytes
      ? resources.track(
          device.createBuffer({
            id: 'positions',
            usage: Buffer.STORAGE,
            data,
            byteLength: data.byteLength + trailingBytes
          })
        )
      : resources.createBuffer('positions', data);
    const buffers = createRackPickBuffers(resources, count);
    addRackPickPasses(graph, device, {id: 'pick', positions, count, buffers});

    const [render] = addRenderPass.mock.calls[0];
    expect(render.id).toBe('pick-render');
    expect(render.attachments?.colorAttachments.map(view => view?.texture.format)).toEqual([
      'rgba8unorm',
      'rg32sint'
    ]);
    expect(render.attachments?.depthStencilAttachment?.texture.format).toBe('depth24plus');
    const storageUses = render.inputs?.getResourceUses() ?? render.resources;
    expect(storageUses).toMatchObject([
      {
        buffer: {
          buffer: {id: 'pick-positions'},
          byteOffset: 0,
          format: trailingBytes ? 'float32x2' : 'uint32',
          length: trailingBytes ? count : positions.byteLength / 4
        },
        usage: 'storage-read'
      },
      {
        buffer: {
          buffer: {id: 'pick-matrix'},
          byteOffset: 0,
          format: trailingBytes ? 'float32' : 'uint32',
          length: 20
        },
        usage: 'storage-read'
      }
    ]);
    expect(addComputePass.mock.calls.map(([node]) => node.id)).toEqual([
      'pick-target-region-clear',
      'pick-target-region'
    ]);

    const executable = render.compile({device});
    const commandEncoder = device.createCommandEncoder();
    const renderPass = commandEncoder.beginRenderPass({});
    const unexpectedTexture = () => {
      throw new Error('unexpected texture binding');
    };
    const inputBuffers = new Map([
      ['pick-positions', positions],
      ['pick-matrix', buffers.matrix]
    ]);
    try {
      executable.encode({
        commandEncoder,
        renderPass,
        parameters: undefined,
        getBuffer: handle => {
          const id = ('buffer' in handle ? handle.buffer : handle).id;
          const buffer = inputBuffers.get(id);
          if (!buffer) throw new Error(`unexpected buffer binding ${id}`);
          return buffer;
        },
        getTexture: unexpectedTexture,
        getTextureView: unexpectedTexture,
        getExternalTexture: unexpectedTexture
      });
      expect(setBindings).toHaveBeenLastCalledWith({
        positions: trailingBytes
          ? positions
          : {buffer: positions, offset: 0, size: positions.byteLength},
        matrixData: trailingBytes
          ? buffers.matrix
          : {buffer: buffers.matrix, offset: 0, size: buffers.matrix.byteLength}
      });
      expect(draw).toHaveBeenCalledExactlyOnceWith(renderPass);
      expect(draw.mock.contexts[0]).toMatchObject({instanceCount: count, vertexCount: 6});
    } finally {
      executable.destroy?.();
      renderPass.end();
      commandEncoder.destroy();
    }
  } finally {
    setBindings.mockRestore();
    draw.mockRestore();
    resources.destroy();
    device.destroy();
  }
});
