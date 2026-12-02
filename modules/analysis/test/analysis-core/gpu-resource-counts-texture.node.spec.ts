// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, Texture} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {createNullWebGPUDevice} from '../../src/testing/gpu-contributor-test-utils';
import {getGPUResourceCounts} from '../../src/testing/gpu-resource-counts';

it('destroys every acquired buffer and texture when the second texture allocation fails', () => {
  const device = createNullWebGPUDevice();
  const baseline = getGPUResourceCounts();
  const graph = new GPUCommandGraph(device);
  const upload = graph.createTransientBuffer({id: 'upload', byteLength: 4, usage: Buffer.COPY_SRC});
  const download = graph.createTransientBuffer({
    id: 'download',
    byteLength: 4,
    usage: Buffer.COPY_DST
  });
  const source = graph.createTransientTexture({
    id: 'source',
    width: 1,
    height: 1,
    format: 'rgba8unorm',
    usage: Texture.COPY_SRC
  });
  const destination = graph.createTransientTexture({
    id: 'destination',
    width: 1,
    height: 1,
    format: 'rgba8unorm',
    usage: Texture.COPY_DST
  });
  graph.addCopyPass({
    id: 'overlapping-transients',
    resources: [
      {buffer: upload, usage: 'copy-source'},
      {buffer: download, usage: 'copy-destination'},
      {texture: source, usage: 'copy-source'},
      {texture: destination, usage: 'copy-destination'}
    ],
    compile: () => ({encode: () => {}})
  });

  const acquired: (Buffer | Texture)[] = [];
  const createBuffer = device.createBuffer.bind(device);
  const createTexture = device.createTexture.bind(device);
  const failure = new Error('injected second texture allocation failure');
  const bufferAllocations = vi.spyOn(device, 'createBuffer').mockImplementation(properties => {
    const buffer = createBuffer(properties);
    acquired.push(buffer);
    return buffer;
  });
  const textureAllocations = vi.spyOn(device, 'createTexture');
  textureAllocations
    .mockImplementationOnce(properties => {
      const texture = createTexture(properties);
      acquired.push(texture);
      return texture;
    })
    .mockImplementationOnce(() => {
      throw failure;
    });
  try {
    expect(() => graph.compile().destroy()).toThrow(failure);
    expect(bufferAllocations).toHaveBeenCalledTimes(2);
    expect(textureAllocations).toHaveBeenCalledTimes(2);
    expect(acquired).toHaveLength(3);
    for (const resource of acquired) {
      expect(resource.destroyed, resource.id).toBe(true);
    }
    expect(getGPUResourceCounts()).toEqual(baseline);
  } finally {
    textureAllocations.mockRestore();
    bufferAllocations.mockRestore();
    for (const resource of acquired) {
      if (!resource.destroyed) resource.destroy();
    }
    device.destroy();
  }
});
