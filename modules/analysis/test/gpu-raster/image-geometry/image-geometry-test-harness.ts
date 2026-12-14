// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {expect} from 'vitest';
import type {ImageGeometryWeightLayout} from '../../../src/raster-analysis/image-geometry';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32
} from '../../utils/gpu-contributor-test-utils';
import checkpoint from './checkpoint-expected.json';
import {readFloats} from './image-geometry-test-data';

type Format = 'float32' | 'float32x2' | 'float32x3' | 'uint32';

export function createHarness(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const outputs = new Map<string, {buffer: Buffer; format: Format}>();
  let serial = 0;
  const attach = <FormatName extends Format>(
    buffer: Buffer,
    format: FormatName,
    length: number
  ) => {
    const handle = graph.importBuffer(
      {id: `geometry-test-${serial++}`, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return graph.createDataView(handle, {format, length});
  };
  return {
    graph,
    borrowFloatBuffer(buffer: Buffer, length: number) {
      return attach(buffer, 'float32', length);
    },
    floats(values: Float32Array) {
      const buffer = createInputBuffer(device, values);
      buffers.push(buffer);
      return {buffer, view: attach(buffer, 'float32', values.length)};
    },
    mask(values: Uint32Array) {
      const buffer = createInputBuffer(device, values);
      buffers.push(buffer);
      return {buffer, view: attach(buffer, 'uint32', values.length)};
    },
    output<FormatName extends Format>(name: string, format: FormatName, length: number) {
      const components = format === 'float32x3' ? 3 : format === 'float32x2' ? 2 : 1;
      const buffer = createOutputBuffer(device, length * components);
      buffers.push(buffer);
      outputs.set(name, {buffer, format});
      return attach(buffer, format, length);
    },
    async read(name: string) {
      const entry = outputs.get(name);
      if (!entry) throw new Error(`Missing test output ${name}`);
      return entry.format === 'uint32' ? readUint32(entry.buffer) : readFloat32(entry.buffer);
    },
    destroy() {
      for (const buffer of buffers) buffer.destroy();
      buffers.length = 0;
      outputs.clear();
    }
  };
}

export function outputViews(
  harness: ReturnType<typeof createHarness>,
  pixels: number,
  includeNormals = true,
  prefix = ''
) {
  return {
    pointMap: harness.output(`${prefix}pointMap`, 'float32x3', pixels),
    depth: harness.output(`${prefix}depth`, 'float32', pixels),
    ...(includeNormals ? {normals: harness.output(`${prefix}normals`, 'float32x3', pixels)} : {}),
    validity: harness.output(`${prefix}validity`, 'uint32', pixels),
    fieldOfView: harness.output(`${prefix}fieldOfView`, 'float32x2', 1),
    cameraBoundary: harness.output(`${prefix}cameraBoundary`, 'uint32', 1),
    status: {
      complete: harness.output(`${prefix}complete`, 'uint32', 1),
      approximation: harness.output(`${prefix}approximation`, 'uint32', 1),
      converged: harness.output(`${prefix}converged`, 'uint32', 1),
      iterationLimitReached: harness.output(`${prefix}iterationLimitReached`, 'uint32', 1),
      iterationCount: harness.output(`${prefix}iterationCount`, 'uint32', 1)
    }
  };
}

export function imageGeometryFixtureURL(directory: string) {
  const encoded = directory.replace(/\/$/, '').split('/').map(encodeURIComponent).join('/');
  return directory.startsWith('/') ? `/@fs${encoded}` : `/${encoded}`;
}

export async function loadCheckpoint(directory: string) {
  const root = imageGeometryFixtureURL(directory);
  const response = await fetch(`${root}/moge-2-vits-normal-layout.json`);
  expect(response.ok).toBe(true);
  const layout = (await response.json()) as ImageGeometryWeightLayout & {shardFiles: string[]};
  expect(layout.shardFiles).toHaveLength(checkpoint.sha256.length);
  expect(layout.bufferLengths).toEqual(checkpoint.bufferLengths);
  const loadShard = async (index: number) => {
    const relativePath = layout.shardFiles[index].split('/').map(encodeURIComponent).join('/');
    const url = `${root}/${relativePath}`;
    const shard = await fetch(url);
    expect(shard.ok, url).toBe(true);
    const bytes = await shard.arrayBuffer();
    const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
    expect(Array.from(digest, value => value.toString(16).padStart(2, '0')).join('')).toBe(
      checkpoint.sha256[index]
    );
    return readFloats(bytes);
  };
  return {layout, loadShard};
}
