// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core/api';
import {NullDevice} from '@luma.gl/core/test-utils';
import {type CompiledGPUCommandGraph, GPUCommandGraph} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {createGlobalSpatialStatisticsSession} from '../src/statistics/global';
import {createMoranSession} from '../src/statistics/gpu';
import type {PolygonDataset} from '../src/statistics/types';
import {acquireContiguityWeights} from '../src/statistics/weights';

const {loadAnalysisContext} = vi.hoisted(() => ({loadAnalysisContext: vi.fn()}));
vi.mock('../src/core/analysis', async importOriginal => {
  loadAnalysisContext();
  return importOriginal();
});

const polygons: PolygonDataset = {
  count: 2,
  vertices: Float32Array.of(0, 0, 1, 0, 1, 1, 0, 1, 1, 0, 2, 0, 2, 1, 1, 1),
  featureOffsets: Uint32Array.of(0, 1, 2),
  polygonOffsets: Uint32Array.of(0, 1, 2),
  ringOffsets: Uint32Array.of(0, 4, 8),
  columns: {}
};

function createTestDevice() {
  const device = new NullDevice({});
  Object.defineProperty(device, 'type', {value: 'webgpu'});
  Object.assign(device.limits, {
    maxBufferSize: 128 * 1024 * 1024,
    maxStorageBufferBindingSize: 128 * 1024 * 1024,
    maxComputeWorkgroupsPerDimension: 65_535,
    maxComputeInvocationsPerWorkgroup: 256,
    maxComputeWorkgroupSizeX: 256,
    maxComputeWorkgroupStorageSize: 16_384,
    maxStorageBuffersPerShaderStage: 8,
    minStorageBufferOffsetAlignment: 256
  });
  return device;
}

function mockCompiledGraph(destroy: () => void) {
  return {encode() {}, destroy} as unknown as CompiledGPUCommandGraph;
}

it('loads the statistics worker dependencies without loading the React analysis context', () => {
  expect(createMoranSession).toBeTypeOf('function');
  expect(createGlobalSpatialStatisticsSession).toBeTypeOf('function');
  expect(loadAnalysisContext).not.toHaveBeenCalled();
});

it('releases all local buffers even when the graph and retained upload destructors throw', async () => {
  const device = createTestDevice();
  const allocations: Buffer[] = [];
  const createBuffer = device.createBuffer.bind(device);
  const allocate = vi.spyOn(device, 'createBuffer').mockImplementation(props => {
    const buffer = createBuffer(props);
    allocations.push(buffer);
    return buffer;
  });
  const destroyTopologyGraph = vi.fn();
  const destroySessionGraph = vi.fn(() => {
    throw new Error('failed compiled Moran cleanup');
  });
  const compile = vi
    .spyOn(GPUCommandGraph.prototype, 'compileAsync')
    .mockResolvedValueOnce(mockCompiledGraph(destroyTopologyGraph))
    .mockResolvedValueOnce(mockCompiledGraph(destroySessionGraph));
  let session: Awaited<ReturnType<typeof createMoranSession>> | undefined;
  let release: (() => void) | undefined;
  try {
    session = await createMoranSession(device, polygons, 'rook');
    const result = await session.run(Float32Array.of(1, 2));
    release = result.retain();
    const outstanding = allocations.filter(buffer => !buffer.destroyed);
    const destroyBuffer = result.values.destroy.bind(result.values);
    const upload = vi.spyOn(result.values, 'destroy').mockImplementation(() => {
      destroyBuffer();
      throw new Error('failed retained upload cleanup');
    });
    const destroys = outstanding.map(buffer => vi.spyOn(buffer, 'destroy'));

    expect(session.destroy).toThrow(AggregateError);
    expect(session.destroy).not.toThrow();
    expect(result.localI.destroyed).toBe(false);
    expect(release).toThrow(AggregateError);
    expect(release).not.toThrow();
    expect(destroyTopologyGraph).toHaveBeenCalledOnce();
    expect(destroySessionGraph).toHaveBeenCalledOnce();
    expect(upload).toHaveBeenCalledOnce();
    for (const destroy of destroys) expect(destroy).toHaveBeenCalledOnce();
    expect(allocations.every(buffer => buffer.destroyed)).toBe(true);
  } finally {
    session?.destroy();
    release?.();
    allocate.mockRestore();
    compile.mockRestore();
    device.destroy();
  }
});

it('rolls back the uncompiled topology and retains the allocation error after cleanup fails', async () => {
  const device = createTestDevice();
  const createBuffer = device.createBuffer.bind(device);
  const cause = new Error('failed neighbor allocation');
  const destroyBuffer = vi.fn();
  const allocate = vi.spyOn(device, 'createBuffer').mockImplementation(props => {
    if ('id' in props && props.id === 'moran-neighbors') throw cause;
    const buffer = createBuffer(props);
    const destroy = buffer.destroy.bind(buffer);
    vi.spyOn(buffer, 'destroy').mockImplementation(() => {
      destroyBuffer();
      destroy();
    });
    return buffer;
  });
  const destroyGraph = vi.spyOn(GPUCommandGraph.prototype, 'destroy').mockImplementationOnce(() => {
    throw new Error('failed uncompiled graph cleanup');
  });
  try {
    await expect(acquireContiguityWeights(device, polygons, 'rook')).rejects.toMatchObject({cause});
    expect(destroyGraph).toHaveBeenCalledOnce();
    expect(destroyBuffer).toHaveBeenCalledOnce();
  } finally {
    destroyGraph.mockRestore();
    allocate.mockRestore();
    device.destroy();
  }
});

it('releases the global summary, host upload and topology when compiled cleanup fails', async () => {
  const device = createTestDevice();
  const allocations: Buffer[] = [];
  const createBuffer = device.createBuffer.bind(device);
  const allocate = vi.spyOn(device, 'createBuffer').mockImplementation(props => {
    const buffer = createBuffer(props);
    // The null backend shares a sentinel handle, so distinguish live resources for alias checks.
    Object.defineProperty(buffer, 'handle', {value: Symbol(buffer.id), writable: true});
    allocations.push(buffer);
    return buffer;
  });
  const destroySessionGraph = vi.fn(() => {
    throw new Error('failed compiled global cleanup');
  });
  const compile = vi
    .spyOn(GPUCommandGraph.prototype, 'compileAsync')
    .mockResolvedValueOnce(mockCompiledGraph(() => {}))
    .mockResolvedValueOnce(mockCompiledGraph(destroySessionGraph));
  let session: Awaited<ReturnType<typeof createGlobalSpatialStatisticsSession>> | undefined;
  try {
    session = await createGlobalSpatialStatisticsSession(device, polygons, 'rook');
    const result = await session.run(Float32Array.of(1, 2));
    const destroys = allocations
      .filter(buffer => !buffer.destroyed)
      .map(buffer => vi.spyOn(buffer, 'destroy'));
    expect(destroys).toHaveLength(5);
    expect(session.destroy).toThrow(AggregateError);
    expect(session.destroy).not.toThrow();
    expect(destroySessionGraph).toHaveBeenCalledOnce();
    for (const destroy of destroys) expect(destroy).toHaveBeenCalledOnce();
    expect(result.summary.destroyed).toBe(true);
    expect(allocations.every(buffer => buffer.destroyed)).toBe(true);
  } finally {
    session?.destroy();
    allocate.mockRestore();
    compile.mockRestore();
    device.destroy();
  }
});
