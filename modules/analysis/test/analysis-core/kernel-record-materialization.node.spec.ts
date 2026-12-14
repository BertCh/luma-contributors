// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {createGraphChunkGroupKernelNode} from '../../src/analysis-core/kernels/graph-chunk-groups';
import {
  createWGSLKernelNode,
  getCompiledWGSLKernelNodeRecord,
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {createNullWebGPUDevice} from '../../src/testing/gpu-contributor-test-utils';

const readWorkgroupCount = vi.fn();

// The Node project shares its module cache across specs.
vi.hoisted(() => vi.resetModules());
vi.mock(import('../../src/analysis-core/kernels/analysis-dispatch'), async importOriginal => {
  const graphCore = await importOriginal();
  const planDispatch = graphCore.planAnalysisDispatch;
  return {
    ...graphCore,
    planAnalysisDispatch: (...parameters: Parameters<typeof planDispatch>) => {
      const layout = planDispatch(...parameters);
      if (parameters[0] !== 'RecordTest' && parameters[0] !== 'unrecorded-chunk-group')
        return layout;
      return {
        ...layout,
        get x() {
          readWorkgroupCount();
          return layout.x;
        }
      };
    }
  };
});

it.each([
  false,
  true
])('resolves a successful compute record only when recording is %s', recording => {
  readWorkgroupCount.mockClear();
  const device = createNullWebGPUDevice();
  Object.defineProperty(device, 'props', {
    value: {...device.props, _cacheShaders: false, _cachePipelines: false}
  });
  vi.spyOn(device, 'createComputePipeline').mockReturnValue({
    hash: '',
    destroy: vi.fn()
  } as unknown as ReturnType<Device['createComputePipeline']>);
  try {
    const graph = new GPUCommandGraph(device);
    if (recording) recordWGSLKernelNodes(graph);
    const readConstant = vi.fn(() => 3);
    const node = createWGSLKernelNode(graph, {
      id: 'kernel',
      operation: 'RecordTest',
      bindings: [],
      invocationCount: 1,
      constants: {
        get PROBE() {
          return readConstant();
        }
      },
      declarations: 'override PROBE: u32;',
      body: '_ = PROBE;'
    });
    expect(readConstant).toHaveBeenCalledTimes(1);
    expect(readWorkgroupCount).toHaveBeenCalledTimes(1);
    graph.add(node);
    const compiled = graph.compile();
    try {
      expect(readConstant).toHaveBeenCalledTimes(1);
      // The workload and pipeline each read x once. A record also reads it for workgroups and constants.
      expect(readWorkgroupCount).toHaveBeenCalledTimes(recording ? 4 : 2);
      const record = getCompiledWGSLKernelNodeRecord(graph, 'kernel');
      if (recording) expect(record?.constants['PROBE']).toBe(3);
      else expect(record).toBeUndefined();
    } finally {
      compiled.destroy();
    }
  } finally {
    device.destroy();
  }
});

it('does not materialize a chunk-group record while recording is off', () => {
  readWorkgroupCount.mockClear();
  const device = createNullWebGPUDevice();
  Object.defineProperty(device, 'props', {
    value: {...device.props, _cacheShaders: false, _cachePipelines: false}
  });
  vi.spyOn(device, 'createComputePipeline').mockReturnValue({
    hash: '',
    destroy: vi.fn()
  } as unknown as ReturnType<Device['createComputePipeline']>);
  try {
    const graph = new GPUCommandGraph(device);
    graph.add(
      createGraphChunkGroupKernelNode(graph, {
        id: 'unrecorded-chunk-group',
        operation: 'ChunkGroupRecord',
        bindings: [],
        invocationCount: 17,
        body: '_ = index;'
      })
    );
    const compiled = graph.compile();
    try {
      // The workload reads the layout once. Each materialized record reads it again.
      expect(readWorkgroupCount).toHaveBeenCalledTimes(1);
      expect(getCompiledWGSLKernelNodeRecord(graph, 'unrecorded-chunk-group')).toBeUndefined();
    } finally {
      compiled.destroy();
    }
  } finally {
    device.destroy();
  }
});

it('captures a chunk-group record when recording begins after declaration', () => {
  const device = createNullWebGPUDevice();
  Object.defineProperty(device, 'props', {
    value: {...device.props, _cacheShaders: false, _cachePipelines: false}
  });
  vi.spyOn(device, 'createComputePipeline').mockReturnValue({
    hash: '',
    destroy: vi.fn()
  } as unknown as ReturnType<Device['createComputePipeline']>);
  try {
    const graph = new GPUCommandGraph(device);
    const props = {
      id: 'chunk-group',
      operation: 'ChunkGroupRecord',
      bindings: [],
      invocationCount: 17,
      body: '_ = index;'
    };
    const node = createGraphChunkGroupKernelNode(graph, props);
    props.body = '_ = 0u;';
    recordWGSLKernelNodes(graph);
    expect(getWGSLKernelNodeRecord(graph, 'chunk-group')).toBeUndefined();
    graph.add(node);
    const compiled = graph.compile();
    try {
      const record = getCompiledWGSLKernelNodeRecord(graph, 'chunk-group');
      expect(record).toMatchObject({
        body: '_ = index;',
        entryPoint: 'main',
        workgroupSize: [256, 1, 1],
        workgroups: [1, 1, 1],
        invocationCount: 17,
        constants: {},
        textures: []
      });
    } finally {
      compiled.destroy();
    }
  } finally {
    device.destroy();
  }
});
