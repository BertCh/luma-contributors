// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type ComputePass, type ComputePipeline} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/api';
import {GPUSegmentedReduction} from '@luma.gl/graph/gpu-primitives';
import {expect, it, vi} from 'vitest';
import {
  createSegmentSumNode,
  getSortedSegmentSumNodes
} from '../../src/analysis-core/kernels/sorted-segment-sums';
import {createNullWebGPUDevice} from '../utils/gpu-contributor-test-utils';
import * as kernels from '../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  recordWGSLKernelNodes,
  getWGSLKernelNodeRecord
} from '../../src/analysis-core/kernels/wgsl-kernel-nodes';

it('review B3 recording facts describe the returned reduction node', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const node = createSegmentSumNode(graph, {
      id: 'recorded',
      operation: 'RecordedSum',
      segmentCount: 2,
      input: createTransientView(graph, 'input', 'float32', 3),
      segmentOffsets: createTransientView(graph, 'offsets', 'uint32', 6),
      output: createTransientView(graph, 'output', 'float32', 5)
    });
    const record = getWGSLKernelNodeRecord(graph, node.id);
    expect(record).toBeDefined();
    const resources = node.resources as readonly {buffer: {length: number}}[];
    expect(record!.bindings.map(binding => binding.view.length)).toEqual(
      resources.map(resource => resource.buffer.length)
    );
    expect(record!.operation).toBe(node.workload?.operation);
    expect(record!.invocationCount).toBe(node.workload?.maximumInvocationCount);
  } finally {
    device.destroy();
  }
});

it.each([
  [16776960, true, 4294901760],
  [16776961, false, 4294902016],
  [16777215, false, 4294967040]
] as const)('review B4 %i segments respect the padded invocation ceiling', (segmentCount, delegates, maximumInvocationCount) => {
  const device = createNullWebGPUDevice();
  const delegated = vi.spyOn(GPUSegmentedReduction.prototype, 'getCommandNodes');
  try {
    const graph = new GPUCommandGraph(device);
    const node = createSegmentSumNode(graph, {
      id: 'boundary',
      operation: 'BoundarySum',
      segmentCount,
      input: createTransientView(graph, 'input', 'float32', 1),
      segmentOffsets: createTransientView(graph, 'offsets', 'uint32', segmentCount + 1),
      output: createTransientView(graph, 'output', 'float32', segmentCount)
    });
    expect(delegated).toHaveBeenCalledTimes(delegates ? 1 : 0);
    expect(node.workload?.maximumInvocationCount).toBe(maximumInvocationCount);
    expect(node.workload?.maximumInvocationCount).toBeLessThanOrEqual(0xffffffff);
  } finally {
    delegated.mockRestore();
    device.destroy();
  }
});

it.each([
  'input',
  'segmentOffsets',
  'output'
] as const)('review B5 rejects nonpacked direct %s', subject => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = {
      id: 'strided-direct',
      operation: 'DirectSum',
      segmentCount: 1,
      input: createTransientView(graph, 'input', 'float32', 3),
      segmentOffsets: createTransientView(graph, 'offsets', 'uint32', 3),
      output: createTransientView(graph, 'output', 'float32', 3)
    };
    const storage = props[subject];
    const strided = graph.createDataView(storage.buffer, {
      format: storage.format,
      length: 2,
      byteStride: 8
    });
    expect(() => createSegmentSumNode(graph, {...props, [subject]: strided})).toThrow(
      new RegExp(`strided-direct ${subject}.*packed`)
    );
  } finally {
    device.destroy();
  }
});

it.each([
  -1,
  0.5,
  NaN
])('review earlier count %s refuses before scratch and allows same-ID retry', segmentCount => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const segmentKeys = createTransientView(graph, 'keys', 'uint32', 1);
    const buffers = Reflect.get(graph, 'buffers') as Map<string, unknown>;
    const before = Array.from(buffers.keys());
    expect(() =>
      getSortedSegmentSumNodes(graph, {id: 'retry', operation: 'Count', segmentCount, segmentKeys})
    ).toThrow(/retry segmentCount/);
    expect(Array.from(buffers.keys())).toEqual(before);
    expect(
      getSortedSegmentSumNodes(graph, {
        id: 'retry',
        operation: 'Count',
        segmentCount: 0,
        segmentKeys
      }).length
    ).toBeGreaterThan(0);
  } finally {
    device.destroy();
  }
});

it.each([
  'sums',
  'weightSums'
] as const)('review earlier %s requires contributions before scratch', outputName => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const segmentKeys = createTransientView(graph, 'keys', 'uint32', 1);
    const output = createTransientView(graph, 'output', 'float32', 1);
    const buffers = Reflect.get(graph, 'buffers') as Map<string, unknown>;
    const before = Array.from(buffers.keys());
    expect(() =>
      getSortedSegmentSumNodes(graph, {
        id: 'missing',
        operation: 'Missing',
        segmentCount: 1,
        segmentKeys,
        [outputName]: output
      })
    ).toThrow(/missing.*Contributions/);
    expect(Array.from(buffers.keys())).toEqual(before);
  } finally {
    device.destroy();
  }
});

it.each([
  'sum',
  'min',
  'max'
] as const)('LUMA-115 delegates packed %s prefixes and sums after gather', reduction => {
  const device = createNullWebGPUDevice();
  const delegated = vi.spyOn(GPUSegmentedReduction.prototype, 'getCommandNodes');
  const localDescriptor = vi.spyOn(kernels, 'createPreflightedWGSLKernelNode');
  const localFactory = vi.spyOn(kernels, 'createWGSLKernelNode');
  try {
    const graph = new GPUCommandGraph(device);
    const inputStorage = createTransientView(graph, 'input', 'float32', 8);
    const offsetStorage = createTransientView(graph, 'offsets', 'uint32', 8);
    const outputStorage = createTransientView(graph, 'output', 'float32', 8);
    const input = graph.createDataView(inputStorage.buffer, {
      format: 'float32',
      length: 4,
      byteOffset: 4
    });
    const segmentOffsets = graph.createDataView(offsetStorage.buffer, {
      format: 'uint32',
      length: 5,
      byteOffset: 4
    });
    const output = graph.createDataView(outputStorage.buffer, {
      format: 'float32',
      length: 4,
      byteOffset: 4
    });
    const node = createSegmentSumNode(graph, {
      id: 'prefix',
      reduction,
      operation: 'AnalysisSum',
      segmentCount: 2,
      input,
      segmentOffsets,
      output
    });
    expect(delegated).toHaveBeenCalledTimes(1);
    expect(localDescriptor).not.toHaveBeenCalled();
    expect(localFactory).not.toHaveBeenCalled();
    const reducer = delegated.mock.contexts[0] as GPUSegmentedReduction<'float32'>;
    expect(reducer.operation).toBe(reduction);
    expect(reducer.input).toBe(input);
    expect(reducer.segmentOffsets.length).toBe(3);
    expect(reducer.output.length).toBe(2);
    expect(reducer.segmentOffsets.byteOffset).toBe(4);
    expect(reducer.output.byteOffset).toBe(4);
    expect(node.id).toBe('prefix');
    expect(node.workload?.operation).toBe('AnalysisSum');
    getSortedSegmentSumNodes(graph, {
      id: 'sorted',
      operation: 'AnalysisSum',
      segmentCount: 2,
      segmentKeys: createTransientView(graph, 'keys', 'uint32', 4),
      reductions: [{name: 'total', contributions: input, output}]
    });
    expect(delegated).toHaveBeenCalledTimes(2);
  } finally {
    localFactory.mockRestore();
    localDescriptor.mockRestore();
    delegated.mockRestore();
    device.destroy();
  }
});

it('LUMA-115 retains zero-segment, gated, extra-resource and alias routes', () => {
  const device = createNullWebGPUDevice();
  const delegated = vi.spyOn(GPUSegmentedReduction.prototype, 'getCommandNodes');
  try {
    const graph = new GPUCommandGraph(device);
    const input = createTransientView(graph, 'input', 'float32', 4);
    const output = createTransientView(graph, 'output', 'float32', 2);
    const segmentOffsets = createTransientView(graph, 'offsets', 'uint32', 3);
    const props = {
      id: 'local',
      operation: 'AnalysisSum',
      segmentCount: 2,
      input,
      segmentOffsets,
      output
    };
    const dispatch = createTransientView(
      graph,
      'dispatch',
      'uint32',
      3,
      Buffer.STORAGE | Buffer.INDIRECT
    );
    const indirectCondition = {
      id: 'indirect-gate',
      source: 'gpu',
      mode: 'indirect',
      buffer: dispatch.buffer
    } as const;
    const indirectResources = [{buffer: dispatch, usage: 'indirect'}] as const;
    const indirectNode = createSegmentSumNode(graph, {
      ...props,
      condition: indirectCondition,
      extraResources: indirectResources
    });
    expect(indirectNode.condition).toBe(indirectCondition);
    expect(indirectNode.resources?.at(-1)).toEqual(indirectResources[0]);
    expect(indirectNode.workload?.variant).toBe('segment-sum');
    for (const options of [
      {segmentCount: 0},
      {condition: {id: 'gate', source: 'cpu' as const, evaluate: () => true}},
      {extraResources: []},
      {output: input},
      {reduction: 'min' as const, extraResources: []}
    ]) {
      expect(createSegmentSumNode(graph, {...props, ...options}).id).toBe('local');
    }
    expect(delegated).not.toHaveBeenCalled();
  } finally {
    delegated.mockRestore();
    device.destroy();
  }
});

it.each([
  {description: 'one buffer', distinctWrappers: false},
  {description: 'two wrappers with one native handle', distinctWrappers: true}
])('admits a separate output override when the imports default to $description', ({
  distinctWrappers
}) => {
  const device = createNullWebGPUDevice();
  const bufferProps = {byteLength: 80, usage: Buffer.STORAGE};
  const backing = device.createBuffer(bufferProps);
  const outputDefault = distinctWrappers ? device.createBuffer(bufferProps) : backing;
  if (distinctWrappers) {
    const handle = {};
    Object.defineProperty(backing, 'handle', {value: handle});
    Object.defineProperty(outputDefault, 'handle', {value: handle});
  }
  const replacement = device.createBuffer(bufferProps);
  const encoder = device.createCommandEncoder();
  const dispatch = vi.fn();
  Object.defineProperty(device, 'props', {
    value: {...device.props, _cachePipelines: false}
  });
  vi.spyOn(device, 'createComputePipeline').mockReturnValue({destroy() {}} as ComputePipeline);
  vi.spyOn(encoder, 'beginComputePass').mockReturnValue({
    props: {},
    setPipeline: vi.fn(),
    setBindings: vi.fn(),
    pushDebugGroup: vi.fn(),
    popDebugGroup: vi.fn(),
    end: vi.fn(),
    dispatch
  } as unknown as ComputePass);
  try {
    const graph = new GPUCommandGraph(device);
    const inputHandle = graph.importBuffer({id: 'input', ...bufferProps}, backing);
    const outputHandle = graph.importBuffer({id: 'output', ...bufferProps}, outputDefault);
    expect(inputHandle).not.toBe(outputHandle);
    const input = graph.createDataView(inputHandle, {format: 'float32', length: 4});
    const output = graph.createDataView(outputHandle, {
      format: 'float32',
      length: 16,
      byteOffset: 16
    });
    const segmentOffsets = createTransientView(graph, 'offsets', 'uint32', 2);
    const node = createSegmentSumNode(graph, {
      id: 'aliased',
      operation: 'AnalysisSum',
      segmentCount: 1,
      input,
      segmentOffsets,
      output
    });
    graph.add(node);
    const compiled = graph.compile();
    try {
      expect(() => compiled.encode(encoder, {parameters: undefined})).toThrow(
        'GPUCommandGraph imported buffers "input" and "output" resolve to the same physical buffer'
      );
      expect(dispatch).not.toHaveBeenCalled();
      compiled.encode(encoder, {parameters: undefined, buffers: {output: replacement}});
      expect(dispatch).toHaveBeenCalledTimes(1);
      expect(
        compiled.getExecutionPlan({
          maximumInvocationCount: 256,
          maximumWriteByteLength: 4
        }).oversizedStepCount
      ).toBe(0);
      expect(node.workload?.writeByteLength).toBe(4);
    } finally {
      compiled.destroy();
    }
  } finally {
    encoder.destroy();
    replacement.destroy();
    if (distinctWrappers) outputDefault.destroy();
    backing.destroy();
    device.destroy();
  }
});

it('preflights the full output even when the active prefix would fit', () => {
  const device = createNullWebGPUDevice();
  const delegated = vi.spyOn(GPUSegmentedReduction.prototype, 'getCommandNodes');
  try {
    device.limits.maxStorageBufferBindingSize = 16;
    const graph = new GPUCommandGraph(device);
    expect(() =>
      createSegmentSumNode(graph, {
        id: 'spare-tail',
        operation: 'AnalysisSum',
        segmentCount: 1,
        input: createTransientView(graph, 'input', 'float32', 1),
        segmentOffsets: createTransientView(graph, 'offsets', 'uint32', 2),
        output: createTransientView(graph, 'output', 'float32', 20)
      })
    ).toThrow(
      'AnalysisSum: kernel spare-tail binding segmentOutput needs 80 bytes, above the device limit of 16'
    );
    expect(delegated).not.toHaveBeenCalled();
  } finally {
    delegated.mockRestore();
    device.destroy();
  }
});
