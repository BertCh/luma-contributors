// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type ComputePass, type ComputePipeline} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {
  getCompiledWGSLKernelNodeRecord,
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes,
  type WGSLKernelBinding
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {createClassificationKernelNode} from '../../../src/dataframe-analysis/column-classification/classification-kernel-node';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

it.each([
  {inspection: 'public metadata only', recording: false},
  {inspection: 'public metadata and private records', recording: true}
])('uses the declared collective bindings with $inspection', ({recording}) => {
  const device = createNullWebGPUDevice();
  Object.defineProperty(device, 'props', {
    value: {...device.props, _cacheShaders: false, _cachePipelines: false}
  });
  const createPipeline = vi.spyOn(device, 'createComputePipeline').mockReturnValue({
    hash: '',
    destroy: vi.fn()
  } as unknown as ComputePipeline);
  const encoder = device.createCommandEncoder();
  const setBindings = vi.fn();
  vi.spyOn(encoder, 'beginComputePass').mockReturnValue({
    props: {},
    setPipeline: vi.fn(),
    setBindings,
    pushDebugGroup: vi.fn(),
    popDebugGroup: vi.fn(),
    end: vi.fn(),
    dispatch: vi.fn()
  } as unknown as ComputePass);
  const bufferProps = {byteLength: 16, usage: Buffer.STORAGE};
  const originalBuffer = device.createBuffer(bufferProps);
  const reboundBuffer = device.createBuffer(bufferProps);
  try {
    const graph = new GPUCommandGraph(device);
    if (recording) recordWGSLKernelNodes(graph);
    const input = graph.createDataView(
      graph.importBuffer({id: 'input', ...bufferProps}, originalBuffer),
      {format: 'uint32', length: 2, byteOffset: 4}
    );
    const replacement = createTransientView(graph, 'replacement', 'uint32', 2);
    const binding: WGSLKernelBinding = {
      name: 'inputWords',
      view: input,
      type: 'u32',
      access: 'read'
    };
    const bindings = [binding];
    const props = {
      id: 'collective',
      operation: 'Classify',
      get bindings() {
        return bindings;
      },
      invocationCount: 32,
      workgroupSize: 32,
      workgroupCollective: true,
      body: 'workgroupBarrier();'
    };
    const readBindings = vi.spyOn(props, 'bindings', 'get');
    const node = createClassificationKernelNode(graph, props);

    binding.name = 'replacementWords';
    binding.view = replacement;
    bindings.push({...binding, name: 'extraWords'});
    props.id = 'renamed';
    expect(node.resources).toHaveLength(1);
    expect(node.resources?.[0]).toHaveProperty('buffer', input);
    expect(node.resources?.[0]).toHaveProperty('usage', 'storage-read');
    const declaredRecord = getWGSLKernelNodeRecord(graph, 'collective');
    if (recording) {
      expect(declaredRecord?.bindings[0].name).toBe('inputWords');
      expect(declaredRecord?.bindings[0].view).toBe(input);
    } else {
      expect(declaredRecord).toBeUndefined();
    }

    graph.add(node);
    const compiled = graph.compile({kernelMetadata: 'layout'});
    try {
      const expectedBindings = [
        {name: 'inputWords', location: 0, group: 0, type: 'read-only-storage'},
        {name: 'classificationParameters', location: 1, group: 0, type: 'uniform'}
      ];
      expect(compiled.preflight.nodes[0].kernel).toEqual({
        entryPoint: 'main',
        workgroupSize: [32, 1, 1],
        bindings: expectedBindings
      });
      expect(createPipeline.mock.calls[0][0]).toMatchObject({
        id: 'collective',
        shaderLayout: {bindings: expectedBindings}
      });
      const compiledRecord = getCompiledWGSLKernelNodeRecord(graph, 'collective');
      if (recording) {
        expect(compiledRecord?.bindings).toHaveLength(1);
        expect(compiledRecord?.bindings[0].name).toBe('inputWords');
        expect(compiledRecord?.bindings[0].view).toBe(input);
      } else {
        expect(compiledRecord).toBeUndefined();
      }

      compiled.encode(encoder, {parameters: undefined});
      compiled.encode(encoder, {parameters: undefined, buffers: {input: reboundBuffer}});
      expect(setBindings).toHaveBeenCalledTimes(2);
      expect(Object.keys(setBindings.mock.calls[1][0])).toEqual([
        'inputWords',
        'classificationParameters'
      ]);
      expect(setBindings.mock.calls[0][0].inputWords.buffer).toBe(originalBuffer);
      expect(setBindings.mock.calls[1][0].inputWords.buffer).toBe(reboundBuffer);
      expect(setBindings.mock.calls[1][0].inputWords).toMatchObject({offset: 0, size: 12});
      expect(readBindings).toHaveBeenCalledTimes(1);
    } finally {
      compiled.destroy();
    }
  } finally {
    reboundBuffer.destroy();
    originalBuffer.destroy();
    encoder.destroy();
    device.destroy();
  }
});
