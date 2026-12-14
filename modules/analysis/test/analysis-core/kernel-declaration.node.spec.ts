// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, Texture, type ComputePass, type ComputePipeline} from '@luma.gl/core';
import {
  GPUCommandGraph,
  createTransientView,
  type GPUGraphBufferUse as GraphBufferUse
} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {createGraphChunkGroupKernelNode} from '../../src/analysis-core/kernels/graph-chunk-groups';
import {
  createKernelBindingResolver,
  createWGSLKernelNode,
  createWGSLDispatchGate,
  getCompiledWGSLKernelNodeRecord,
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes,
  type WGSLKernelBinding,
  type WGSLKernelTextureBinding
} from '../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {createNullWebGPUDevice} from '../utils/gpu-contributor-test-utils';

const KERNEL_BUILDERS = [
  {kind: 'standard', createNode: createWGSLKernelNode},
  {kind: 'chunk group', createNode: createGraphChunkGroupKernelNode}
] as const;

function createPipelineSpy(device: ReturnType<typeof createNullWebGPUDevice>) {
  Object.defineProperty(device, 'props', {
    value: {...device.props, _cacheShaders: false, _cachePipelines: false}
  });
  return vi.spyOn(device, 'createComputePipeline').mockReturnValue({
    hash: '',
    destroy: vi.fn()
  } as unknown as ComputePipeline);
}

it.each(
  KERNEL_BUILDERS
)('captures $kind binding descriptors for recording, compilation and encoding', ({
  kind,
  createNode
}) => {
  const device = createNullWebGPUDevice();
  const createPipeline = createPipelineSpy(device);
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
    recordWGSLKernelNodes(graph);
    const inputHandle = graph.importBuffer({id: 'input', ...bufferProps}, originalBuffer);
    const input = graph.createDataView(inputHandle, {format: 'uint32', length: 2, byteOffset: 4});
    const replacement = createTransientView(graph, 'replacement', 'uint32', 2);
    const originalExtra = createTransientView(graph, 'extra', 'uint32', 1);
    let extraBuffer = originalExtra;
    class ExtraResource implements GraphBufferUse {
      get buffer() {
        return extraBuffer;
      }

      get usage() {
        return 'storage-read' as const;
      }
    }
    const binding: WGSLKernelBinding = {name: 'values', view: input, type: 'u32', access: 'read'};
    const bindings = [binding];
    const constants = {SCALE: 3};
    const condition = {id: 'enabled', source: 'cpu', evaluate: () => true} as const;
    const body =
      kind === 'standard'
        ? '_ = values[valuesOffset + index] * SCALE;'
        : '_ = values[valuesOffset + index];';
    const props = {
      id: 'snapshot',
      operation: 'KernelDeclaration',
      bindings,
      extraResources: [new ExtraResource()],
      condition,
      invocationCount: 2,
      workgroupSize: 32,
      declarations: kind === 'standard' ? 'override SCALE: u32;' : undefined,
      constants,
      body
    };
    const node = createNode(graph, props);

    binding.name = 'replacement';
    binding.view = replacement;
    bindings.push({...binding, name: 'another'});
    constants.SCALE = 9;
    extraBuffer = replacement;
    props.condition = {...condition, evaluate: () => false};
    props.invocationCount = 100;
    props.workgroupSize = 64;
    props.body = '_ = 0u;';

    expect(node.condition).toBe(condition);
    expect(node.resources?.[0]).toMatchObject({usage: 'storage-read'});
    expect(node.resources?.[0]).toHaveProperty('buffer', input);
    expect(node.resources?.[1]).toHaveProperty('buffer', originalExtra);
    expect(node.resources?.[1]).toHaveProperty('usage', 'storage-read');
    const declaredRecord = getWGSLKernelNodeRecord(graph, node.id);
    expect(declaredRecord?.bindings[0].view).toBe(input);
    expect(declaredRecord?.bindings[0].name).toBe('values');

    graph.add(node);
    const compiled = graph.compile();
    try {
      const record = getCompiledWGSLKernelNodeRecord(graph, node.id);
      expect(record).toMatchObject({body, invocationCount: 2, workgroupSize: [32, 1, 1]});
      expect(record?.bindings).toHaveLength(1);
      expect(record?.bindings[0].name).toBe('values');
      expect(record?.bindings[0].view).toBe(input);
      const pipeline = createPipeline.mock.calls[0][0];
      expect(pipeline.shaderLayout?.bindings[0].name).toBe('values');
      expect(pipeline.shaderLayout?.bindings).toHaveLength(kind === 'standard' ? 1 : 2);
      if (kind === 'standard') {
        expect(record?.constants).toMatchObject({SCALE: 3, INVOCATION_COUNT: 2});
        expect(pipeline.constants).toEqual(record?.constants);
      }

      compiled.encode(encoder, {parameters: undefined});
      compiled.encode(encoder, {parameters: undefined, buffers: {input: reboundBuffer}});
      compiled.encode(encoder, {parameters: undefined, buffers: {input: reboundBuffer}});
      compiled.encode(encoder, {parameters: undefined});
      expect(setBindings).toHaveBeenCalledTimes(4);
      expect(setBindings.mock.calls[2][0]).toBe(setBindings.mock.calls[1][0]);
      expect(setBindings.mock.calls[3][0].values.buffer).toBe(originalBuffer);
      expect(setBindings.mock.calls[0][0].values.buffer).toBe(originalBuffer);
      expect(setBindings.mock.calls[1][0].values.buffer).toBe(reboundBuffer);
      expect(setBindings.mock.calls[1][0].values).toMatchObject({offset: 0, size: 12});
      expect(setBindings.mock.calls[1][0]).not.toHaveProperty('replacement');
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

it.each(KERNEL_BUILDERS)('publishes the $kind layout through upstream graph compilation', ({
  kind,
  createNode
}) => {
  const device = createNullWebGPUDevice();
  const createPipeline = createPipelineSpy(device);
  try {
    const graph = new GPUCommandGraph(device);
    const output = createTransientView(graph, 'output', 'uint32', 2);
    const props = {
      id: 'metadata',
      operation: 'KernelDeclaration',
      bindings: [
        {name: 'result', view: output, type: 'u32', access: 'read_write'}
      ] satisfies WGSLKernelBinding[],
      invocationCount: 2,
      workgroupSize: 64,
      body: 'result[resultOffset + index] = index;'
    };
    const node = createNode(graph, props);
    graph.add(node);
    const compiled = graph.compile({kernelMetadata: 'layout'});
    try {
      const bindings = [{name: 'result', type: 'storage', group: 0, location: 0}];
      if (kind === 'chunk group') {
        bindings.push({name: 'graphChunkGroupParameters', type: 'uniform', group: 0, location: 1});
      }
      expect(compiled.preflight.nodes[0].kernel).toEqual({
        entryPoint: 'main',
        workgroupSize: [64, 1, 1],
        bindings
      });
      expect(createPipeline.mock.calls[0][0].shaderLayout?.bindings).toEqual(bindings);
      expect(getCompiledWGSLKernelNodeRecord(graph, node.id)).toBeUndefined();
    } finally {
      compiled.destroy();
    }
  } finally {
    device.destroy();
  }
});

it('reuses unchanged ranges on texture rebind and retries interrupted resolutions', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const view = createTransientView(graph, 'values', 'uint32', 2);
  const textureProps = {format: 'r32float', width: 2, height: 2, usage: Texture.SAMPLE} as const;
  const texture = graph.createTextureView(
    graph.createTransientTexture({id: 'field', ...textureProps})
  );
  const first = device.createTexture(textureProps);
  const second = device.createTexture(textureProps);
  const buffer = device.createBuffer({byteLength: 8, usage: Buffer.STORAGE});
  const replacement = device.createBuffer({byteLength: 8, usage: Buffer.STORAGE});
  try {
    const resolve = createKernelBindingResolver(
      [{name: 'values', view, type: 'u32', access: 'read'}],
      [{name: 'field', texture, sampleType: 'unfilterable-float'}]
    );
    const initial = resolve({getBuffer: () => buffer, getTextureView: () => first.view});
    const rebound = resolve({getBuffer: () => buffer, getTextureView: () => second.view});
    expect(rebound['values']).toBe(initial['values']);
    expect(initial['field']).toBe(first.view);
    expect(rebound['field']).toBe(second.view);
    expect(() =>
      resolve({
        getBuffer: () => replacement,
        getTextureView: () => {
          throw new Error('unavailable');
        }
      })
    ).toThrow('unavailable');
    expect(resolve({getBuffer: () => buffer, getTextureView: () => second.view})).toBe(rebound);
    const retried = resolve({getBuffer: () => replacement, getTextureView: () => first.view});
    expect(retried['values']).toHaveProperty('buffer', replacement);
    expect(retried['field']).toBe(first.view);
  } finally {
    replacement.destroy();
    buffer.destroy();
    second.destroy();
    first.destroy();
    device.destroy();
  }
});

it('captures a sampled texture descriptor and publishes its original layout after storage', () => {
  const device = createNullWebGPUDevice();
  const createPipeline = createPipelineSpy(device);
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const input = createTransientView(graph, 'input', 'uint32', 2);
    const textureProps = {format: 'r32float', width: 2, height: 2, usage: Texture.SAMPLE} as const;
    const original = graph.createTextureView(
      graph.createTransientTexture({id: 'original', ...textureProps})
    );
    const replacement = graph.createTextureView(
      graph.createTransientTexture({id: 'replacement', ...textureProps})
    );
    const texture: WGSLKernelTextureBinding = {
      name: 'sampledValues',
      texture: original,
      sampleType: 'unfilterable-float'
    };
    const node = createWGSLKernelNode(graph, {
      id: 'sample',
      operation: 'KernelDeclaration',
      bindings: [{name: 'values', view: input, type: 'u32', access: 'read'}],
      textures: [texture],
      invocationCount: 2,
      body: '_ = textureLoad(sampledValues, vec2i(0), 0).x;'
    });
    texture.name = 'replacement';
    texture.texture = replacement;
    texture.sampleType = 'float';
    expect(node.resources?.[1]).toHaveProperty('texture', original);
    graph.add(node);
    const compiled = graph.compile({kernelMetadata: 'layout'});
    try {
      const sampledBinding = {name: 'sampledValues', type: 'texture', group: 0, location: 1};
      expect(compiled.preflight.nodes[0].kernel?.bindings[1]).toEqual(sampledBinding);
      expect(createPipeline.mock.calls[0][0].shaderLayout?.bindings[1]).toEqual({
        ...sampledBinding,
        viewDimension: '2d',
        sampleType: 'unfilterable-float'
      });
      const recordedTexture = getCompiledWGSLKernelNodeRecord(graph, node.id)?.textures[0];
      expect(recordedTexture?.texture).toBe(original);
      expect(recordedTexture?.name).toBe('sampledValues');
    } finally {
      compiled.destroy();
    }
  } finally {
    device.destroy();
  }
});

it.each([
  -1, 0.5, 0x100000000
])('rejects invalid invocation count %s before dispatch padding', invocationCount => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = {
      id: 'invalid-count',
      operation: 'KernelDeclaration',
      bindings: [],
      invocationCount,
      body: '_ = index;'
    };
    expect(() => createWGSLKernelNode(graph, {...props, workgroupSize: 32})).toThrow(
      /invocationCount/
    );
    expect(() => createWGSLKernelNode(graph, {...props, guardIndex: false})).toThrow(
      /invocationCount/
    );
    expect(() =>
      createWGSLDispatchGate(graph, {
        id: props.id,
        operation: props.operation,
        shapes: [[invocationCount, 32]]
      })
    ).toThrow(/invocationCount/);
    expect(createWGSLKernelNode(graph, {...props, invocationCount: 0})).toMatchObject({
      workload: {maximumInvocationCount: 0, maximumWorkgroupCount: 1}
    });
  } finally {
    device.destroy();
  }
});

it.each([
  'maxComputeWorkgroupSizeX',
  'maxComputeInvocationsPerWorkgroup'
] as const)('rejects a 512-lane workgroup at declaration when %s is 256', limit => {
  const device = createNullWebGPUDevice();
  Object.defineProperty(device, 'limits', {
    value: {
      ...device.limits,
      maxComputeInvocationsPerWorkgroup: 512,
      maxComputeWorkgroupSizeX: 512,
      [limit]: 256
    }
  });
  try {
    const graph = new GPUCommandGraph(device);
    expect(() =>
      createWGSLKernelNode(graph, {
        id: 'oversized-kernel',
        operation: 'KernelDeclaration',
        bindings: [],
        invocationCount: 1,
        workgroupSize: 512,
        body: '_ = index;'
      })
    ).toThrow('oversized-kernel workgroupSize must be at most 256');
  } finally {
    device.destroy();
  }
});

it('accepts an explicit workgroup size on a null device reporting WebGPU limits', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const node = createWGSLKernelNode(graph, {
      id: 'null-device-kernel',
      operation: 'KernelDeclaration',
      bindings: [],
      invocationCount: 1,
      workgroupSize: 64,
      body: '_ = index;'
    });
    expect(node).toMatchObject({kernel: {workgroupSize: [64, 1, 1]}});
  } finally {
    device.destroy();
  }
});

it.each([0, undefined])('rejects a null device reporting a dispatch limit of %s', limit => {
  const device = createNullWebGPUDevice();
  try {
    Object.defineProperty(device.limits, 'maxComputeWorkgroupsPerDimension', {value: limit});
    const graph = new GPUCommandGraph(device);
    expect(() =>
      createWGSLKernelNode(graph, {
        id: 'null-device-kernel',
        operation: 'KernelDeclaration',
        bindings: [],
        invocationCount: 1,
        workgroupSize: 64,
        body: '_ = index;'
      })
    ).toThrow('maxComputeWorkgroupsPerDimension must be a positive integer');
  } finally {
    device.destroy();
  }
});

it.each([
  {name: 'maxComputeWorkgroupSizeX', limit: 0},
  {name: 'maxComputeWorkgroupSizeX', limit: undefined},
  {name: 'maxComputeInvocationsPerWorkgroup', limit: 0},
  {name: 'maxComputeInvocationsPerWorkgroup', limit: undefined}
])('rejects an explicit workgroup size when $name reports $limit', ({name, limit}) => {
  const device = createNullWebGPUDevice();
  Object.defineProperty(device, 'limits', {value: {...device.limits, [name]: limit}});
  try {
    expect(() =>
      createWGSLKernelNode(new GPUCommandGraph(device), {
        id: 'unavailable-workgroup-size',
        operation: 'KernelDeclaration',
        bindings: [],
        invocationCount: 1,
        workgroupSize: 64,
        body: '_ = index;'
      })
    ).toThrow(`unavailable-workgroup-size workgroupSize must be at most ${limit}`);
  } finally {
    device.destroy();
  }
});
