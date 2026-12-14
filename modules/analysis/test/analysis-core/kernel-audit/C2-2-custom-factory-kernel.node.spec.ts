// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Bindings, type ComputePass} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {
  getCompiledWGSLKernelNodeRecord,
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  getPointCloudChunkKernelNodes,
  getPointCloudRuntimeKernelNodes
} from '../../../src/pointcloud-analysis/operations/pointcloud-chunk-kernel-nodes';
import {createCellRowKernelNode} from '../../../src/gpu-spatial-analysis/cell-aggregation/cell-row-kernel';
import {createCellLevelKernelNode} from '../../../src/gpu-spatial-analysis/cell-aggregation/cell-level-kernel';
import {GPUCellTopology} from '../../../src/gpu-spatial-analysis/cell-topology/gpu-cell-topology';
import {
  createNullWebGPUDevice,
  createVectorView,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';

type CreateFixtureView = <Format extends 'float32' | 'uint32' | 'uint32x2'>(
  id: string,
  format: Format,
  length: number
) => GraphDataView<Format>;

class CellInputBinding {
  name = 'values';
  readonly type = 'u32';
  readonly access = 'read';
  readonly components = 1;

  constructor(public currentView: GraphDataView<'uint32'>) {}

  get view() {
    return this.currentView;
  }
}

const factories = {
  'point-cloud'(graph: GPUCommandGraph, createView: CreateFixtureView) {
    const values = createView('values', 'float32', 1);
    const result = createView('result', 'float32', 1);
    const replacement = createView('replacement', 'uint32', 1);
    const inputs = {values};
    let outputReads = 0;
    const outputs = {
      get result() {
        outputReads += 1;
        return outputReads === 1 ? result : replacement;
      }
    };
    const nodes = getPointCloudRuntimeKernelNodes(graph, {
      id: 'point-cloud',
      length: 1,
      inputs,
      outputs,
      preciseNorms: true,
      body: 'writeResult(index, readValues(index));'
    });
    expect(outputReads).toBe(1);
    return {
      nodes,
      bindingNames: ['chunkParameters', 'values', 'result'],
      dataBufferIds: [['values', 'result']],
      mutateBindings() {
        inputs.values = result;
        Object.assign(outputs, {extra: result});
      }
    };
  },
  'cell-row'(graph: GPUCommandGraph, createView: CreateFixtureView) {
    const parameters = createView('chunk-parameters', 'uint32', 3);
    const values = createView('values', 'uint32', 1);
    const result = createView('result', 'uint32', 1);
    const input = new CellInputBinding(values);
    const bindings = [
      input,
      {
        name: 'result',
        view: result,
        type: 'u32' as const,
        access: 'read_write' as const,
        components: 1
      }
    ];
    return {
      nodes: [
        createCellRowKernelNode(graph, {
          id: 'cell-row',
          operation: 'CellRowProbe',
          variant: 'copy',
          length: 1,
          parameters,
          bindings,
          body: 'result[resultOffset + index] = values[valuesOffset + index];'
        })
      ],
      bindingNames: ['chunkParameters', 'values', 'result'],
      dataBufferIds: [['values', 'result']],
      mutateBindings() {
        input.name = 'replacement';
        input.currentView = result;
        bindings.reverse();
      }
    };
  },
  'cell-level'(graph: GPUCommandGraph, createView: CreateFixtureView) {
    const values = createView('values', 'uint32', 1);
    const result = createView('result', 'uint32', 1);
    const input = new CellInputBinding(values);
    const bindings = [
      input,
      {name: 'result', view: result, type: 'u32' as const, access: 'read_write' as const}
    ];
    const {node, uploads} = createCellLevelKernelNode(
      graph,
      {
        id: 'cell-level',
        operation: 'CellLevelProbe',
        invocationCount: 1,
        bindings,
        body: 'result[resultOffset + index] = values[valuesOffset + index] + ROW_COUNT;'
      },
      {ROW_COUNT: 1}
    );
    return {
      nodes: [...uploads, node],
      bindingNames: ['cellParameters', 'values', 'result'],
      dataBufferIds: [['values', 'result']],
      mutateBindings() {
        input.name = 'replacement';
        input.currentView = result;
        bindings.reverse();
      }
    };
  },
  'cell-topology'(graph: GPUCommandGraph, createView: CreateFixtureView) {
    const cells = createVectorView(
      'cells',
      'uint32x2',
      [1, 257].map((length, chunk) => createView(`cells-${chunk}`, 'uint32x2', length))
    );
    const parents = createVectorView(
      'parents',
      'uint32x2',
      [1, 257].map((length, chunk) => createView(`parents-${chunk}`, 'uint32x2', length))
    );
    const output = {cells: parents};
    return {
      nodes: new GPUCellTopology({
        id: 'cell-topology',
        family: 's2',
        cells,
        operation: {type: 'parent', resolution: 0},
        output
      }).getCommandNodes(graph),
      bindingNames: ['chunkParameters', 'cells', 'outCells'],
      dataBufferIds: [
        ['cells-0', 'parents-0'],
        ['cells-1', 'parents-1']
      ],
      mutateBindings() {
        output.cells = cells;
      }
    };
  }
};

for (const [name, createNodes] of Object.entries(factories)) {
  it(`${name} publishes the captured WGSL and layout for every compute node`, () => {
    const device = createNullWebGPUDevice();
    Object.defineProperty(device, 'props', {
      value: {...device.props, _cacheShaders: false, _cachePipelines: false}
    });
    Object.defineProperty(device, 'createComputePipeline', {
      value: () => ({hash: '', destroy: () => {}})
    });
    const encoder = device.createCommandEncoder();
    const setBindings = vi.fn<(bindings: Bindings) => void>();
    const dispatch = vi.fn<ComputePass['dispatch']>();
    vi.spyOn(encoder, 'beginComputePass').mockReturnValue({
      props: {},
      setPipeline: vi.fn(),
      setBindings,
      pushDebugGroup: vi.fn(),
      popDebugGroup: vi.fn(),
      end: vi.fn(),
      dispatch
    } as unknown as ComputePass);
    const copyBufferToBuffer = vi.spyOn(encoder, 'copyBufferToBuffer');
    const buffers = new Map<string, Buffer>();
    try {
      const graph = new GPUCommandGraph(device);
      recordWGSLKernelNodes(graph);
      const createView: CreateFixtureView = (id, format, length) => {
        const props = {
          id,
          byteLength: length * (format === 'uint32x2' ? 8 : 4),
          usage: Buffer.STORAGE
        };
        const buffer = device.createBuffer(props);
        buffers.set(id, buffer);
        return graph.createDataView(graph.importBuffer(props, buffer), {format, length});
      };
      const {nodes, bindingNames, dataBufferIds, mutateBindings} = createNodes(graph, createView);
      const compute = nodes.filter(node => node.type === 'compute');
      expect(compute).toHaveLength(name === 'cell-topology' ? 2 : 1);
      const descriptions = compute.map(node => node.kernel);
      mutateBindings();
      const pipelines = getGPUCommandNodeKernelSources(compute);
      expect(pipelines).toHaveLength(compute.length);
      const expectedBindings = bindingNames.map((bindingName, location) => ({
        name: bindingName,
        group: 0,
        location,
        type: location === bindingNames.length - 1 ? 'storage' : 'read-only-storage'
      }));
      for (const [index, node] of compute.entries()) {
        const kernel = node.kernel!;
        const record = getWGSLKernelNodeRecord(graph, node.id)!;
        expect(kernel).toBe(descriptions[index]);
        expect(kernel).toEqual({
          entryPoint: 'main',
          workgroupSize: [256, 1, 1],
          bindings: expectedBindings,
          source: record.source
        });
        expect(kernel.source).toContain('@compute @workgroup_size(256)\nfn main(');
        expect(Object.isFrozen(kernel)).toBe(true);
        expect(Object.isFrozen(kernel.workgroupSize)).toBe(true);
        expect(Object.isFrozen(kernel.bindings)).toBe(true);
        expect(kernel.bindings.every(Object.isFrozen)).toBe(true);
        expect(record.entryPoint).toBe(kernel.entryPoint);
        expect(record.workgroupSize).toEqual(kernel.workgroupSize);
        expect(record.bindings.map(binding => binding.name)).toEqual(bindingNames);
        expect(node.resources).toEqual(
          record.bindings.map(binding => ({
            buffer: binding.view,
            usage: binding.access === 'read' ? 'storage-read' : 'storage-read-write'
          }))
        );
        expect(record.workgroups).toEqual([index + 1, 1, 1]);
        expect(pipelines[index]).toMatchObject({
          source: kernel.source,
          entryPoint: kernel.entryPoint,
          shaderLayout: {bindings: expectedBindings}
        });
      }
      for (const node of nodes) graph.add(node);
      const compiled = graph.compile({kernelMetadata: 'source'});
      try {
        compiled.encode(encoder, {parameters: undefined});
        expect(dispatch.mock.calls).toEqual(compute.map((_, index) => [index + 1, 1, 1]));
        expect(setBindings).toHaveBeenCalledTimes(compute.length);
        const parameterBuffer =
          buffers.get('chunk-parameters') ??
          copyBufferToBuffer.mock.calls[0]?.[0].destinationBuffer;
        expect(parameterBuffer).toBeDefined();
        for (const [index, [bindings]] of setBindings.mock.calls.entries()) {
          const expectedBuffers = [
            parameterBuffer,
            ...dataBufferIds[index].map(id => buffers.get(id)!)
          ];
          expect(Object.keys(bindings)).toEqual(bindingNames);
          for (const [location, bindingName] of bindingNames.entries()) {
            const binding = bindings[bindingName];
            expect(binding && 'buffer' in binding ? binding.buffer : undefined).toBe(
              expectedBuffers[location]
            );
          }
        }
        for (const node of compute) {
          const preflight = compiled.preflight.nodes.find(candidate => candidate.id === node.id);
          expect(preflight?.kernel).toEqual(node.kernel);
          expect(getCompiledWGSLKernelNodeRecord(graph, node.id)?.source).toBe(node.kernel!.source);
        }
      } finally {
        compiled.destroy();
      }
    } finally {
      encoder.destroy();
      for (const buffer of buffers.values()) buffer.destroy();
      device.destroy();
    }
  });
}

it('records the author-written cell-level body and declarations before parameter substitution', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const result = createTransientView(graph, 'result', 'uint32', 1);
    const body = 'result[resultOffset + index] = ROW_COUNT;';
    const declarations = 'fn getCapacity() -> u32 { return CAPACITY; }';
    const {node} = createCellLevelKernelNode(
      graph,
      {
        id: 'cell-level-author-text',
        operation: 'CellLevelProbe',
        invocationCount: 1,
        bindings: [{name: 'result', view: result, type: 'u32', access: 'read_write'}],
        declarations,
        body
      },
      {ROW_COUNT: 1, CAPACITY: 1}
    );
    const record = getWGSLKernelNodeRecord(graph, node.id);
    expect(record?.body).toBe(body);
    expect(record?.declarations).toBe(declarations);
    expect(record?.source).toContain('result[cellBindingOffset0() + index] = cellLevelField0();');
    expect(record?.source).toContain('fn getCapacity() -> u32 { return cellLevelField1(); }');
  } finally {
    device.destroy();
  }
});

it('generates direct point-cloud chunk declarations and accessors from the same view', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const result = createTransientView(graph, 'result', 'uint32', 1);
    const replacement = createTransientView(graph, 'replacement', 'float32', 1);
    const getResult = vi.fn<() => GraphDataView<'uint32'> | GraphDataView<'float32'>>(
      () => replacement
    );
    getResult.mockReturnValueOnce(result);
    const nodes = getPointCloudChunkKernelNodes(graph, {
      id: 'point-cloud-direct',
      length: 1,
      inputs: {},
      outputs: {
        get result() {
          return getResult();
        }
      },
      plan: {
        totalLength: 1,
        nonemptyChunkCount: 1,
        chunks: [{chunkIndex: 0, rowBase: 0, length: 1, views: {}}]
      },
      body: 'writeResult(index, index);'
    });
    expect(getResult).toHaveBeenCalledTimes(1);
    const source = nodes.find(node => node.type === 'compute')?.kernel?.source;
    expect(source).toContain('var<storage, read_write> result: array<u32>;');
    expect(source).toContain('fn writeResult(row: u32, value: u32)');
  } finally {
    device.destroy();
  }
});
