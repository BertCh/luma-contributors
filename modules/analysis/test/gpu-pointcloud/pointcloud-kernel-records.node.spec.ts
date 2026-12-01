// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it, vi} from 'vitest';
import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {
  recordWGSLKernelNodes,
  getWGSLKernelNodeRecord
} from '../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {createGraphChunkGroupKernelNode} from '../../src/analysis-core/kernels/graph-chunk-groups';
import {createClassificationKernelNode} from '../../src/dataframe-analysis/column-classification/classification-kernel-node';
import {
  getPointCloudChunkKernelNodes,
  getPointCloudRuntimeKernelNodes
} from '../../src/pointcloud-analysis/operations/pointcloud-chunk-kernel-nodes';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../utils/gpu-contributor-test-utils';

for (const factory of ['point-cloud', 'shared-rows', 'classification-collective'] as const) {
  it(`${factory} records the actual module, dispatch and writable binding`, () => {
    const graph = new GPUCommandGraph(createNullWebGPUDevice());
    recordWGSLKernelNodes(graph);
    const output = createTransientView(graph, 'recorded-output', 'uint32', 256);
    const props = {
      id: 'recorded-kernel',
      operation: 'RecordingProbe',
      invocationCount: 256,
      bindings: [
        {name: 'result', view: output, type: 'u32' as const, access: 'read_write' as const}
      ],
      body: 'result[resultOffset + index] = index;'
    };
    const nodes =
      factory === 'point-cloud'
        ? getPointCloudRuntimeKernelNodes(graph, {
            id: props.id,
            length: 256,
            inputs: {},
            outputs: {result: output},
            body: 'writeResult(index, index);'
          })
        : [
            factory === 'shared-rows'
              ? createGraphChunkGroupKernelNode(graph, props)
              : createClassificationKernelNode(graph, {...props, workgroupCollective: true})
          ];
    const node = nodes.find(
      node => node.id === (factory === 'point-cloud' ? `${props.id}-chunk-0` : props.id)
    )!;
    const record = getWGSLKernelNodeRecord(graph, node.id);
    expect(record, node.id).toBeDefined();
    const [compiled] = getGPUCommandNodeKernelSources([node]);
    expect(record!.source).toBe(compiled.source);
    expect(record!.workgroups).toEqual([1, 1, 1]);
    expect(record!.invocationCount).toBe(256);
    expect(record!.bindings.find(binding => binding.name === 'result')).toMatchObject({
      view: output,
      access: 'read_write'
    });
    expect(record!.constants).toEqual(compiled.constants);
  });
}

it.each([
  'direct',
  'runtime'
] as const)('%s point-cloud chunk factory generates and records the same captured author text', route => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const body = 'writeResult(index, pointValue());';
    const declarations = 'fn pointValue() -> u32 { return 1u; }';
    const getBody = vi.fn(() => 'writeResult(index, 2u);').mockReturnValueOnce(body);
    const getDeclarations = vi.fn(() => '').mockReturnValueOnce(declarations);
    const rows = [0, 1].map(chunkIndex => ({
      chunkIndex,
      rowBase: chunkIndex,
      length: 1,
      views: {result: createTransientView(graph, `result-${chunkIndex}`, 'uint32', 1)}
    }));
    class AuthorText {
      get body() {
        return getBody();
      }
      get declarations() {
        return getDeclarations();
      }
    }
    const props = Object.assign(new AuthorText(), {
      id: 'point-cloud-author-text',
      length: 2,
      inputs: {},
      outputs:
        route === 'direct'
          ? rows[0].views
          : {result: createTransientView(graph, 'runtime-result', 'uint32', 2)},
      plan: {totalLength: 2, nonemptyChunkCount: 2, chunks: rows}
    });
    const nodes =
      route === 'direct'
        ? getPointCloudChunkKernelNodes(graph, props)
        : getPointCloudRuntimeKernelNodes(graph, props);
    expect(getBody).toHaveBeenCalledOnce();
    expect(getDeclarations).toHaveBeenCalledOnce();
    const compute = nodes.filter(node => node.type === 'compute');
    expect(compute).toHaveLength(route === 'direct' ? 2 : 1);
    for (const node of compute) {
      expect(node.kernel?.source).toContain(body);
      expect(node.kernel?.source).toContain(declarations);
      expect(getWGSLKernelNodeRecord(graph, node.id)).toMatchObject({
        source: node.kernel?.source,
        body,
        declarations
      });
    }
  } finally {
    device.destroy();
  }
});
