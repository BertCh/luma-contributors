// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUMatMul} from '@luma.gl/graph/gpu-primitives';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateGPUStorageBindingByteLength,
  validateGraphViewsBelongToGraph,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {resolveMonocularDepthProps} from './gpu-raster-monocular-depth';
import {DEPTH_WORD_BYTES} from './monocular-depth-parameters';
import {DEPTH_KERNEL_WORKGROUP_SIZE, type DepthStorage} from './monocular-depth-plan';

export function createMonocularDepthNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: ReturnType<typeof resolveMonocularDepthProps>,
  observe?: (stage: string, view: GraphDataView<'float32'>) => readonly GPUCommandNode<Parameters>[]
): readonly GPUCommandNode<Parameters>[] {
  const {id, device, steps, buffers, views, activations, largestStorageBindingByteLength} = plan;
  validateRequirement(id, graph.device === device, 'device must match the target graph device');
  validateGraphChunkBindingRanges(graph, id, views);
  // Shards are borrowed as tensor subviews. The largest range bounds every tensor and activation
  // binding in the immutable plan without enforcing the binding limit on the whole shard.
  validateGraphViewsBelongToGraph(id, graph, buffers);
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'largest planned storage binding',
    largestStorageBindingByteLength,
    'reduce the model or raster dimensions'
  );

  const scratch = new Map(
    activations.map(storage => [
      storage,
      createTransientView(graph, `${id}-${storage.name}-buffer`, storage.format, storage.length)
    ])
  );
  const weights = new Map<string, GraphDataView<'float32'>>();
  const external: Record<string, GraphDataView | undefined> = views;
  const resolve = (storage: DepthStorage): GraphDataView => {
    if (typeof storage === 'string') return external[storage] as GraphDataView;
    if ('format' in storage) return scratch.get(storage) as GraphDataView;
    const key = `${storage.name}:${storage.length}`;
    const existing = weights.get(key);
    if (existing) return existing;
    const shard = buffers[storage.buffer];
    const view = graph.createDataView(shard.buffer, {
      format: 'float32',
      byteOffset: shard.byteOffset + storage.offset * DEPTH_WORD_BYTES,
      length: storage.length
    });
    weights.set(key, view);
    return view;
  };
  const nodes: GPUCommandNode<Parameters>[] = [];
  for (const step of steps) {
    const nodeId = `${id}-${step.name}`;
    if ('matrix' in step) {
      const {source, weights, destination, rows, inner, columns} = step.matrix;
      nodes.push(
        ...new GPUMatMul({
          id: nodeId,
          left: resolve(source) as GraphDataView<'float32'>,
          right: resolve(weights) as GraphDataView<'float32'>,
          output: resolve(destination) as GraphDataView<'float32'>,
          m: rows,
          k: inner,
          n: columns
        }).getCommandNodes(graph)
      );
      continue;
    }
    const {cooperative, bindings, ...kernel} = step.kernel;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: nodeId,
        operation: 'GPURasterMonocularDepth',
        ...kernel,
        workgroupSize: DEPTH_KERNEL_WORKGROUP_SIZE,
        guardIndex: !cooperative,
        bindings: bindings.map(({name, storage, access}) =>
          getWGSLKernelBinding(name, resolve(storage), access)
        )
      })
    );
    if (observe && step.capture) {
      nodes.push(...observe(step.name, resolve(step.capture) as GraphDataView<'float32'>));
    }
  }
  return nodes;
}
