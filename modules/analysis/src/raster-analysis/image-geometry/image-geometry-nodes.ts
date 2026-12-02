// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUMatMul,
  type GPUCommandGraph,
  type GPUCommandNode,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateGraphViewsBelongToGraph,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {resolveImageGeometryProps} from './gpu-image-geometry-estimate';
import {IMAGE_GEOMETRY_WORKGROUP_SIZE} from './image-geometry-kernels';
import {IMAGE_GEOMETRY_WORD_BYTES} from './image-geometry-parameters';
import type {ImageGeometryStorage} from './image-geometry-plan';

export function createImageGeometryNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: ReturnType<typeof resolveImageGeometryProps>,
  observe?: (name: string, view: GraphDataView<'float32'>) => readonly GPUCommandNode<Parameters>[]
): readonly GPUCommandNode<Parameters>[] {
  const {id, device, steps, views, buffers, layout, activations} = plan;
  validateRequirement(id, graph.device === device, 'device must match the target graph device');
  validateGraphChunkBindingRanges(graph, id, views);
  validateGraphViewsBelongToGraph(id, graph, buffers);
  const scratch = new Map(
    activations.map(storage => [
      storage,
      createTransientView(graph, `${id}-${storage.name}-buffer`, storage.format, storage.length)
    ])
  );
  const weights = new Map<string, GraphDataView<'float32'>>();
  const external: Record<string, GraphDataView> = views;
  const resolve = (storage: ImageGeometryStorage): GraphDataView => {
    if (typeof storage !== 'string') return scratch.get(storage) as GraphDataView;
    const view = external[storage] ?? weights.get(storage);
    if (view) return view;
    const {buffer, offset, length} = layout.tensors[storage];
    const shard = buffers[buffer];
    const weight = graph.createDataView(shard.buffer, {
      format: 'float32',
      byteOffset: shard.byteOffset + offset * IMAGE_GEOMETRY_WORD_BYTES,
      length
    });
    weights.set(storage, weight);
    return weight;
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
    const {cooperative, workgroupSize = IMAGE_GEOMETRY_WORKGROUP_SIZE, ...kernel} = step.kernel;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: nodeId,
        operation: 'GPUImageGeometryEstimate',
        ...kernel,
        workgroupSize,
        guardIndex: !cooperative,
        bindings: step.bindings.map(({name, storage, access}) =>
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
