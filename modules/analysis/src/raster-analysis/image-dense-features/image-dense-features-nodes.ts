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
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '@luma-contributors/analysis/analysis-core';
import {DEPTH_WORD_BYTES} from '../monocular-depth/monocular-depth-parameters';
import type {resolveImageDenseFeaturesProps} from './gpu-image-dense-features';
import {
  IMAGE_DENSE_FEATURES_WORKGROUP_SIZE,
  type ImageDenseFeaturesScratch,
  type ImageDenseFeaturesStorage
} from './image-dense-features-plan';

export function createImageDenseFeaturesNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: ReturnType<typeof resolveImageDenseFeaturesProps>,
  observe?: (
    stage: string,
    view: GraphDataView<'float32'>
  ) => readonly GPUCommandNode<Parameters>[],
  allocateScratch?: (storage: ImageDenseFeaturesScratch) => GraphDataView
): readonly GPUCommandNode<Parameters>[] {
  const {id, device, steps, views, buffers, largestStorageBindingByteLength} = plan;
  validateRequirement(id, graph.device === device, 'device must match the target graph device');
  validateGraphViewsBelongToGraph(id, graph, [...Object.values(views), ...buffers]);
  // Construction measures the aligned bounds of the actual tensor, activation and external bindings.
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'largest planned storage binding',
    largestStorageBindingByteLength,
    'reduce the model or grid dimensions'
  );

  const scratch = new Map(
    plan.scratch.map(storage => {
      const view = allocateScratch
        ? allocateScratch(storage)
        : createTransientView(
            graph,
            `${id}-${storage.name}-storage`,
            storage.format,
            storage.length
          );
      if (allocateScratch) {
        const path = `scratch.${storage.name}`;
        validateSinglePackedView(view, [storage.format], `${id} ${path}`, id);
        validateViewLength(id, path, view, storage.length);
      }
      return [storage, view] as const;
    })
  );
  if (allocateScratch) {
    const scratchViews = Array.from(scratch.values());
    validateGraphViewsBelongToGraph(id, graph, scratchViews);
    validateGraphOutputsDisjointFromInputs(id, scratchViews, [...Object.values(views), ...buffers]);
  }
  const tensors = new Map<string, GraphDataView<'float32'>>();
  const external: Record<string, GraphDataView | undefined> = views;
  const resolve = (storage: ImageDenseFeaturesStorage): GraphDataView => {
    if (typeof storage === 'string') return external[storage] as GraphDataView;
    if ('format' in storage) return scratch.get(storage) as GraphDataView;
    const existing = tensors.get(storage.name);
    if (existing) return existing;
    const buffer = buffers[storage.buffer];
    const tensor = graph.createDataView(buffer.buffer, {
      format: 'float32',
      length: storage.length,
      byteOffset: buffer.byteOffset + storage.offset * DEPTH_WORD_BYTES
    });
    tensors.set(storage.name, tensor);
    return tensor;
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
    } else {
      const {bindings, cooperative, ...kernel} = step.kernel;
      nodes.push(
        createWGSLKernelNode(graph, {
          ...kernel,
          id: nodeId,
          operation: id,
          workgroupSize: IMAGE_DENSE_FEATURES_WORKGROUP_SIZE,
          guardIndex: !cooperative,
          bindings: bindings.map(({name, storage, access}) =>
            getWGSLKernelBinding(name, resolve(storage), access)
          )
        })
      );
      if (observe && step.capture)
        nodes.push(...observe(step.name, resolve(step.capture) as GraphDataView<'float32'>));
    }
  }
  return nodes;
}
