// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateGraphViewsBelongToGraph,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUNeuralConvolution,
  GPUNeuralFlashAttention,
  GPUNeuralMatMul,
  GPUNeuralResidualLayerNorm
} from '../../analysis-core/neural-kernels/index';
import type {resolveMultiviewDepthProps} from './gpu-image-multiview-depth';
import {MULTIVIEW_DEPTH_WORD_BYTES} from './multiview-depth-parameters';
import {MULTIVIEW_DEPTH_WORKGROUP_SIZE} from './multiview-depth-plan';

export function createMultiviewDepthNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  resolved: ReturnType<typeof resolveMultiviewDepthProps>,
  observe?: (stage: string, view: GraphDataView<'float32'>) => readonly GPUCommandNode<Parameters>[]
): readonly GPUCommandNode<Parameters>[] {
  const {id, device, views, layout, buffers, plan, cameraPoses} = resolved;
  validateRequirement(id, graph.device === device, 'device must match the target graph device');
  validateGraphChunkBindingRanges(graph, id, views);
  validateGraphViewsBelongToGraph(id, graph, buffers);

  const storage = new Map<string, GraphDataView>();
  const nodes: GPUCommandNode<Parameters>[] = [];
  if (cameraPoses) {
    const upload = createSpatialStatisticsParameterNodes(
      graph,
      `${id}-camera-pose-encoding`,
      cameraPoses
    );
    storage.set('cameraPoseParameters', upload.parameters);
    nodes.push(...upload.nodes);
  }
  for (const [name, view] of Object.entries(views)) {
    if (view) storage.set(name, view);
  }
  for (const {name, format, length} of plan.activations.values()) {
    storage.set(name, createTransientView(graph, `${id}-${name}-storage`, format, length));
  }
  for (const {name, shard, offset, length} of layout.tensors) {
    const buffer = buffers[shard];
    storage.set(
      name,
      graph.createDataView(buffer.buffer, {
        format: 'float32',
        byteOffset: buffer.byteOffset + offset * MULTIVIEW_DEPTH_WORD_BYTES,
        length
      })
    );
  }
  const resolve = (name: string) => storage.get(name)!;
  // The internal plan assigns scalar formats and never uses integer storage in a neural stage.
  const floats = (name: string) => resolve(name) as GraphDataView<'float32'>;
  const complete = resolve('stageComplete') as GraphDataView<'uint32'>;
  const invalid = resolve('invalid');
  const captureNames = new Map(
    [...plan.captures].map(([stage, destination]) => [destination, stage])
  );
  for (const step of plan.steps) {
    const nodeId = `${id}-${step.name}`;
    if (step.kind === 'kernel') {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: nodeId,
          operation: 'GPUImageMultiviewDepth',
          ...step.kernel,
          workgroupSize: MULTIVIEW_DEPTH_WORKGROUP_SIZE,
          invocationCount: step.invocationCount,
          bindings: step.bindings.map(([name, source, access]) =>
            getWGSLKernelBinding(name, resolve(source), access)
          )
        })
      );
    } else {
      const output = {values: floats(step.destination), status: {complete}};
      const props = {id: nodeId, device, output};
      switch (step.kind) {
        case 'matmul':
          nodes.push(
            ...new GPUNeuralMatMul({
              ...props,
              rowCount: step.rows,
              innerWidth: step.inner,
              columnCount: step.columns,
              left: floats(step.source),
              right: {format: 'float32', values: floats(step.weight)},
              transposeRight: step.bias !== undefined,
              bias: step.bias ? floats(step.bias) : undefined,
              activation: step.activation
            }).getCommandNodes(graph)
          );
          break;
        case 'convolution':
          nodes.push(
            ...new GPUNeuralConvolution({
              ...props,
              shape: step.shape,
              input: floats(step.source),
              weights: {format: 'float32', values: floats(step.weight)},
              bias: step.bias ? floats(step.bias) : undefined,
              activation: step.activation,
              residual: step.residual ? floats(step.residual) : undefined
            }).getCommandNodes(graph)
          );
          break;
        case 'normalize':
          nodes.push(
            ...new GPUNeuralResidualLayerNorm({
              ...props,
              rowCount: step.rows,
              width: step.columns,
              input: floats(step.source),
              scale: floats(step.scale),
              shift: floats(step.shift),
              parameters: floats(step.epsilon)
            }).getCommandNodes(graph)
          );
          break;
        case 'attention':
          nodes.push(
            ...new GPUNeuralFlashAttention({
              ...props,
              ...step.shape,
              query: floats(step.query),
              key: floats(step.key),
              inputValues: floats(step.value)
            }).getCommandNodes(graph)
          );
          break;
      }
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${nodeId}-scene-completeness`,
          operation: 'GPUImageMultiviewDepth',
          invocationCount: 1,
          workgroupSize: MULTIVIEW_DEPTH_WORKGROUP_SIZE,
          bindings: [
            getWGSLKernelBinding('stageComplete', complete),
            getWGSLKernelBinding('invalid', invalid, 'atomic')
          ],
          body: 'if (stageComplete[stageCompleteOffset] == 0u) { atomicOr(&invalid[invalidOffset], 1u); }'
        })
      );
    }
    const stage = captureNames.get(step.name);
    if (observe && stage) nodes.push(...observe(stage, floats(step.name)));
  }
  return nodes;
}
