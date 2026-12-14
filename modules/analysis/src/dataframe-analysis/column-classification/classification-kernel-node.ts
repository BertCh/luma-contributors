// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphComputeNode} from '@luma.gl/graph/api';
import {Buffer, type BindingDeclaration} from '@luma.gl/core/api';
import {Kernel} from '@luma.gl/graph/api';
import {
  isRecordingWGSLKernelNodes,
  registerWGSLKernelNodeRecord,
  registerCompiledWGSLKernelNodeRecord,
  type WGSLKernelNodeRecord
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {planAnalysisDispatch} from '../../analysis-core/kernels/analysis-dispatch';
import {
  getViewBinding,
  getViewElementOffset,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {
  createGraphChunkGroupKernelNode,
  validateGraphChunkGroupKernelSupport,
  GRAPH_CHUNK_GROUP_PARAMETER_WORD_COUNT,
  GRAPH_CHUNK_GROUP_EXTRA_PARAMETER_OFFSET,
  type GraphChunkGroupKernelProps
} from '../../analysis-core/kernels/graph-chunk-groups';

import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Full-workgroup histogram and moment kernels use WebGPU's standard 256-thread tile. */
const CLASSIFICATION_COLLECTIVE_WORKGROUP_SIZE = 256;

/** Collective histogram/reduction kernels need a workgroup-uniform guard before any barrier. */
export type ClassificationKernelProps<Parameters> = GraphChunkGroupKernelProps<Parameters> & {
  workgroupCollective?: boolean;
};

/** Uses shared row dispatch, or a uniform whole-workgroup dispatch for classification collectives. */
export function createClassificationKernelNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: ClassificationKernelProps<Parameters>
): GPUCommandNode<Parameters> {
  if (!props.workgroupCollective) return createGraphChunkGroupKernelNode(graph, props);
  const {bindings: storageBindings, extraResources, parameterValues} = props;
  const description = Object.freeze({
    id: props.id,
    operation: props.operation,
    variant: props.variant,
    bindings: Object.freeze(
      storageBindings.map(({name, view, type, access}) => Object.freeze({name, view, type, access}))
    ),
    invocationCount: props.invocationCount,
    workgroupSize: props.workgroupSize ?? CLASSIFICATION_COLLECTIVE_WORKGROUP_SIZE,
    declarations: props.declarations,
    body: props.body,
    condition: props.condition,
    extraResources:
      extraResources &&
      Object.freeze(extraResources.map(({buffer, usage}) => Object.freeze({buffer, usage}))),
    parameterValues: parameterValues && Object.freeze([...parameterValues])
  });
  const {
    id,
    operation,
    variant,
    bindings,
    invocationCount,
    workgroupSize,
    declarations,
    body,
    condition
  } = description;
  // The shared independent-row helper has a lane-dependent early return. A collective cannot use
  // that guard before workgroupBarrier; compose the published Kernel with a whole-group guard.
  validateGraphChunkGroupKernelSupport(graph, id, bindings.length, workgroupSize);
  validateGraphChunkBindingRanges(
    graph,
    id,
    Object.fromEntries(bindings.map(binding => [binding.name, binding.view]))
  );
  validateRequirement(
    id,
    invocationCount % workgroupSize === 0,
    'collective invocationCount must hold complete workgroups'
  );
  const layout = planAnalysisDispatch(
    operation,
    invocationCount,
    workgroupSize,
    graph.device.limits.maxComputeWorkgroupsPerDimension
  );
  const values = new Uint32Array(GRAPH_CHUNK_GROUP_PARAMETER_WORD_COUNT);
  values.set([0, invocationCount, invocationCount, 0]);
  for (const [bindingIndex, binding] of bindings.entries())
    values[4 + bindingIndex] = getViewElementOffset(binding.view);
  values.set(description.parameterValues ?? [], GRAPH_CHUNK_GROUP_EXTRA_PARAMETER_OFFSET);
  const source = `${bindings
    .map(
      (binding, bindingIndex) =>
        `@group(0) @binding(${bindingIndex}) var<storage, ${binding.access}> ${binding.name}: array<${binding.type}>;\nvar<private> ${binding.name}Offset: u32;`
    )
    .join('\n')}
struct ClassificationWorkgroupParameters { words: array<vec4<u32>, ${GRAPH_CHUNK_GROUP_PARAMETER_WORD_COUNT / 4}> }
@group(0) @binding(${bindings.length}) var<uniform> classificationParameters: ClassificationWorkgroupParameters;
fn getChunkParameter(word: u32) -> u32 { return classificationParameters.words[word / 4u][word % 4u]; }
${declarations ?? ''}
@compute @workgroup_size(${workgroupSize})
fn main(@builtin(workgroup_id) workgroupId: vec3<u32>, @builtin(num_workgroups) workgroupCount: vec3<u32>, @builtin(local_invocation_index) localInvocationIndex: u32) {
  let workgroupIndex = (workgroupId.z * workgroupCount.y + workgroupId.y) * workgroupCount.x + workgroupId.x;
  if (workgroupIndex >= getChunkParameter(1u) / ${workgroupSize}u) { return; }
  let index = workgroupIndex * ${workgroupSize}u + localInvocationIndex;
  ${bindings.map((binding, bindingIndex) => `${binding.name}Offset = getChunkParameter(${4 + bindingIndex}u);`).join('\n')}
  ${bindings.map(binding => `_ = &${binding.name};`).join('\n')}
  ${body}
}`;
  const shaderBindings: BindingDeclaration[] = [
    ...bindings.map((binding, location) =>
      Object.freeze({
        name: binding.name,
        location,
        group: 0,
        type: binding.access === 'read' ? ('read-only-storage' as const) : ('storage' as const)
      })
    ),
    Object.freeze({
      name: 'classificationParameters',
      location: bindings.length,
      group: 0,
      type: 'uniform'
    })
  ];
  const kernelDescription = Object.freeze({
    entryPoint: 'main',
    workgroupSize: Object.freeze([workgroupSize, 1, 1] as const),
    bindings: Object.freeze(shaderBindings),
    source
  });
  const indirect = condition?.source === 'gpu' && condition.mode === 'indirect';
  const createRecord = (): WGSLKernelNodeRecord => ({
    id,
    operation,
    variant,
    source,
    body,
    declarations,
    entryPoint: kernelDescription.entryPoint,
    workgroupSize: kernelDescription.workgroupSize,
    workgroups: [layout.x, layout.y, layout.z],
    invocationCount,
    constants: {},
    bindings,
    textures: [],
    indirect
  });
  let record = isRecordingWGSLKernelNodes(graph) ? createRecord() : undefined;
  if (record) registerWGSLKernelNodeRecord(graph, record);
  return {
    type: 'compute',
    id,
    condition,
    kernel: kernelDescription,
    resources: [
      ...bindings.map(binding => ({
        buffer: binding.view,
        usage:
          binding.access === 'read' ? ('storage-read' as const) : ('storage-read-write' as const)
      })),
      ...(description.extraResources ?? []).map(resource => ({...resource}))
    ],
    workload: {
      operation,
      ...(variant ? {variant} : {}),
      commandCount: 1,
      maximumInvocationCount: invocationCount,
      maximumWorkgroupCount: layout.x * layout.y * layout.z,
      readByteLength: bindings
        .filter(binding => binding.access === 'read')
        .reduce((sum, binding) => sum + binding.view.length * binding.view.rowByteLength, 0),
      writeByteLength: bindings
        .filter(binding => binding.access !== 'read')
        .reduce((sum, binding) => sum + binding.view.length * binding.view.rowByteLength, 0)
    },
    compile: function compileRecordedKernel({device}) {
      const parameters = device.createBuffer({
        id: `${id}-parameters`,
        data: values,
        usage: Buffer.UNIFORM | Buffer.COPY_DST
      });
      let kernel: Kernel;
      try {
        kernel = new Kernel(device, {
          id,
          source,
          shaderLayout: {bindings: [...kernelDescription.bindings]}
        });
        if (isRecordingWGSLKernelNodes(graph)) {
          record ??= createRecord();
          registerCompiledWGSLKernelNodeRecord(graph, record, compileRecordedKernel);
        }
      } catch (error) {
        parameters.destroy();
        throw error;
      }
      return {
        encode: ({computePass, getBuffer}) =>
          kernel.dispatch(computePass, {
            bindings: Object.fromEntries([
              ...bindings.map(binding => [binding.name, getViewBinding(binding.view, getBuffer)]),
              ['classificationParameters', {buffer: parameters, offset: 0, size: values.byteLength}]
            ]),
            ...layout
          }),
        destroy: () => {
          kernel.destroy();
          parameters.destroy();
        }
      };
    }
  } satisfies GPUCommandGraphComputeNode<Parameters>;
}
