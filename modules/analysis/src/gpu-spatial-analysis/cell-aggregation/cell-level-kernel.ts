// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphComputeNode} from '@luma.gl/graph/api';
import {Kernel} from '@luma.gl/graph/api';
import {planAnalysisDispatch} from '../../analysis-core/kernels/analysis-dispatch';
import {
  getViewBinding,
  getViewElementOffset,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  isRecordingWGSLKernelNodes,
  registerCompiledWGSLKernelNodeRecord,
  registerWGSLKernelNodeRecord,
  type WGSLKernelNodeRecord,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {validateCapacity} from '../../analysis-core/kernels/gpu-contributor-utils';
import {CELL_ROW_WORKGROUP_SIZE} from './cell-row-kernel';

/** Eight layout/copy fields, one invocation count and binding offsets fit this fixed 128-byte slot. */
export const CELL_LEVEL_PARAMETER_WORD_COUNT = 32;
/** Prevent uint32 invocation-index wrapping in a padded multidimensional dispatch. */
const CELL_LEVEL_MAXIMUM_LINEAR_WORKGROUP_COUNT = 0x1000000;
const CELL_LEVEL_FIELDS = [
  'ROW_COUNT',
  'CAPACITY',
  'CELL_WIDTH',
  'CELL_LOW_BIT',
  'CELL_HEADER',
  'CELL_RESOLUTION',
  'SOURCE_RESOLUTION',
  'DESTINATION_ROW_BASE'
] as const;
/** Each storage binding needs one offset word in the fixed cell-level parameter slot. */
export const CELL_LEVEL_MAXIMUM_BINDING_COUNT =
  CELL_LEVEL_PARAMETER_WORD_COUNT - 1 - CELL_LEVEL_FIELDS.length;
export type CellLevelValues = Partial<Record<(typeof CELL_LEVEL_FIELDS)[number], number>>;

/**
 * Cell-table kernel whose level shape and binding prefixes are runtime parameters. The caller
 * preflights CELL_LEVEL_PARAMETER_WORD_COUNT words before declaring any graph resources.
 * @internal
 */
export function createCellLevelKernelNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: WGSLKernelProps<Parameters>,
  values: CellLevelValues
): {node: GPUCommandNode<Parameters>; uploads: readonly GPUCommandNode<Parameters>[]} {
  const {
    id,
    operation,
    variant,
    invocationCount,
    bindings: inputBindings,
    body: authorBody,
    declarations: authorDeclarations
  } = props;
  const parameterValues = new Uint32Array(CELL_LEVEL_PARAMETER_WORD_COUNT);
  parameterValues[0] = invocationCount;
  CELL_LEVEL_FIELDS.forEach((field, index) => {
    parameterValues[index + 1] = values[field] ?? 0;
  });
  validateCapacity(
    id,
    'cell level parameter words',
    1 + CELL_LEVEL_FIELDS.length + inputBindings.length,
    1,
    CELL_LEVEL_PARAMETER_WORD_COUNT
  );
  const levelBindings = inputBindings.map(({name, view, type, access}) =>
    Object.freeze({name, view, type, access})
  );
  levelBindings.forEach((binding, index) => {
    parameterValues[1 + CELL_LEVEL_FIELDS.length + index] = getViewElementOffset(binding.view);
  });
  const parameters = createSpatialStatisticsParameterNodes(
    graph,
    `${id}-parameters`,
    parameterValues
  );
  const bindings = Object.freeze([
    Object.freeze({
      name: 'cellParameters',
      view: parameters.parameters,
      type: 'u32' as const,
      access: 'read' as const
    }),
    ...levelBindings
  ]);
  let declarations = authorDeclarations ?? '';
  let body = authorBody;
  const getters: string[] = [];
  for (const [index, field] of CELL_LEVEL_FIELDS.entries()) {
    const expression = `cellLevelField${index}()`;
    getters.push(`fn cellLevelField${index}() -> u32 { return cellParameters[${index + 1}]; }`);
    declarations = declarations.replace(new RegExp(`\\b${field}\\b`, 'g'), expression);
    body = body.replace(new RegExp(`\\b${field}\\b`, 'g'), expression);
  }
  levelBindings.forEach((binding, index) => {
    const expression = `cellBindingOffset${index}()`;
    getters.push(
      `fn cellBindingOffset${index}() -> u32 { return cellParameters[${1 + CELL_LEVEL_FIELDS.length + index}]; }`
    );
    declarations = declarations.replace(new RegExp(`\\b${binding.name}Offset\\b`, 'g'), expression);
    body = body.replace(new RegExp(`\\b${binding.name}Offset\\b`, 'g'), expression);
  });
  body = body.replace(/\bINVOCATION_COUNT\b/g, 'cellParameters[0]');
  const source = `${bindings
    .map(
      (binding, location) =>
        `@group(0) @binding(${location}) var<storage, ${binding.access}> ${binding.name}: array<${binding.type}>;`
    )
    .join('\n')}
${getters.join('\n')}
${declarations}
@compute @workgroup_size(${CELL_ROW_WORKGROUP_SIZE})
fn main(@builtin(workgroup_id) workgroupId: vec3u,
  @builtin(num_workgroups) workgroupCount: vec3u,
  @builtin(local_invocation_index) localInvocationIndex: u32) {
  ${bindings.map(binding => `_ = &${binding.name};`).join('\n  ')}
  let workgroupIndex = (workgroupId.z * workgroupCount.y + workgroupId.y) * workgroupCount.x + workgroupId.x;
  if (workgroupIndex >= ${CELL_LEVEL_MAXIMUM_LINEAR_WORKGROUP_COUNT}u) { return; }
  let index = workgroupIndex * ${CELL_ROW_WORKGROUP_SIZE}u + localInvocationIndex;
  ${props.guardIndex === false ? '' : 'if (index >= cellParameters[0]) { return; }'}
  ${body}
}`;
  const layout = planAnalysisDispatch(
    operation,
    Math.max(invocationCount, 1),
    CELL_ROW_WORKGROUP_SIZE,
    graph.device.limits.maxComputeWorkgroupsPerDimension
  );
  const kernelDescription = Object.freeze({
    entryPoint: 'main',
    workgroupSize: Object.freeze([CELL_ROW_WORKGROUP_SIZE, 1, 1] as const),
    bindings: Object.freeze(
      bindings.map((binding, location) =>
        Object.freeze({
          name: binding.name,
          group: 0,
          location,
          type: binding.access === 'read' ? ('read-only-storage' as const) : ('storage' as const)
        })
      )
    ),
    source
  });
  const createRecord = (): WGSLKernelNodeRecord => ({
    id,
    operation,
    ...(variant ? {variant} : {}),
    source: kernelDescription.source,
    body: authorBody,
    declarations: authorDeclarations,
    entryPoint: kernelDescription.entryPoint,
    workgroupSize: kernelDescription.workgroupSize,
    workgroups: [layout.x, layout.y, layout.z],
    invocationCount,
    constants: {},
    bindings,
    textures: [],
    indirect: false
  });
  let kernelRecord = isRecordingWGSLKernelNodes(graph) ? createRecord() : undefined;
  if (kernelRecord) registerWGSLKernelNodeRecord(graph, kernelRecord);
  return {
    uploads: parameters.nodes,
    node: {
      type: 'compute',
      id,
      kernel: kernelDescription,
      resources: bindings.map(binding => ({
        buffer: binding.view,
        usage: binding.access === 'read' ? 'storage-read' : 'storage-read-write'
      })),
      workload: {
        operation,
        ...(variant ? {variant} : {}),
        commandCount: 1,
        maximumInvocationCount: invocationCount,
        maximumWorkgroupCount: layout.x * layout.y * layout.z
      },
      compile: function compileRecordedKernel({device}) {
        const kernel = new Kernel(device, {
          id,
          source: kernelDescription.source,
          shaderLayout: {bindings: [...kernelDescription.bindings]}
        });
        if (isRecordingWGSLKernelNodes(graph)) {
          kernelRecord ??= createRecord();
          registerCompiledWGSLKernelNodeRecord(graph, kernelRecord, compileRecordedKernel);
        }
        return {
          encode: ({computePass, getBuffer}) =>
            kernel.dispatch(computePass, {
              bindings: Object.fromEntries(
                bindings.map(binding => [binding.name, getViewBinding(binding.view, getBuffer)])
              ),
              ...layout
            }),
          destroy: () => kernel.destroy()
        };
      }
    } satisfies GPUCommandGraphComputeNode<Parameters>
  };
}
