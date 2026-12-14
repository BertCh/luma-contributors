// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUGraphDataView as GraphDataView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  validateRequirement
} from '@luma-contributors/analysis/analysis-core';
import {
  createWGSLActiveCountDispatch,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import type {LightGluePlan} from './gpu-image-feature-match-lightglue';
import {extractAliked} from './aliked-nodes';
import {matchLightGlue} from './lightglue-nodes';
import {LIGHTGLUE_PARAMETER_COUNT} from './image-feature-match-lightglue-parameters';

export type FloatView = GraphDataView<'float32'>;
export type UIntView = GraphDataView<'uint32'>;
export const binding = getWGSLKernelBinding;
export const OPERATION = 'GPUImageFeatureMatchLightGlue';
export type StageObserver<Parameters> = (
  name: string,
  view: FloatView | UIntView
) => readonly GPUCommandNode<Parameters>[];

export function makeLightGlueCommands<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  observe?: StageObserver<Parameters>
) {
  const nodes: GPUCommandNode<Parameters>[] = [];
  const kernel = (name: string, props: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>) =>
    nodes.push(createWGSLKernelNode(graph, {id: `${id}-${name}`, operation: OPERATION, ...props}));
  function reduce(
    name: string,
    input: FloatView,
    output: FloatView,
    operation: 'max' | 'sum'
  ): void;
  function reduce(name: string, input: UIntView, output: UIntView, operation: 'sum'): void;
  function reduce(
    name: string,
    input: FloatView | UIntView,
    output: FloatView | UIntView,
    operation: 'max' | 'sum'
  ) {
    nodes.push(
      ...new GPUReduction({id: `${id}-${name}`, input, output, operation}).getCommandNodes(graph)
    );
  }
  function copy<Format extends 'float32' | 'uint32'>(
    name: string,
    source: GraphDataView<Format>,
    destination: GraphDataView<Format> | undefined,
    sourceRow = 0
  ) {
    if (!destination) return;
    kernel(name, {
      bindings: [binding('source', source), binding('destination', destination, 'read_write')],
      invocationCount: destination.length,
      body: `destination[destinationOffset + index] = source[sourceOffset + ${sourceRow}u + index];`
    });
  }
  function gate(
    name: string,
    count: UIntView,
    countRow: number,
    rows: number,
    invocationsPerItem: number,
    workgroupSize: number
  ) {
    const dispatch = createWGSLActiveCountDispatch(graph, {
      id: `${id}-${name}`,
      operation: OPERATION,
      count,
      countRow,
      maximumItemCount: rows,
      invocationsPerItem,
      workgroupSize
    });
    nodes.push(dispatch.updateNode);
    return {
      condition: dispatch.condition,
      extraResources: [{buffer: dispatch.condition.buffer, usage: 'indirect'}] as const
    };
  }
  return {
    id,
    graph,
    nodes,
    kernel,
    reduce,
    copy,
    gate,
    floats: (name: string, length: number) =>
      createTransientView(graph, `${id}-${name}`, 'float32', length),
    words: (name: string, length: number) =>
      createTransientView(graph, `${id}-${name}`, 'uint32', length),
    observe(name: string, view: FloatView | UIntView) {
      if (observe) nodes.push(...observe(name, view));
    }
  };
}

export type LightGlueCommands<Parameters> = ReturnType<typeof makeLightGlueCommands<Parameters>>;

/** Threshold storage belongs to the caller and can change on each submission. */
export function validateLightGlueParametersOnGPU<Parameters>(
  commands: LightGlueCommands<Parameters>,
  parameters: FloatView
): UIntView {
  const validity = commands.words('parameter-validity', 1);
  commands.kernel('validate-parameters', {
    invocationCount: 1,
    bindings: [binding('parameters', parameters), binding('validity', validity, 'read_write')],
    declarations: IS_FINITE_VALUE_WGSL,
    body: `
  var valid = true;
  for (var word = 0u; word < ${LIGHTGLUE_PARAMETER_COUNT}u; word++) {
    let value = parameters[parametersOffset + word];
    valid = valid && isFiniteValue(value) && value >= 0.0 && value <= 1.0;
  }
  validity[validityOffset] = select(0u, 1u, valid);`
  });
  return validity;
}

/** Stage observer is for the independent GPU/CPU parity spec. @internal */
export function createImageFeatureMatchLightGlueNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: LightGluePlan,
  observe?: StageObserver<Parameters>
): readonly GPUCommandNode<Parameters>[] {
  validateRequirement(plan.id, plan.graph === graph, 'views must belong to the target graph');
  const commands = makeLightGlueCommands(graph, plan.id, observe);
  const parameterValidity = validateLightGlueParametersOnGPU(commands, plan.parameters);
  const first = extractAliked(commands, 'first', plan, parameterValidity);
  const second = extractAliked(commands, 'second', plan, parameterValidity);
  matchLightGlue(commands, plan, [first, second], parameterValidity);
  return commands.nodes;
}
