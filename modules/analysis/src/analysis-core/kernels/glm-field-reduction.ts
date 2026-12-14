// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  getSegmentTreeSumWGSL,
  SEGMENT_PARTIAL_SUMS_WGSL,
  SEGMENT_WORKGROUP_SIZE
} from './sorted-segment-sums';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLDispatchGate,
  type WGSLKernelBinding
} from './wgsl-kernel-nodes';

/** @internal Number of output tiles at each fixed-order GLM reduction level. */
export function getGLMFieldReductionLevelSizes(rowCount: number): number[] {
  const sizes: number[] = [];
  let inputCount = rowCount;
  do {
    inputCount = Math.ceil(inputCount / SEGMENT_WORKGROUP_SIZE);
    sizes.push(inputCount);
  } while (inputCount > 1);
  return sizes;
}

/** @internal Use the same dispatch shape for preflight, indirect dispatch and the kernel. */
export function getGLMFieldReductionDispatchShape(tileCount: number, fieldCount: number) {
  return [tileCount * fieldCount * SEGMENT_WORKGROUP_SIZE, SEGMENT_WORKGROUP_SIZE] as const;
}

type GLMFieldReductionProps<Parameters> = {
  /** Node ID prefix. Each level appends its zero-based index. */
  id: string;
  operation: string;
  rowCount: number;
  fieldCount: number;
  /** One packed float32 view of tileCount * fieldCount words per level. */
  partials: readonly GraphDataView<'float32'>[];
  leafBindings: readonly WGSLKernelBinding[];
  leafDeclarations: string;
  /** WGSL float expression with row and field in scope. */
  leafExpression: string;
  reduction: 'sum' | 'max';
  /** WGSL float expression used for padded lanes, including at merge levels. */
  neutralValue: string;
  gate?: {dispatch: WGSLDispatchGate<Parameters>; firstSlot: number};
};

/**
 * Reduces row contributions to one total per GLM field. One workgroup owns one (tile, field)
 * pair. Every lane reaches the fixed-order tree's barriers, including the padded lanes.
 * @internal
 */
export function getGLMFieldReductionNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GLMFieldReductionProps<Parameters>
): GPUCommandNode<Parameters>[] {
  const {id, operation, rowCount, fieldCount, partials, gate} = props;
  const sizes = getGLMFieldReductionLevelSizes(rowCount);
  return sizes.map((size, level) => {
    const leaf = level === 0;
    const inputCount = leaf ? rowCount : sizes[level - 1];
    const bindings = leaf
      ? props.leafBindings
      : [getWGSLKernelBinding('previous', partials[level - 1])];
    const [invocationCount, workgroupSize] = getGLMFieldReductionDispatchShape(size, fieldCount);
    return createWGSLKernelNode(graph, {
      id: `${id}-${level}`,
      operation,
      bindings: [...bindings, getWGSLKernelBinding('nextPartials', partials[level], 'read_write')],
      declarations: SEGMENT_PARTIAL_SUMS_WGSL + (leaf ? props.leafDeclarations : ''),
      body: /* wgsl */ `
  if (workgroupIndex >= INVOCATION_COUNT / ${SEGMENT_WORKGROUP_SIZE}u) { return; }
  let field = workgroupIndex % ${fieldCount}u;
  let tile = workgroupIndex / ${fieldCount}u;
  let row = tile * ${SEGMENT_WORKGROUP_SIZE}u + localInvocationIndex;
  var partialSum = ${props.neutralValue};
  if (row < ${inputCount}u) {
    partialSum = ${leaf ? props.leafExpression : `previous[previousOffset + row * ${fieldCount}u + field]`};
  }
  ${getSegmentTreeSumWGSL(props.reduction)}
  if (localInvocationIndex == 0u) {
    nextPartials[nextPartialsOffset + workgroupIndex] = partialSums[0];
  }
`,
      invocationCount,
      workgroupSize,
      guardIndex: false,
      ...(gate ? gate.dispatch.getGate(gate.firstSlot + level) : {})
    });
  });
}
