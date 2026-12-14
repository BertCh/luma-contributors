// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  SKELETON_ARC_WGSL,
  SKELETON_NETWORK_OPERATION,
  SKELETON_REPRESENTATIVES_WGSL,
  SKELETON_SPUR_WGSL
} from './skeleton-network-kernels';
import {SKELETON_NETWORK_MINIMUM_SPUR_LENGTH_SLOT} from './skeleton-network-parameters';
import type {SkeletonNetworkTopology} from './skeleton-network-topology';

export type SkeletonNetworkPruning<Parameters> = {
  nodes: readonly GPUCommandNode<Parameters>[];
  degrees: GraphDataView<'uint32'>;
  /** [changed, iterationCount, pending]. */
  pruneState: GraphDataView<'uint32'>;
};

export function getSkeletonNetworkPruningNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  parameters: GraphDataView<'float32'>,
  {nodeCells, edges}: SkeletonNetworkTopology<Parameters>,
  maximumIterations: number
): SkeletonNetworkPruning<Parameters> {
  const operation = SKELETON_NETWORK_OPERATION;
  const cellCount = nodeCells.length;
  const arcCount = cellCount * 8;
  const degrees = createTransientView(graph, `${id}-degrees`, 'uint32', cellCount);
  const pruneState = createTransientView(graph, `${id}-prune-state`, 'uint32', 3);
  const gate =
    maximumIterations > 0
      ? createWGSLDispatchGate(graph, {
          id: `${id}-prune-dispatch`,
          operation,
          shapes: [[cellCount], [arcCount]]
        })
      : undefined;
  const parameterBinding = {
    name: 'parameters',
    view: parameters,
    type: 'f32',
    access: 'read'
  } as const;
  const nodeBinding = {name: 'nodeCells', view: nodeCells, type: 'u32', access: 'read'} as const;
  const degreeBinding = {name: 'degrees', view: degrees} as const;
  const edgeBinding = {name: 'edges', view: edges, type: 'u32'} as const;
  const stateBinding = {name: 'pruneState', view: pruneState, access: 'read_write'} as const;
  const declarations = `${SKELETON_ARC_WGSL}\n${SKELETON_REPRESENTATIVES_WGSL}`;
  const nodes: GPUCommandNode<Parameters>[] = [
    createWGSLKernelNode(graph, {
      id: `${id}-prune-reset`,
      operation,
      invocationCount: 1,
      bindings: [{...stateBinding, type: 'u32'}, ...(gate ? [parameterBinding, gate.binding] : [])],
      body: `pruneState[pruneStateOffset] = 0u;
  pruneState[pruneStateOffset + 1u] = 0u;
  pruneState[pruneStateOffset + 2u] = 0u;
  ${
    gate
      ? `if (parameters[parametersOffset + ${SKELETON_NETWORK_MINIMUM_SPUR_LENGTH_SLOT}u] > 0.0) {
    ${gate.armWGSL}
  } else {
    ${gate.disarmWGSL}
  }`
      : ''
  }`
    })
  ];
  function addDegreeNodes(label: string, gated: boolean) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-${label}-clear-degrees`,
        operation,
        invocationCount: cellCount,
        ...(gated ? gate?.getGate(0) : {}),
        bindings: [{...degreeBinding, type: 'u32', access: 'read_write'}],
        body: 'degrees[degreesOffset + index] = 0u;'
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-${label}-count-degrees`,
        operation,
        invocationCount: arcCount,
        declarations,
        ...(gated ? gate?.getGate(1) : {}),
        bindings: [
          nodeBinding,
          {...edgeBinding, access: 'read'},
          {...degreeBinding, type: 'atomic<u32>', access: 'read_write'}
        ],
        body: `let endArc = edges[edgesOffset + index * RECORD_WORDS];
  if (endArc == MISSING) { return; }
  let representatives = edgeRepresentatives(index, endArc);
  atomicAdd(&degrees[degreesOffset + representatives.x], 1u);
  atomicAdd(&degrees[degreesOffset + representatives.y], 1u);`
      })
    );
  }
  function addSpurPass(label: string, verification: boolean) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-${label}-spurs`,
        operation,
        invocationCount: arcCount,
        ...(!verification ? gate?.getGate(1) : {}),
        declarations: `${declarations}\n${SKELETON_SPUR_WGSL}`,
        bindings: [
          nodeBinding,
          parameterBinding,
          {...edgeBinding, access: verification ? 'read' : 'read_write'},
          {...degreeBinding, type: 'u32', access: 'read'},
          {...stateBinding, type: 'atomic<u32>'}
        ],
        body: `let base = edgesOffset + index * RECORD_WORDS;
  let endArc = edges[base];
  if (endArc == MISSING || !isShortSpur(index, endArc, bitcast<f32>(edges[base + 2u]))) { return; }
  ${verification ? '' : 'edges[base] = MISSING;'}
  atomicOr(&pruneState[pruneStateOffset + ${verification ? '2u' : '0u'}], 1u);`
      })
    );
  }
  if (gate) {
    for (let round = 0; round < maximumIterations; round++) {
      const label = `prune-${round}`;
      addDegreeNodes(label, true);
      addSpurPass(label, false);
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-${label}-gate`,
          operation,
          invocationCount: 1,
          bindings: [{...stateBinding, type: 'u32'}, gate.binding],
          body: `if (dispatch[dispatchOffset] == 0u) { return; }
  pruneState[pruneStateOffset + 1u] += 1u;
  if (pruneState[pruneStateOffset] != 0u) {
    pruneState[pruneStateOffset] = 0u;
  } else {
    ${gate.disarmWGSL}
  }`
        })
      );
    }
  }
  addDegreeNodes('final', false);
  addSpurPass('verify-prune', true);
  return {nodes, degrees, pruneState};
}
