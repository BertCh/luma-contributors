// luma.gl contributors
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
  createWGSLKernelNode,
  getWGSLKernelBinding as binding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';

const OPERATION = 'GPUInstanceDeduplication';

type MaskUnionProps = {
  id: string;
  maximumIterations: number;
  eligible: GraphDataView<'uint32'>;
  prefix: GraphDataView<'uint32'>;
  roots: GraphDataView<'uint32'>;
  state: GraphDataView<'uint32'>;
  pairCapacity: number;
};

/**
 * Reconciles a bounded prefix of deduplication pairs. Each round hooks roots from a frozen
 * snapshot, then publishes the transitive closure of that round's strictly decreasing hooks.
 * Atomic minimum selects the same hook regardless of edge execution order.
 *
 * State words are convergence, executed rounds, changed in this round, and retained pair count.
 * The caller has initialized the root vector to the identity.
 */
export function getMaskUnionNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {id, maximumIterations, eligible, prefix, roots, state, pairCapacity}: MaskUnionProps
): GPUCommandNode<Parameters>[] {
  const instanceCount = roots.length;
  const proposals = createTransientView(graph, `${id}-mask-hooks`, 'uint32', instanceCount);
  const edges = createTransientView(graph, `${id}-mask-edges`, 'uint32', pairCapacity);
  const gate = createWGSLDispatchGate(graph, {
    id: `${id}-mask-round-gate`,
    operation: OPERATION,
    shapes: [[instanceCount], [pairCapacity]]
  });
  const instanceDispatch = gate.getGate(0);
  const edgeDispatch = gate.getGate(1);
  const nodes: GPUCommandNode<Parameters>[] = [
    createWGSLKernelNode(graph, {
      id: `${id}-mask-retain-edges`,
      operation: OPERATION,
      invocationCount: eligible.length,
      bindings: [
        binding('eligible', eligible),
        binding('prefix', prefix),
        binding('edges', edges, 'read_write')
      ],
      body: /* wgsl */ `
let rank = prefix[prefixOffset + index];
if (eligible[eligibleOffset + index] != 0u && rank <= ${pairCapacity}u) {
  edges[edgesOffset + rank - 1u] = index;
}`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-mask-initialize-rounds`,
      operation: OPERATION,
      invocationCount: 1,
      bindings: [binding('prefix', prefix), binding('state', state, 'read_write'), gate.binding],
      body: /* wgsl */ `
let retained = min(prefix[prefixOffset + ${eligible.length - 1}u], ${pairCapacity}u);
state[stateOffset] = u32(retained == 0u);
state[stateOffset + 1u] = 0u;
state[stateOffset + 2u] = 0u;
state[stateOffset + 3u] = retained;
if (retained > 0u) { ${gate.armWGSL} }
else { ${gate.disarmWGSL} }`
    })
  ];
  for (let iteration = 0; iteration < maximumIterations; iteration++) {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-mask-reset-hooks-${iteration}`,
        operation: OPERATION,
        invocationCount: instanceCount,
        ...instanceDispatch,
        bindings: [
          binding('proposals', proposals, 'read_write'),
          binding('state', state, 'read_write')
        ],
        body: /* wgsl */ `
proposals[proposalsOffset + index] = index;
if (index == 0u) { state[stateOffset + 2u] = 0u; }`
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-mask-propose-hooks-${iteration}`,
        operation: OPERATION,
        invocationCount: pairCapacity,
        ...edgeDispatch,
        bindings: [
          binding('edges', edges),
          binding('roots', roots),
          binding('state', state),
          binding('proposals', proposals, 'atomic')
        ],
        body: /* wgsl */ `
if (index >= state[stateOffset + 3u]) { return; }
let pair = edges[edgesOffset + index];
let leftRoot = roots[rootsOffset + pair / ${instanceCount}u];
let rightRoot = roots[rootsOffset + pair % ${instanceCount}u];
let highRoot = max(leftRoot, rightRoot);
let lowRoot = min(leftRoot, rightRoot);
if (highRoot != lowRoot) {
  atomicMin(&proposals[proposalsOffset + highRoot], lowRoot);
}`
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-mask-apply-hooks-${iteration}`,
        operation: OPERATION,
        invocationCount: instanceCount,
        ...instanceDispatch,
        bindings: [
          binding('proposals', proposals),
          binding('roots', roots, 'read_write'),
          binding('state', state, 'atomic')
        ],
        body: /* wgsl */ `
let previousRoot = roots[rootsOffset + index];
var root = previousRoot;
// Every nontrivial hop strictly decreases the ID. The constructor caps the chain at 256.
for (var hop = 0u; hop < ${instanceCount}u; hop++) {
  let next = proposals[proposalsOffset + root];
  if (next == root) { break; }
  root = next;
}
roots[rootsOffset + index] = root;
if (root != previousRoot) { atomicOr(&state[stateOffset + 2u], 1u); }`
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-mask-finish-round-${iteration}`,
        operation: OPERATION,
        invocationCount: 1,
        bindings: [binding('state', state, 'read_write'), gate.binding],
        body: /* wgsl */ `
if (state[stateOffset] != 0u) { return; }
state[stateOffset + 1u] += 1u;
if (state[stateOffset + 2u] == 0u) {
  state[stateOffset] = 1u;
  ${gate.disarmWGSL}
}`
      })
    );
  }
  return nodes;
}
