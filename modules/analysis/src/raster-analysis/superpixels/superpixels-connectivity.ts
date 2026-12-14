// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {getComponentFlattenPassCount} from '../../analysis-core/kernels/raster-component-forest';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {NO_LABEL, STATE_WGSL} from './superpixels-kernels';
import {SUPERPIXEL_WORKGROUP_SIZE} from './superpixels-parameters';

/** Component state holds [rounds, converged, changed or deferred]. */
export const SUPERPIXEL_COMPONENT_STATE_WORDS = 3;
export const COMPONENT_STATE_WGSL = /* wgsl */ `
const COMPONENT_ROUNDS: u32 = 0u;
const COMPONENT_CONVERGED: u32 = 1u;
const COMPONENT_PENDING: u32 = 2u;
`;

/**
 * Joins snapshot roots across actual, equal-seed lattice edges. Hooking only roots from an
 * immutable forest and committing those links together preserves each previously joined group.
 * Native asynchronous hooking certifies full components at convergence. Here every budget exit
 * must also produce connected groups, so the proposals and parent updates use separate passes.
 */
export function getSuperpixelConnectivityNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  operation: string,
  width: number,
  maximumIterations: number,
  assignments: GraphDataView<'uint32'>,
  clusteringState: GraphDataView<'uint32'>
): {
  nodes: GPUCommandNode<Parameters>[];
  parents: GraphDataView<'uint32'>;
  state: GraphDataView<'uint32'>;
} {
  const cellCount = assignments.length;
  const parents = createTransientView(graph, `${id}-parents`, 'uint32', cellCount);
  const snapshot = createTransientView(graph, `${id}-snapshot`, 'uint32', cellCount);
  const proposals = createTransientView(graph, `${id}-proposals`, 'uint32', cellCount);
  const state = createTransientView(
    graph,
    `${id}-state`,
    'uint32',
    SUPERPIXEL_COMPONENT_STATE_WORDS
  );
  const workgroupSize = SUPERPIXEL_WORKGROUP_SIZE;
  const gate = createWGSLDispatchGate(graph, {
    id: `${id}-gate`,
    operation,
    shapes: [[cellCount, workgroupSize]]
  });
  const cellDispatch = gate.getGate(0);
  const bindings = getWGSLKernelBinding;
  const nodes: GPUCommandNode<Parameters>[] = [
    createWGSLKernelNode(graph, {
      id: `${id}-start`,
      operation,
      variant: 'start-four-connected-superpixels',
      invocationCount: cellCount,
      workgroupSize,
      bindings: [
        bindings('assignments', assignments),
        bindings('clusteringState', clusteringState),
        bindings('parents', parents, 'read_write'),
        bindings('componentState', state, 'read_write'),
        gate.binding
      ],
      declarations: STATE_WGSL + COMPONENT_STATE_WGSL,
      body: `let assigned = assignments[assignmentsOffset + index];
  parents[parentsOffset + index] = select(index, ${NO_LABEL}, assigned == ${NO_LABEL});
  if (index == 0u) {
    componentState[componentStateOffset + COMPONENT_ROUNDS] = 0u;
    componentState[componentStateOffset + COMPONENT_CONVERGED] = 0u;
    componentState[componentStateOffset + COMPONENT_PENDING] = 0u;
    ${gate.armWGSL}
    if (clusteringState[clusteringStateOffset + PARAMETERS_VALID] == 0u) {
      ${gate.disarmWGSL}
    }
  }`
    })
  ];

  for (let round = 0; round < maximumIterations; round++) {
    const roundId = `${id}-round-${round}`;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${roundId}-snapshot`,
        operation,
        variant: 'snapshot-superpixel-parents',
        invocationCount: cellCount,
        workgroupSize,
        ...cellDispatch,
        bindings: [
          bindings('parents', parents),
          bindings('snapshot', snapshot, 'read_write'),
          bindings('proposals', proposals, 'read_write')
        ],
        body: `snapshot[snapshotOffset + index] = parents[parentsOffset + index];
  proposals[proposalsOffset + index] = ${NO_LABEL};`
      }),
      createWGSLKernelNode(graph, {
        id: `${roundId}-offer`,
        operation,
        variant: 'propose-equal-seed-joins',
        invocationCount: cellCount,
        workgroupSize,
        ...cellDispatch,
        bindings: [
          bindings('assignments', assignments),
          bindings('snapshot', snapshot),
          bindings('proposals', proposals, 'atomic'),
          bindings('componentState', state, 'atomic')
        ],
        declarations:
          COMPONENT_STATE_WGSL +
          `
const WIDTH: u32 = ${width}u;

fn offerJoin(firstParent: u32, neighbor: u32, assigned: u32) {
  if (assignments[assignmentsOffset + neighbor] != assigned) { return; }
  let secondParent = snapshot[snapshotOffset + neighbor];
  if (firstParent == secondParent) { return; }
  // Defer an edge until both direct parents are verified roots of the snapshot.
  atomicStore(&componentState[componentStateOffset + COMPONENT_PENDING], 1u);
  if (snapshot[snapshotOffset + firstParent] == firstParent &&
      snapshot[snapshotOffset + secondParent] == secondParent) {
    let higher = max(firstParent, secondParent);
    atomicMin(&proposals[proposalsOffset + higher], min(firstParent, secondParent));
  }
}`,
        body: `let assigned = assignments[assignmentsOffset + index];
  if (assigned == ${NO_LABEL}) { return; }
  let firstParent = snapshot[snapshotOffset + index];
  if (index % WIDTH + 1u < WIDTH) { offerJoin(firstParent, index + 1u, assigned); }
  if (index + WIDTH < INVOCATION_COUNT) { offerJoin(firstParent, index + WIDTH, assigned); }`
      }),
      createWGSLKernelNode(graph, {
        id: `${roundId}-commit`,
        operation,
        variant: 'commit-connected-superpixel-groups',
        invocationCount: cellCount,
        workgroupSize,
        ...cellDispatch,
        bindings: [
          bindings('snapshot', snapshot),
          bindings('proposals', proposals),
          bindings('parents', parents, 'read_write')
        ],
        body: `let previous = snapshot[snapshotOffset + index];
  var parent = previous;
  if (previous == index) {
    parent = min(index, proposals[proposalsOffset + index]);
  } else if (previous != ${NO_LABEL}) {
    parent = snapshot[snapshotOffset + previous];
  }
  parents[parentsOffset + index] = parent;`
      }),
      createWGSLKernelNode(graph, {
        id: `${roundId}-advance`,
        operation,
        variant: 'advance-superpixel-connectivity',
        invocationCount: 1,
        bindings: [bindings('componentState', state, 'read_write'), gate.binding],
        declarations: COMPONENT_STATE_WGSL,
        body: `if (dispatch[dispatchOffset] != 0u) {
    componentState[componentStateOffset + COMPONENT_ROUNDS] += 1u;
    if (componentState[componentStateOffset + COMPONENT_PENDING] == 0u) {
      componentState[componentStateOffset + COMPONENT_CONVERGED] = 1u;
      ${gate.disarmWGSL}
    }
    componentState[componentStateOffset + COMPONENT_PENDING] = 0u;
  }`
      })
    );
  }

  // In a no-change round every equal-seed edge has identical direct parents. Each group is
  // connected, so all its cells already point to its root. On exhaustion, pointer doubling
  // resolves the roots of deeper trees without adding joins.
  const flattenPassCount = getComponentFlattenPassCount(cellCount);
  for (let pass = 0; pass < flattenPassCount; pass++) {
    const [source, destination] = pass % 2 === 0 ? [parents, snapshot] : [snapshot, parents];
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-flatten-${pass}`,
        operation,
        variant: 'flatten-connected-superpixel-groups',
        invocationCount: cellCount,
        workgroupSize,
        ...cellDispatch,
        bindings: [bindings('source', source), bindings('destination', destination, 'read_write')],
        body: `var parent = source[sourceOffset + index];
  if (parent != ${NO_LABEL}) { parent = source[sourceOffset + parent]; }
  destination[destinationOffset + index] = parent;`
      })
    );
  }
  return {nodes, parents, state};
}
