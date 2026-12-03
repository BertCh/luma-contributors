// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNodeCondition,
  GPUCommandNode,
  GraphBufferUse,
  GraphDataView
} from '@luma.gl/graph/gpu-core';
import {createContributorTransientView} from '../contributor-transient-view';
import {validateCapacity, validateRequirement} from '../gpu-contributor-utils';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  type WGSLDispatchGate,
  type WGSLKernelBinding
} from '../wgsl-kernel-nodes';

/** Maximum accepted unrolled iteration budget for the contributors using this gate. @internal */
export const MAXIMUM_GATED_ITERATIONS = 1024;

/** Workgroup width used by the gate's indirect dispatch and its round kernels. @internal */
export const ITERATION_GATE_WORKGROUP_SIZE = 256;

/** Enforces the existing [1, 1024] budget at contributor construction. @internal */
export function validateIterationBudget(id: string, name: string, maximumIterations: number): void {
  validateCapacity(id, name, maximumIterations, 1, MAXIMUM_GATED_ITERATIONS);
}

/**
 * Graph-owned state of one GPU-gated iteration loop.
 *
 * `status` holds `[changed, enabled, iterationCount, converged]`. `dispatch` is the indirect
 * workgroup count of the gated kernel, kept in its own buffer because one buffer must not be both
 * an indirect argument and storage-written in one dispatch.
 *
 * @internal
 */
export type IterationState<Parameters> = {
  status: GraphDataView<'uint32'>;
  /** Indirect dispatch triple of the gated kernel, the view of {@link gate}. */
  dispatch: GraphDataView<'uint32'>;
  /** Dispatch gate that owns `dispatch`: its one slot holds the bounded dispatch dimensions. */
  gate: WGSLDispatchGate<Parameters>;
  /** Linear invocation count of the gated kernel. */
  invocationCount: number;
  /**
   * Status word that holds the iteration count at which the current execution stops. Set for
   * continued loops whose cumulative `iterationCount` carries over between executions, so
   * `maximumIterations` is a budget per execution and not a bound on the count.
   */
  limitWord?: number;
};

/**
 * Creates status and indirect-dispatch transients for a gated kernel with `invocationCount`
 * linear invocations in 256-wide workgroups.
 *
 * @internal
 */
export function createIterationState<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  operation: string,
  invocationCount: number,
  contributorId: string = id,
  options: {
    /** Caller-owned status view (at least 4 words) used instead of a graph transient. */
    status?: GraphDataView<'uint32'>;
    /** See {@link IterationState.limitWord}. */
    limitWord?: number;
  } = {}
): IterationState<Parameters> {
  const gate = createWGSLDispatchGate(graph, {
    id: `${id}-dispatch`,
    operation,
    shapes: [[invocationCount, ITERATION_GATE_WORKGROUP_SIZE]]
  });
  return {
    status:
      options.status ??
      createContributorTransientView(graph, operation, contributorId, `${id}-status`, 'uint32', 4),
    limitWord: options.limitWord,
    dispatch: gate.view,
    gate,
    invocationCount
  };
}

/** Returns the indirect GPU condition and resource use that gate one kernel on `state`. @internal */
export function getIterationCondition<Parameters>(
  state: IterationState<Parameters>,
  nodeId: string
): {condition: GPUCommandGraphNodeCondition<Parameters>; extraResources: GraphBufferUse[]} {
  const {condition, extraResources} = state.gate.getGate(0);
  return {condition: {...condition, id: `${nodeId}-gate`}, extraResources};
}

/** Returns a one-thread node that enables the loop and arms the indirect dispatch. @internal */
export function createIterationResetNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {id: string; operation: string; state: IterationState<Parameters>}
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: props.operation,
    variant: 'iteration-reset',
    bindings: [
      {name: 'status', view: props.state.status, type: 'u32', access: 'read_write'},
      props.state.gate.binding
    ],
    invocationCount: 1,
    body: `status[statusOffset + 0u] = 0u;
  status[statusOffset + 1u] = 1u;
  status[statusOffset + 2u] = 0u;
  status[statusOffset + 3u] = 0u;
  ${props.state.gate.armWGSL}`
  });
}

/** Returns the static budget or its absolute continuation limit in the bound status words. */
function getIterationLimitWGSL(limitWord: number | undefined, maximumIterations: number): string {
  return limitWord === undefined
    ? `${maximumIterations}u`
    : `status[statusOffset + ${limitWord}u]`;
}

/**
 * Returns a one-thread gate that runs after each gated iteration: it counts the iteration, clears
 * the change flag, and zeroes the indirect dispatch once an iteration changed nothing (converged)
 * or `maximumIterations` iterations ran. The WGSL source does not depend on the iteration index, so
 * every gate shares one shader.
 *
 * @internal
 */
export function createIterationGateNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    operation: string;
    state: IterationState<Parameters>;
    maximumIterations: number;
  }
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: props.operation,
    variant: 'iteration-gate',
    bindings: [
      {name: 'status', view: props.state.status, type: 'u32', access: 'read_write'},
      props.state.gate.binding
    ],
    invocationCount: 1,
    body: `if (status[statusOffset + 1u] == 0u) { return; }
  let changed = status[statusOffset + 0u];
  status[statusOffset + 0u] = 0u;
  let iterationCount = status[statusOffset + 2u] + 1u;
  status[statusOffset + 2u] = iterationCount;
  if (changed == 0u) {
    status[statusOffset + 1u] = 0u;
    status[statusOffset + 3u] = 1u;
    ${props.state.gate.disarmWGSL}
    return;
  }
  if (iterationCount >= ${getIterationLimitWGSL(props.state.limitWord, props.maximumIterations)}) {
    status[statusOffset + 1u] = 0u;
    ${props.state.gate.disarmWGSL}
  }`
  });
}

/** Default number of unrolled iterations that share one gate node. @internal */
export const ITERATION_GATE_INTERVAL = 4;

/** Largest gate group: one status bit per iteration of the group. @internal */
export const ITERATION_GATE_MAXIMUM_GROUP_SIZE = 32;

/**
 * Elements between consecutive words of a {@link IterationGateSlotTable}: 256 bytes, the storage
 * binding alignment, so every slot sub-view binds at element offset 0 and the WGSL of every round
 * is the same text.
 */
const ITERATION_GATE_SLOT_STRIDE = 64;

/**
 * Graph-owned table of gate-group positions, written once per encoding.
 *
 * Word `k` (at element `k * 64`) holds `k`. Round `k` of a gate group binds the one-word sub-view
 * {@link getSlot}`(k)` and reads its position from it, and the gate of a group of `n` rounds binds
 * `getSlot(n)` to read its size. So the position is data, never WGSL text (library rule 12), and
 * every round of a loop shares one pipeline.
 *
 * @internal
 */
export type IterationGateSlotTable<Parameters> = {
  /** Largest group size the table covers. */
  groupSize: number;
  /** One-thread-per-word node that writes the table; schedule it before the first round. */
  writeNode: GPUCommandNode<Parameters>;
  /** Returns the one-word view holding `slot`, for `slot` in `[0, groupSize]`. */
  getSlot: (slot: number) => GraphDataView<'uint32'>;
};

/** Creates a {@link IterationGateSlotTable} for groups of up to `groupSize` rounds. @internal */
export function createIterationGateSlotTable<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {id: string; operation: string; contributorId?: string; groupSize: number}
): IterationGateSlotTable<Parameters> {
  const {groupSize} = props;
  validateCapacity(
    `${props.operation}:`,
    'gate group size',
    groupSize,
    1,
    ITERATION_GATE_MAXIMUM_GROUP_SIZE
  );
  const table = createContributorTransientView(
    graph,
    props.operation,
    props.contributorId ?? props.id,
    `${props.id}-slots`,
    'uint32',
    (groupSize + 1) * ITERATION_GATE_SLOT_STRIDE
  );
  const writeNode = createWGSLKernelNode<Parameters>(graph, {
    id: `${props.id}-slots-write`,
    operation: props.operation,
    variant: 'gate-slot-table',
    bindings: [{name: 'slotTable', view: table, type: 'u32', access: 'read_write'}],
    invocationCount: groupSize + 1,
    body: `slotTable[slotTableOffset + index * ${ITERATION_GATE_SLOT_STRIDE}u] = index;`
  });
  const getSlot = (slot: number): GraphDataView<'uint32'> => {
    // Callers only ask for positions inside a group or for a group size, both within the table.
    validateRequirement(
      props.operation,
      Number.isSafeInteger(slot) && slot >= 0 && slot <= groupSize,
      `gate slot must be an integer in [0, ${groupSize}] (the group size)`
    );
    return graph.createDataView(table.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: table.byteOffset + slot * ITERATION_GATE_SLOT_STRIDE * 4
    });
  };
  return {groupSize, writeNode, getSlot};
}

/**
 * Returns a one-thread gate that closes a group of consecutive gated iterations.
 *
 * Iteration `k` of the group records a change with `atomicOr(&status[0], 1u << k)`, reading `k`
 * from its slot word. Inverting the mask makes its first unchanged round the first set bit.
 * The gate ignores bits outside the group and counts through the first unchanged round, or the
 * whole group if all rounds changed. It publishes convergence and zeroes the indirect dispatch
 * once converged or `maximumIterations` ran. Iterations
 * of a group that follow a converged one only re-run an idempotent fixpoint step, so results and
 * counts match one gate per iteration while the graph needs one gate node per group. The WGSL
 * depends on neither the group index nor its size, so every gate of a loop shares one pipeline.
 *
 * @internal
 */
export function createIterationGroupGateNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    operation: string;
    state: IterationState<Parameters>;
    maximumIterations: number;
    /** One-word view holding the number of iterations in this group, see {@link IterationGateSlotTable}. */
    groupSize: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: props.operation,
    variant: 'iteration-group-gate',
    bindings: [
      {name: 'status', view: props.state.status, type: 'u32', access: 'read_write'},
      props.state.gate.binding,
      {name: 'groupSize', view: props.groupSize, type: 'u32', access: 'read'}
    ],
    invocationCount: 1,
    body: `if (status[statusOffset + 1u] == 0u) { return; }
  let changedBits = status[statusOffset + 0u];
  status[statusOffset + 0u] = 0u;
  let size = groupSize[groupSizeOffset];
  let firstUnchanged = countTrailingZeros(~changedBits);
  let converged = firstUnchanged < size;
  let executed = select(size, firstUnchanged + 1u, converged);
  let iterationCount = status[statusOffset + 2u] + executed;
  status[statusOffset + 2u] = iterationCount;
  if (converged) {
    status[statusOffset + 1u] = 0u;
    status[statusOffset + 3u] = 1u;
    ${props.state.gate.disarmWGSL}
    return;
  }
  if (iterationCount >= ${getIterationLimitWGSL(props.state.limitWord, props.maximumIterations)}) {
    status[statusOffset + 1u] = 0u;
    ${props.state.gate.disarmWGSL}
  }`
  });
}

/** Per-iteration context passed to the node factory of {@link createGatedLoopNodes}. @internal */
export type GatedRound<Parameters> = {
  /** Unique node ID of this iteration's kernel. */
  nodeId: string;
  /**
   * Zero-based unrolled iteration index, for choosing among a fixed set of kernel variants only.
   * It must never reach WGSL text or an override constant (library rule 12).
   */
  iteration: number;
  /**
   * Binding of this iteration's slot word (its position inside the gate group). The round kernel
   * must declare it; {@link markChangedWGSL} and {@link roundSlotWGSL} read it.
   */
  slotBinding: WGSLKernelBinding;
  /** WGSL `u32` expression of this iteration's position inside its gate group. */
  roundSlotWGSL: string;
  /** WGSL statement that records "something changed" for this iteration. */
  markChangedWGSL: string;
  /** Indirect GPU condition gating the kernel. */
  condition: GPUCommandGraphNodeCondition<Parameters>;
  /** Resource uses the kernel must declare. */
  extraResources: GraphBufferUse[];
};

/**
 * Unrolls `maximumIterations` gated iterations with one gate node per `groupSize` iterations.
 *
 * `createRound` builds each iteration's kernel, must declare `slotBinding`, and must run
 * `markChangedWGSL` whenever the iteration changed anything. The first node,
 * `${gateId}-slots-write`, writes the gate slot table. The node count is
 * `1 + maximumIterations + ceil(maximumIterations / groupSize)`. The group position comes
 * from a slot word, so rounds with the same kernel
 * variant share one pipeline whatever their index.
 *
 * @internal
 */
export function createGatedLoopNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    /** Prefix of the round node IDs; round `i` is `${id}-${i}`. */
    id: string;
    /** Prefix of the gate node IDs; the gate after round `i` is `${gateId}-${i}`. Defaults to `${id}-gate`. */
    gateId?: string;
    operation: string;
    state: IterationState<Parameters>;
    maximumIterations: number;
    groupSize?: number;
    createRound: (round: GatedRound<Parameters>) => GPUCommandNode<Parameters>;
  }
): GPUCommandNode<Parameters>[] {
  const groupSize = Math.min(
    props.groupSize ?? ITERATION_GATE_INTERVAL,
    ITERATION_GATE_MAXIMUM_GROUP_SIZE,
    Math.max(props.maximumIterations, 1)
  );
  const gateId = props.gateId ?? `${props.id}-gate`;
  const slotTable = createIterationGateSlotTable<Parameters>(graph, {
    id: gateId,
    operation: props.operation,
    groupSize
  });
  const nodes: GPUCommandNode<Parameters>[] = [slotTable.writeNode];
  for (let start = 0; start < props.maximumIterations; start += groupSize) {
    const size = Math.min(groupSize, props.maximumIterations - start);
    for (let groupOffset = 0; groupOffset < size; groupOffset++) {
      const iteration = start + groupOffset;
      const nodeId = `${props.id}-${iteration}`;
      const {condition, extraResources} = getIterationCondition<Parameters>(
        props.state,
        nodeId
      );
      nodes.push(
        props.createRound({
          nodeId,
          iteration,
          slotBinding: {
            name: 'roundSlot',
            view: slotTable.getSlot(groupOffset),
            type: 'u32',
            access: 'read'
          },
          roundSlotWGSL: 'roundSlot[roundSlotOffset]',
          markChangedWGSL: 'atomicOr(&status[statusOffset], 1u << roundSlot[roundSlotOffset]);',
          condition,
          extraResources
        })
      );
    }
    nodes.push(
      createIterationGroupGateNode<Parameters>(graph, {
        id: `${gateId}-${start}`,
        operation: props.operation,
        state: props.state,
        maximumIterations: props.maximumIterations,
        groupSize: slotTable.getSlot(size)
      })
    );
  }
  return nodes;
}

/**
 * Publishes the loop result after the scheduled rounds finish. At that point an unconverged run
 * has exhausted its budget, so the optional `iterationLimitReached` word is set.
 *
 * @internal
 */
export function createIterationFinalizeNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    operation: string;
    state: IterationState<Parameters>;
    converged?: GraphDataView<'uint32'>;
    iterationCount?: GraphDataView<'uint32'>;
    /** Optional: 1 when the iteration limit stopped an unconverged run, else 0. */
    iterationLimitReached?: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  const bindings: WGSLKernelBinding[] = [
    {name: 'status', view: props.state.status, type: 'u32', access: 'read'}
  ];
  if (props.converged) {
    bindings.push({name: 'converged', view: props.converged, type: 'u32', access: 'read_write'});
  }
  if (props.iterationLimitReached) {
    bindings.push({
      name: 'iterationLimitReached',
      view: props.iterationLimitReached,
      type: 'u32',
      access: 'read_write'
    });
  }
  if (props.iterationCount) {
    bindings.push({
      name: 'iterationCount',
      view: props.iterationCount,
      type: 'u32',
      access: 'read_write'
    });
  }
  return createWGSLKernelNode<Parameters>(graph, {
    id: props.id,
    operation: props.operation,
    variant: 'iteration-finalize',
    bindings,
    invocationCount: 1,
    body: `${props.converged ? 'converged[convergedOffset] = status[statusOffset + 3u];' : ''}
  ${props.iterationCount ? 'iterationCount[iterationCountOffset] = status[statusOffset + 2u];' : ''}
  ${props.iterationLimitReached ? 'iterationLimitReached[iterationLimitReachedOffset] = 1u - status[statusOffset + 3u];' : ''}`
  });
}
