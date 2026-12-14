// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUIterationStatusPort, GPUStatusScalar} from '../contracts/status';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../kernels/graph-chunk-dispatch';
import {
  createFillNode,
  createWGSLActiveCountDispatch,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelBinding
} from '../kernels/wgsl-kernel-nodes';
import {
  ACTIVE_SET_COMPACTION_NODE_ALLOWANCE,
  ACTIVE_SET_WORKGROUP_SIZE,
  MAXIMUM_ACTIVE_SET_PROPAGATION_ITERATIONS,
  MAXIMUM_ACTIVE_SET_ROW_COUNT
} from './active-set-parameters';
import {GPUActiveSet, validateActiveSetDispatchCapacity} from './gpu-active-set';

const OPERATION = 'active-set-iterations';
const DISPATCH_MODE = {'active-set': 0, adaptive: 1, 'whole-grid': 2} as const;

export const ACTIVE_SET_ITERATION_STATUS_FIELDS = [
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'activeCellCount',
  'processedCellCount',
  'wholeGridIterationCount'
] as const;

// The indirect updater reads dispatchCount's single-row subview, starting at byte 16.
const CONTROL_WORDS = {
  iterationCount: 0,
  activeCellCount: 1,
  processedCellCount: 2,
  wholeGridIterationCount: 3,
  dispatchCount: 4,
  wholeGrid: 5
} as const;
const CONTROL_LENGTH = 6;

export type GPUActiveSetDispatchMode = keyof typeof DISPATCH_MODE;

export type GPUActiveSetIterationStatus = Required<GPUIterationStatusPort> & {
  /** Total frontier entries visited. A row can contribute again if a caller reactivates it. */
  activeCellCount: GPUStatusScalar;
  /** Logical invocations before padding: frontier size for sparse rounds, full domain for dense. */
  processedCellCount: GPUStatusScalar;
  /** Number of rounds for which processedCellCount used the full domain size. */
  wholeGridIterationCount: GPUStatusScalar;
};

export type GPUActiveSetIterationOutput = {
  /** Optional packed count per budgeted round, including zeros after the frontier drains. */
  activeCounts?: GraphDataView<'uint32'>;
  status: GPUActiveSetIterationStatus;
};

export type GPUActiveSetIterationsProps = {
  id: string;
  /** Packed uint32 seed flags and the extent of the row domain. */
  seedMask: GraphDataView<'uint32'>;
  maximumIterations: number;
  /** Active-set by default. Dense routing requires expansion.wholeGridPredicate. */
  dispatchMode?: GPUActiveSetDispatchMode;
  output: GPUActiveSetIterationOutput;
  expansion: {
    bindings?: readonly WGSLKernelBinding[];
    declarations?: string;
    constants?: Readonly<Record<string, number>>;
    /** Runs once per current row, with activeRow and the one-based nextIteration in scope. */
    body: string;
    /** WGSL boolean expression testing whether activeRow belongs to the current dense frontier. */
    wholeGridPredicate?: string;
  };
};

const PREPARE_DECLARATIONS = /* wgsl */ `
override ROW_COUNT: u32;
override DISPATCH_MODE: u32;`;

const PREPARE_WGSL = /* wgsl */ `
  let frontierCount = currentCount[currentCountOffset];
  let hasWork = frontierCount != 0u;
  let denseEnough = frontierCount * 3u >= ROW_COUNT * 2u;
  let useWholeGrid = hasWork && (DISPATCH_MODE == 2u || (DISPATCH_MODE == 1u && denseEnough));
  let dispatchCount = select(frontierCount, ROW_COUNT, useWholeGrid);
  let iteration = control[controlOffset + ${CONTROL_WORDS.iterationCount}u];
  nextCount[nextCountOffset] = 0u;
  control[controlOffset + ${CONTROL_WORDS.iterationCount}u] = iteration + select(0u, 1u, hasWork);
  control[controlOffset + ${CONTROL_WORDS.activeCellCount}u] += frontierCount;
  control[controlOffset + ${CONTROL_WORDS.processedCellCount}u] += dispatchCount;
  control[controlOffset + ${CONTROL_WORDS.wholeGridIterationCount}u] += select(0u, 1u, useWholeGrid);
  control[controlOffset + ${CONTROL_WORDS.dispatchCount}u] = dispatchCount;
  control[controlOffset + ${CONTROL_WORDS.wholeGrid}u] = select(0u, 1u, useWholeGrid);`;

const APPEND_WGSL = /* wgsl */ `
fn appendActiveSetRow(row: u32) {
  let destination = atomicAdd(&nextCount[nextCountOffset], 1u);
  nextRows[nextRowsOffset + destination] = row;
}`;

/** Upper bound for the seed workflow, resets, round commands and status publication. @internal */
export function getActiveSetIterationNodeCount(maximumIterations: number): number {
  return ACTIVE_SET_COMPACTION_NODE_ALLOWANCE + 5 + 3 * maximumIterations;
}

/**
 * Schedules bounded active-set rounds for a contributor. The helper owns stable seed selection,
 * both frontiers, count resets and swaps, routing, indirect records, and status publication.
 * Callers validate their external views and namespace their additional WGSL bindings and symbols.
 * The expansion can call `appendActiveSetRow(row)` from its body or declarations. It must append
 * each next-frontier row at most once per round, and every row must be in `[0, seedMask.length)`.
 * A dense predicate must identify exactly the current frontier, even during concurrent expansion.
 * The graph owns scratch. Caller outputs are packed uint32 views, with one row per status and
 * maximumIterations rows for activeCounts. Views written by the helper must be disjoint.
 */
export function createGPUActiveSetIterations<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUActiveSetIterationsProps
): readonly GPUCommandNode<Parameters>[] {
  const {id, seedMask, maximumIterations, dispatchMode = 'active-set', output, expansion} = props;
  const identity = {id, contributor: OPERATION};
  validateSinglePackedView(seedMask, ['uint32'], identity, 'seedMask');
  const rowCount = seedMask.length;
  const {activeCounts, status} = output;
  validateCapacity(id, 'seedMask.length', rowCount, 1, MAXIMUM_ACTIVE_SET_ROW_COUNT);
  validateCapacity(
    id,
    'maximumIterations',
    maximumIterations,
    0,
    MAXIMUM_ACTIVE_SET_PROPAGATION_ITERATIONS
  );
  validateCommandNodeBudget(id, getActiveSetIterationNodeCount(maximumIterations));
  validateRequirement(
    id,
    Object.hasOwn(DISPATCH_MODE, dispatchMode),
    'dispatchMode must be active-set, adaptive, or whole-grid'
  );
  validateRequirement(
    id,
    dispatchMode === 'active-set' || Boolean(expansion.wholeGridPredicate?.trim()),
    'expansion.wholeGridPredicate must identify current rows in a dense dispatch mode'
  );
  const statusViews: Record<string, GraphDataView> = {};
  for (const name of ACTIVE_SET_ITERATION_STATUS_FIELDS) {
    const view = status[name];
    const path = `output.status.${name}`;
    validateSinglePackedView(view, ['uint32'], identity, path);
    validateViewLength(identity, path, view, 1);
    statusViews[path] = view;
  }
  if (activeCounts !== undefined) {
    validateSinglePackedView(activeCounts, ['uint32'], identity, 'output.activeCounts');
    validateViewLength(identity, 'output.activeCounts', activeCounts, maximumIterations);
    validateGraphViewsBelongToGraph(id, graph, [activeCounts]);
  }
  validateDisjointWritableViews(id, statusViews, {strictAlignedBindings: true});
  validateDisjointWritableViews(
    id,
    {...statusViews, 'output.activeCounts': activeCounts},
    {separateDispatches: true}
  );
  validateGraphChunkBindingRanges(graph, id, {
    seedMask,
    ...statusViews,
    'output.activeCounts': maximumIterations > 0 ? activeCounts : undefined
  });
  if (maximumIterations > 0) {
    validateActiveSetDispatchCapacity(
      graph.device,
      id,
      'seedMask.length',
      rowCount,
      ACTIVE_SET_WORKGROUP_SIZE
    );
  }
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'frontier scratch',
    4 * rowCount,
    'reduce seedMask.length'
  );
  const control = createTransientView(graph, `${id}-control`, 'uint32', CONTROL_LENGTH);
  const dispatchCount = graph.createDataView(control.buffer, {
    format: 'uint32',
    byteOffset: Uint32Array.BYTES_PER_ELEMENT * CONTROL_WORDS.dispatchCount,
    length: 1
  });
  let currentRows = createTransientView(graph, `${id}-frontier-first`, 'uint32', rowCount);
  let nextRows = createTransientView(graph, `${id}-frontier-second`, 'uint32', rowCount);
  let currentCount = createTransientView(graph, `${id}-count-first`, 'uint32', 1);
  let nextCount = createTransientView(graph, `${id}-count-second`, 'uint32', 1);
  const overflow = createTransientView(graph, `${id}-seed-overflow`, 'uint32', 1);
  const nodes: GPUCommandNode<Parameters>[] = [
    createFillNode(graph, {
      id: `${id}-reset-control`,
      operation: OPERATION,
      view: control,
      type: 'u32',
      value: '0u'
    }),
    ...new GPUActiveSet({
      id: `${id}-seeds`,
      mask: seedMask,
      output: {ids: currentRows, status: {count: currentCount, overflow}}
    }).getCommandNodes(graph)
  ];
  if (activeCounts && maximumIterations > 0) {
    nodes.push(
      createFillNode(graph, {
        id: `${id}-reset-active-counts`,
        operation: OPERATION,
        view: activeCounts,
        type: 'u32',
        value: '0u'
      })
    );
  }
  for (let iteration = 0; iteration < maximumIterations; iteration++) {
    const roundId = `${id}-iteration-${iteration}`;
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${roundId}-prepare`,
        operation: OPERATION,
        variant: 'prepare-frontier',
        invocationCount: 1,
        bindings: [
          getWGSLKernelBinding('currentCount', currentCount),
          getWGSLKernelBinding('nextCount', nextCount, 'read_write'),
          getWGSLKernelBinding('control', control, 'read_write'),
          ...(activeCounts
            ? [getWGSLKernelBinding('activeCounts', activeCounts, 'read_write')]
            : [])
        ],
        declarations: PREPARE_DECLARATIONS,
        constants: {ROW_COUNT: rowCount, DISPATCH_MODE: DISPATCH_MODE[dispatchMode]},
        body:
          PREPARE_WGSL +
          (activeCounts
            ? '\n  if (hasWork) { activeCounts[activeCountsOffset + iteration] = frontierCount; }'
            : '')
      })
    );
    const dispatch = createWGSLActiveCountDispatch(graph, {
      id: `${roundId}-dispatch`,
      operation: OPERATION,
      count: dispatchCount,
      maximumItemCount: rowCount,
      workgroupSize: ACTIVE_SET_WORKGROUP_SIZE
    });
    nodes.push(
      dispatch.updateNode,
      createWGSLKernelNode(graph, {
        id: `${roundId}-expand`,
        operation: OPERATION,
        variant: 'expand-frontier',
        invocationCount: rowCount,
        workgroupSize: ACTIVE_SET_WORKGROUP_SIZE,
        condition: dispatch.condition,
        extraResources: [{buffer: dispatch.condition.buffer, usage: 'indirect'}],
        bindings: [
          getWGSLKernelBinding('control', control),
          getWGSLKernelBinding('currentRows', currentRows),
          getWGSLKernelBinding('nextRows', nextRows, 'read_write'),
          getWGSLKernelBinding('nextCount', nextCount, 'atomic'),
          ...(expansion.bindings ?? [])
        ],
        declarations: `${APPEND_WGSL}\n${expansion.declarations ?? ''}`,
        constants: expansion.constants,
        body: /* wgsl */ `
  if (index >= control[controlOffset + ${CONTROL_WORDS.dispatchCount}u]) { return; }
  let nextIteration = control[controlOffset + ${CONTROL_WORDS.iterationCount}u];
  var activeRow = index;
  if (control[controlOffset + ${CONTROL_WORDS.wholeGrid}u] != 0u) {
    if (!(${expansion.wholeGridPredicate ?? 'true'})) { return; }
  } else {
    activeRow = currentRows[currentRowsOffset + index];
  }
  ${expansion.body}`
      })
    );
    [currentRows, nextRows] = [nextRows, currentRows];
    [currentCount, nextCount] = [nextCount, currentCount];
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-status`,
      operation: OPERATION,
      variant: 'publish-frontier-status',
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('control', control),
        getWGSLKernelBinding('frontierCount', currentCount),
        ...ACTIVE_SET_ITERATION_STATUS_FIELDS.map(name =>
          getWGSLKernelBinding(name, status[name], 'read_write')
        )
      ],
      body: /* wgsl */ `
  let finished = frontierCount[frontierCountOffset] == 0u;
  iterationCount[iterationCountOffset] = control[controlOffset + ${CONTROL_WORDS.iterationCount}u];
  converged[convergedOffset] = select(0u, 1u, finished);
  iterationLimitReached[iterationLimitReachedOffset] = select(1u, 0u, finished);
  activeCellCount[activeCellCountOffset] = control[controlOffset + ${CONTROL_WORDS.activeCellCount}u];
  processedCellCount[processedCellCountOffset] = control[controlOffset + ${CONTROL_WORDS.processedCellCount}u];
  wholeGridIterationCount[wholeGridIterationCountOffset] = control[controlOffset + ${CONTROL_WORDS.wholeGridIterationCount}u];`
    })
  );
  return nodes;
}
