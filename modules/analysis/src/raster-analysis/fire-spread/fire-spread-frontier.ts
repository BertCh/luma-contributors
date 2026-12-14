// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUActiveSet} from '../../analysis-core/active-set/index';
import {
  ACTIVE_SET_COMPACTION_NODE_ALLOWANCE,
  ACTIVE_SET_WORKGROUP_SIZE
} from '../../analysis-core/active-set/active-set-parameters';
import {
  createWGSLActiveCountDispatch,
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPURasterFireSpreadStatus} from './gpu-raster-fire-spread';

export const FIRE_FRONTIER_WORKGROUP_SIZE = ACTIVE_SET_WORKGROUP_SIZE;
export const FIRE_FRONTIER_NODES_PER_ROUND = 7;
// Covers GPUActiveSet's publication and scratch, band normalization and fire initialization/publication.
export const FIRE_FRONTIER_FIXED_NODE_ALLOWANCE = ACTIVE_SET_COMPACTION_NODE_ALLOWANCE + 12;

type FireFrontierPlan = {
  id: string;
  operation: string;
  cellCount: number;
  maximumIterations: number;
  frontierCapacity: number;
  first: GraphDataView<'float32x3'>;
  physics: GraphDataView<'float32x4'>;
  ignitionMask: GraphDataView<'uint32'>;
  status: GPURasterFireSpreadStatus;
  settingsBinding: WGSLKernelBinding;
  gridWGSL: string;
  stepDeclarations: string;
  relaxDeclarations: string;
  relaxLabel: string;
  seedTime: string;
};

/**
 * Expand strictly improved labels to a deduplicated destination list. Gather from the previous
 * labels in dense stencil order, then commit in a separate dispatch. An unchanged origin cannot
 * improve a destination that has already considered it, so omitting other destinations preserves
 * the Jacobi rounds. Scratch is initialized before use on every encoding.
 */
export function getFireFrontierNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: FireFrontierPlan
): readonly GPUCommandNode<Parameters>[] {
  const {
    id,
    operation,
    cellCount,
    frontierCapacity,
    maximumIterations,
    first,
    physics,
    ignitionMask,
    status,
    settingsBinding,
    gridWGSL,
    stepDeclarations,
    relaxDeclarations,
    relaxLabel,
    seedTime
  } = plan;
  const seedFlags = createTransientView(graph, `${id}-seed-flags`, 'uint32', cellCount);
  const stamps = createTransientView(graph, `${id}-candidate-stamps`, 'uint32', cellCount);
  const sourceRows = createTransientView(graph, `${id}-source-rows`, 'uint32', frontierCapacity);
  const sourceCount = createTransientView(graph, `${id}-source-count`, 'uint32', 1);
  const candidateRows = createTransientView(
    graph,
    `${id}-candidate-rows`,
    'uint32',
    frontierCapacity
  );
  const candidateCount = createTransientView(graph, `${id}-candidate-count`, 'uint32', 1);
  const proposals = createTransientView(graph, `${id}-proposals`, 'float32x3', frontierCapacity);
  const overflow = createTransientView(graph, `${id}-frontier-overflow`, 'uint32', 1);
  // [completed rounds, convergence flag]. Stamp zero belongs to initialization.
  const control = createTransientView(graph, `${id}-frontier-control`, 'uint32', 2);
  const nodes: GPUCommandNode<Parameters>[] = [
    createWGSLKernelNode(graph, {
      id: `${id}-seed`,
      operation,
      variant: 'seed-frontier',
      invocationCount: cellCount,
      bindings: [
        settingsBinding,
        getWGSLKernelBinding('ignitionMask', ignitionMask),
        getWGSLKernelBinding('physics', physics),
        getWGSLKernelBinding('first', first, 'read_write'),
        getWGSLKernelBinding('seedFlags', seedFlags, 'read_write'),
        getWGSLKernelBinding('stamps', stamps, 'read_write')
      ],
      declarations: gridWGSL,
      body: /* wgsl */ `
  ${seedTime}
  seedFlags[seedFlagsOffset + index] = select(0u, 1u, burning);
  stamps[stampsOffset + index] = 0u;`
    }),
    ...new GPUActiveSet({
      id: `${id}-compact-seeds`,
      mask: seedFlags,
      output: {ids: sourceRows, status: {count: sourceCount, overflow}},
      workgroupSize: FIRE_FRONTIER_WORKGROUP_SIZE
    }).getCommandNodes(graph),
    createWGSLKernelNode(graph, {
      id: `${id}-reset-frontier-control`,
      operation,
      variant: 'reset-frontier',
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('control', control, 'read_write'),
        getWGSLKernelBinding('candidateCount', candidateCount, 'read_write'),
        getWGSLKernelBinding('sourceCount', sourceCount, 'read_write'),
        getWGSLKernelBinding('overflow', overflow)
      ],
      body: /* wgsl */ `
  control[controlOffset] = 0u;
  control[controlOffset + 1u] = 0u;
  candidateCount[candidateCountOffset] = 0u;
  if (overflow[overflowOffset] != 0u) { sourceCount[sourceCountOffset] = 0u; }`
    })
  ];
  for (let round = 0; round < maximumIterations; round++) {
    const roundId = `${id}-frontier-${round}`;
    const sourceDispatch = createWGSLActiveCountDispatch(graph, {
      id: `${roundId}-dispatch-sources`,
      operation,
      count: sourceCount,
      maximumItemCount: frontierCapacity,
      workgroupSize: FIRE_FRONTIER_WORKGROUP_SIZE
    });
    const candidateDispatch = createWGSLActiveCountDispatch(graph, {
      id: `${roundId}-dispatch-candidates`,
      operation,
      count: candidateCount,
      maximumItemCount: frontierCapacity,
      workgroupSize: FIRE_FRONTIER_WORKGROUP_SIZE
    });
    nodes.push(
      sourceDispatch.updateNode,
      createWGSLKernelNode(graph, {
        id: `${roundId}-expand`,
        operation,
        variant: 'expand-frontier',
        invocationCount: frontierCapacity,
        workgroupSize: FIRE_FRONTIER_WORKGROUP_SIZE,
        condition: sourceDispatch.condition,
        extraResources: [{buffer: sourceDispatch.condition.buffer, usage: 'indirect'}],
        bindings: [
          settingsBinding,
          getWGSLKernelBinding('physics', physics),
          getWGSLKernelBinding('sourceRows', sourceRows),
          getWGSLKernelBinding('sourceCount', sourceCount),
          getWGSLKernelBinding('candidateRows', candidateRows, 'read_write'),
          getWGSLKernelBinding('candidateCount', candidateCount, 'atomic'),
          getWGSLKernelBinding('stamps', stamps, 'atomic'),
          getWGSLKernelBinding('control', control)
        ],
        declarations: `${stepDeclarations}\noverride FRONTIER_CAPACITY: u32;`,
        constants: {FRONTIER_CAPACITY: frontierCapacity},
        body: /* wgsl */ `
  if (index >= sourceCount[sourceCountOffset]) { return; }
  let source = sourceRows[sourceRowsOffset + index];
  let origin = vec2i(i32(source % GRID_WIDTH), i32(source / GRID_WIDTH));
  let stamp = control[controlOffset] + 1u;
  for (var direction = 0u; direction < STENCIL_SIZE; direction++) {
    let destination = origin + getStepOffset(direction);
    if (any(destination < vec2i(0)) || any(destination >= vec2i(i32(GRID_WIDTH), i32(GRID_HEIGHT)))) { continue; }
    let cell = getCellIndex(destination);
    if (physics[physicsOffset + 4u * cell] <= 0.0) { continue; }
    if (atomicExchange(&stamps[stampsOffset + cell], stamp) == stamp) { continue; }
    let slot = atomicAdd(&candidateCount[candidateCountOffset], 1u);
    if (slot < FRONTIER_CAPACITY) { candidateRows[candidateRowsOffset + slot] = cell; }
  }`
      }),
      createWGSLKernelNode(graph, {
        id: `${roundId}-prepare-gather`,
        operation,
        variant: 'prepare-frontier-gather',
        invocationCount: 1,
        bindings: [
          getWGSLKernelBinding('sourceCount', sourceCount, 'read_write'),
          getWGSLKernelBinding('candidateCount', candidateCount, 'read_write'),
          getWGSLKernelBinding('overflow', overflow, 'read_write'),
          getWGSLKernelBinding('control', control, 'read_write')
        ],
        declarations: 'override FRONTIER_CAPACITY: u32;',
        constants: {FRONTIER_CAPACITY: frontierCapacity},
        body: /* wgsl */ `
  sourceCount[sourceCountOffset] = 0u;
  if (candidateCount[candidateCountOffset] > FRONTIER_CAPACITY) {
    overflow[overflowOffset] = 1u;
  }
  if (overflow[overflowOffset] != 0u || control[controlOffset + 1u] != 0u) {
    candidateCount[candidateCountOffset] = 0u;
    return;
  }
  control[controlOffset] += 1u;`
      }),
      candidateDispatch.updateNode,
      createWGSLKernelNode(graph, {
        id: `${roundId}-gather`,
        operation,
        variant: 'gather-frontier',
        invocationCount: frontierCapacity,
        workgroupSize: FIRE_FRONTIER_WORKGROUP_SIZE,
        condition: candidateDispatch.condition,
        extraResources: [{buffer: candidateDispatch.condition.buffer, usage: 'indirect'}],
        bindings: [
          settingsBinding,
          getWGSLKernelBinding('physics', physics),
          getWGSLKernelBinding('previous', first),
          getWGSLKernelBinding('candidateRows', candidateRows),
          getWGSLKernelBinding('candidateCount', candidateCount),
          getWGSLKernelBinding('proposals', proposals, 'read_write')
        ],
        declarations: relaxDeclarations,
        body: /* wgsl */ `
  if (index >= candidateCount[candidateCountOffset]) { return; }
  let cell = candidateRows[candidateRowsOffset + index];
  ${relaxLabel}
  let proposal = proposalsOffset + 3u * index;
  proposals[proposal] = bestTime.x;
  proposals[proposal + 1u] = bestTime.y;
  proposals[proposal + 2u] = select(0.0, bestMove, isEarlier(bestTime, previousTime));`
      }),
      createWGSLKernelNode(graph, {
        id: `${roundId}-commit`,
        operation,
        variant: 'commit-frontier',
        invocationCount: frontierCapacity,
        workgroupSize: FIRE_FRONTIER_WORKGROUP_SIZE,
        // Same list as gather, a separate dispatch so no gather reads a partially committed round.
        condition: {...candidateDispatch.condition, id: `${roundId}-commit-dispatch`},
        extraResources: [{buffer: candidateDispatch.condition.buffer, usage: 'indirect'}],
        bindings: [
          getWGSLKernelBinding('candidateRows', candidateRows),
          getWGSLKernelBinding('candidateCount', candidateCount),
          getWGSLKernelBinding('proposals', proposals),
          getWGSLKernelBinding('first', first, 'read_write'),
          getWGSLKernelBinding('sourceRows', sourceRows, 'read_write'),
          getWGSLKernelBinding('sourceCount', sourceCount, 'atomic')
        ],
        body: /* wgsl */ `
  if (index >= candidateCount[candidateCountOffset]) { return; }
  let proposal = proposalsOffset + 3u * index;
  let incomingStep = proposals[proposal + 2u];
  if (incomingStep == 0.0) { return; }
  let cell = candidateRows[candidateRowsOffset + index];
  let labelWord = firstOffset + 3u * cell;
  first[labelWord] = proposals[proposal];
  first[labelWord + 1u] = proposals[proposal + 1u];
  first[labelWord + 2u] = incomingStep;
  // A candidate occurs once, so the new source count cannot exceed the admitted candidate count.
  let slot = atomicAdd(&sourceCount[sourceCountOffset], 1u);
  sourceRows[sourceRowsOffset + slot] = cell;`
      }),
      createWGSLKernelNode(graph, {
        id: `${roundId}-finish`,
        operation,
        variant: 'finish-frontier-round',
        invocationCount: 1,
        bindings: [
          getWGSLKernelBinding('candidateCount', candidateCount, 'read_write'),
          getWGSLKernelBinding('sourceCount', sourceCount),
          getWGSLKernelBinding('overflow', overflow),
          getWGSLKernelBinding('control', control, 'read_write')
        ],
        body: /* wgsl */ `
  candidateCount[candidateCountOffset] = 0u;
  if (overflow[overflowOffset] == 0u && sourceCount[sourceCountOffset] == 0u) {
    control[controlOffset + 1u] = 1u;
  }`
      })
    );
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-finalize`,
      operation,
      variant: 'finalize-frontier',
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('control', control),
        getWGSLKernelBinding('overflow', overflow),
        getWGSLKernelBinding('iterationCount', status.iterationCount, 'read_write'),
        getWGSLKernelBinding('converged', status.converged, 'read_write'),
        getWGSLKernelBinding('iterationLimitReached', status.iterationLimitReached, 'read_write'),
        ...(status.candidateOverflow
          ? [getWGSLKernelBinding('candidateOverflow', status.candidateOverflow, 'read_write')]
          : [])
      ],
      body: /* wgsl */ `
  let finished = control[controlOffset + 1u] != 0u;
  let lost = overflow[overflowOffset];
  iterationCount[iterationCountOffset] = control[controlOffset];
  converged[convergedOffset] = select(0u, 1u, finished);
  iterationLimitReached[iterationLimitReachedOffset] = select(0u, 1u, !finished && lost == 0u);
  ${status.candidateOverflow ? 'candidateOverflow[candidateOverflowOffset] = lost;' : ''}`
    })
  );
  return nodes;
}
