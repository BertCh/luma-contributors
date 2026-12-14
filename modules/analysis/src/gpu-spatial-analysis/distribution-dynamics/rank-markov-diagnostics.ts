// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  type WGSLDispatchGate,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL, IS_FINITE_BITS_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {GPU_TRANSITION_DEFAULT_MINIMUM_TRANSITIONS} from './gpu-transition-diagnostics';
import type {GPUTransitionMatrixOutput} from './gpu-transition-matrix';

const OPERATION = 'GPURankMarkov';
/** The dense matrix bounds the state axis to 65,535, or at most 256 tiles of 256 states. */
const STATE_TILE_SIZE = 256;
/** Two totals passes, sparsity classification/reduction/publication and solver setup/publication. */
const DIAGNOSTIC_FIXED_NODE_ALLOWANCE = 16;
/** Two gate updates, escape reduction, matrix update and back-substitution per removable state. */
const DIAGNOSTIC_NODES_PER_PIVOT = 5;

/** Scratch binding sizes and command allowance used before Rank Markov declares resources. @internal */
export function getRankMarkovTiledDiagnosticPlan(
  stateCount: number,
  output: GPUTransitionMatrixOutput
): {estimatedCommandNodeCount: number; bindings: Record<string, number>} {
  if (!output.steadyStates && !output.stateSparsity) {
    return {estimatedCommandNodeCount: 0, bindings: {}};
  }
  const stateBytes = stateCount * 4;
  const tileBytes = stateBytes * Math.ceil(stateCount / STATE_TILE_SIZE);
  return {
    estimatedCommandNodeCount:
      DIAGNOSTIC_FIXED_NODE_ALLOWANCE +
      (output.steadyStates ? DIAGNOSTIC_NODES_PER_PIVOT * (stateCount - 1) : 0),
    bindings: {
      'diagnostic outgoing tiles': tileBytes,
      ...(output.stateSparsity ? {'diagnostic sparsity flags': stateBytes} : {}),
      ...(output.steadyStates
        ? {
            'diagnostic chainWork: states * states * 4': stateCount * stateBytes,
            'diagnostic incoming tiles': tileBytes,
            'diagnostic outgoing totals': stateBytes,
            'diagnostic escape probabilities': stateBytes,
            'diagnostic log weights': stateBytes
          }
        : {})
    }
  };
}

/** The finite missing marker is outside the sum of log magnitudes for this state and f32 range. */
const LOG_WEIGHT_WGSL = `const LOG_ZERO: f32 = -1e30;

fn isLogZero(value: f32) -> bool {
  return value == LOG_ZERO;
}

fn addLogWeights(first: f32, second: f32) -> f32 {
  if (isLogZero(first)) { return second; }
  if (isLogZero(second)) { return first; }
  return max(first, second) + log(1.0 + exp(min(first, second) - max(first, second)));
}`;

/** A fixed lane tree combines the tiles of one escape, one back-substitution step or the total. */
function getPivotReductionWGSL(combine: string): string {
  return `var<workgroup> partials: array<f32, ${STATE_TILE_SIZE}>;

fn reducePivot(value: f32, lane: u32) -> f32 {
  partials[lane] = value;
  workgroupBarrier();
  for (var stride = ${STATE_TILE_SIZE / 2}u; stride > 0u; stride >>= 1u) {
    if (lane < stride) {
      let first = partials[lane];
      let second = partials[lane + stride];
      partials[lane] = ${combine};
    }
    workgroupBarrier();
  }
  return partials[0];
}`;
}

/**
 * Single-chain diagnostics for Rank Markov's dense counts. The caller preflights all views and
 * scratch before declaring any graph resources. The count tensor's total fits uint32. @internal
 */
export function createRankMarkovTiledDiagnosticNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  stateCount: number,
  output: GPUTransitionMatrixOutput
): GPUCommandNode<Parameters>[] {
  const {counts, stateSparsity, steadyStates, status} = output;
  if (!steadyStates && !stateSparsity) return [];

  const nodes: GPUCommandNode<Parameters>[] = [];
  const stateTileCount = Math.ceil(stateCount / STATE_TILE_SIZE);
  const declarations = `const STATE_COUNT: u32 = ${stateCount}u;
const STATE_TILE_SIZE: u32 = ${STATE_TILE_SIZE}u;
const STATE_TILE_COUNT: u32 = ${stateTileCount}u;`;
  const transient = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, `${id}-${name}`, format, length);
  const bind = (
    name: string,
    view: GraphDataView<'float32' | 'uint32'>,
    access: WGSLKernelBinding['access'] = 'read',
    type: WGSLKernelBinding['type'] = view.format === 'float32' ? 'f32' : 'u32'
  ): WGSLKernelBinding => ({name, view, access, type});
  const declareNode = (
    variant: string,
    invocationCount: number,
    bindings: WGSLKernelBinding[],
    body: string,
    options: Partial<WGSLKernelProps<Parameters>> = {}
  ) =>
    nodes.push(
      createWGSLKernelNode(graph, {
        ...options,
        id: options.id ?? `${id}-${variant}`,
        operation: OPERATION,
        variant,
        invocationCount,
        bindings,
        declarations: `${declarations}\n${options.declarations ?? ''}`,
        body
      })
    );

  const outgoingTiles = transient('outgoing-tiles', 'uint32', stateCount * stateTileCount);
  const incomingTiles = steadyStates
    ? transient('incoming-tiles', 'uint32', stateCount * stateTileCount)
    : undefined;
  const outgoingTotals = steadyStates
    ? transient('outgoing-totals', 'uint32', stateCount)
    : undefined;
  const sparsityFlags = stateSparsity
    ? transient('sparsity-flags', 'uint32', stateCount)
    : undefined;
  // The control words hold the first used state, the failure flag and the current pivot.
  const control = steadyStates ? transient('control', 'uint32', 3) : undefined;
  if (control) {
    declareNode(
      'tiled-diagnostic-reset',
      1,
      [bind('control', control, 'read_write')],
      `control[controlOffset] = STATE_COUNT;
  control[controlOffset + 1u] = 0u;
  control[controlOffset + 2u] = STATE_COUNT;`
    );
  }

  declareNode(
    'tiled-diagnostic-totals',
    stateCount * stateTileCount,
    [
      bind('counts', counts),
      bind('outgoingTiles', outgoingTiles, 'read_write'),
      ...(incomingTiles ? [bind('incomingTiles', incomingTiles, 'read_write')] : [])
    ],
    `let state = index / STATE_TILE_COUNT;
  let tile = index % STATE_TILE_COUNT;
  var outgoing = 0u;
  ${incomingTiles ? 'var incoming = 0u;' : ''}
  for (var lane = 0u; lane < STATE_TILE_SIZE; lane++) {
    let other = tile * STATE_TILE_SIZE + lane;
    if (other < STATE_COUNT) {
      outgoing += counts[countsOffset + state * STATE_COUNT + other];
      ${incomingTiles ? 'incoming |= counts[countsOffset + other * STATE_COUNT + state];' : ''}
    }
  }
  outgoingTiles[outgoingTilesOffset + index] = outgoing;
  ${incomingTiles ? 'incomingTiles[incomingTilesOffset + index] = incoming;' : ''}`
  );
  declareNode(
    'tiled-diagnostic-classify',
    stateCount,
    [
      bind('outgoingTiles', outgoingTiles),
      ...(outgoingTotals ? [bind('outgoingTotals', outgoingTotals, 'read_write')] : []),
      ...(incomingTiles ? [bind('incomingTiles', incomingTiles)] : []),
      ...(control ? [bind('control', control, 'read_write', 'atomic<u32>')] : []),
      ...(sparsityFlags ? [bind('sparsityFlags', sparsityFlags, 'read_write')] : [])
    ],
    `var outgoing = 0u;
  ${incomingTiles ? 'var incoming = 0u;' : ''}
  for (var tile = 0u; tile < STATE_TILE_COUNT; tile++) {
    let address = index * STATE_TILE_COUNT + tile;
    outgoing += outgoingTiles[outgoingTilesOffset + address];
    ${incomingTiles ? 'incoming |= incomingTiles[incomingTilesOffset + address];' : ''}
  }
  ${outgoingTotals ? 'outgoingTotals[outgoingTotalsOffset + index] = outgoing;' : ''}
  ${
    control
      ? `if (outgoing != 0u) {
    atomicMin(&control[controlOffset], index);
  } else if (incoming != 0u) {
    atomicOr(&control[controlOffset + 1u], 1u);
  }`
      : ''
  }
  ${
    sparsityFlags
      ? `// Each count is at most 65,535, so summing the two 16-bit fields cannot carry.
  sparsityFlags[sparsityFlagsOffset + index] =
    select(0u, 1u, outgoing > 0u && outgoing < ${GPU_TRANSITION_DEFAULT_MINIMUM_TRANSITIONS}u) |
    select(0u, 65536u, outgoing == 0u);`
      : ''
  }`
  );

  if (stateSparsity && sparsityFlags) {
    const sparsityTotal = transient('sparsity-total', 'uint32', 1);
    nodes.push(
      ...new GPUReduction({
        id: `${id}-sparsity-sum`,
        input: sparsityFlags,
        output: sparsityTotal,
        operation: 'sum'
      }).getCommandNodes<Parameters>(graph)
    );
    declareNode(
      'tiled-diagnostic-sparsity',
      1,
      [bind('sparsityTotal', sparsityTotal), bind('stateSparsity', stateSparsity, 'read_write')],
      `let counts = sparsityTotal[sparsityTotalOffset];
  stateSparsity[stateSparsityOffset] = counts & 0xffffu;
  stateSparsity[stateSparsityOffset + 1u] = counts >> 16u;`
    );
  }
  if (!steadyStates || !control || !outgoingTotals) return nodes;

  const chainWork = transient('chain-work', 'float32', stateCount ** 2);
  const escapes = transient('escapes', 'float32', stateCount);
  const logWeights = transient('log-weights', 'float32', stateCount);
  const logTotal = transient('log-total', 'float32', 1);
  declareNode(
    'tiled-diagnostic-initialize-matrix',
    stateCount ** 2,
    [
      bind('counts', counts),
      bind('outgoingTotals', outgoingTotals),
      bind('chainWork', chainWork, 'read_write')
    ],
    `let outgoing = outgoingTotals[outgoingTotalsOffset + index / STATE_COUNT];
  chainWork[chainWorkOffset + index] = f32(counts[countsOffset + index]) / f32(max(outgoing, 1u));`
  );

  const cooperative = {workgroupSize: STATE_TILE_SIZE, guardIndex: false};
  const reductionGate = createWGSLDispatchGate<Parameters>(graph, {
    id: `${id}-reduction-gate`,
    operation: OPERATION,
    shapes: [[STATE_TILE_SIZE, STATE_TILE_SIZE]]
  });
  const preparePivot = (
    phase: 'escape' | 'back-substitute',
    pivot: number,
    updateGate?: WGSLDispatchGate<Parameters>
  ) =>
    declareNode(
      `tiled-diagnostic-prepare-${phase}`,
      1,
      [
        bind('control', control, 'read_write'),
        bind('outgoingTotals', outgoingTotals),
        reductionGate.binding,
        ...(updateGate ? [{...updateGate.binding, name: 'updateDispatch'}] : [])
      ],
      `let pivot = control[controlOffset + 2u] ${phase === 'escape' ? '- 1u' : '+ 1u'};
  control[controlOffset + 2u] = pivot;
  ${reductionGate.armWGSL}
  if (control[controlOffset + 1u] != 0u || pivot <= control[controlOffset] ||
      outgoingTotals[outgoingTotalsOffset + pivot] == 0u) {
    ${reductionGate.disarmWGSL}
  }
  ${
    updateGate
      ? `// The escape dispatch arms this separate gate only if the pivot has positive escape.
  updateDispatch[updateDispatchOffset] = 0u;
  updateDispatch[updateDispatchOffset + 1u] = 1u;
  updateDispatch[updateDispatchOffset + 2u] = 1u;`
      : ''
  }`,
      {id: `${id}-prepare-${phase}-${pivot}`}
    );
  const gates = new Map<number, WGSLDispatchGate<Parameters>>();
  for (let pivot = stateCount - 1; pivot > 0; pivot--) {
    // A rounded square uses fewer than twice the required lanes and shares gate buffers and
    // shader modules between pivots with the same dispatch shape.
    const invocationCount = 2 ** Math.ceil(Math.log2(pivot * pivot));
    let gate = gates.get(invocationCount);
    if (!gate) {
      gate = createWGSLDispatchGate(graph, {
        id: `${id}-update-gate-${invocationCount}`,
        operation: OPERATION,
        shapes: [[invocationCount, STATE_TILE_SIZE]]
      });
      gates.set(invocationCount, gate);
    }
    preparePivot('escape', pivot, gate);
    declareNode(
      'tiled-diagnostic-escape',
      STATE_TILE_SIZE,
      [
        bind('control', control, 'read_write'),
        bind('chainWork', chainWork),
        bind('escapes', escapes, 'read_write'),
        gate.binding
      ],
      `let pivot = control[controlOffset + 2u];
  var subtotal = 0.0;
  for (var tile = 0u; tile < STATE_TILE_COUNT; tile++) {
    let destination = tile * STATE_TILE_SIZE + localInvocationIndex;
    if (destination < pivot) {
      subtotal += chainWork[chainWorkOffset + pivot * STATE_COUNT + destination];
    }
  }
  let escape = reducePivot(subtotal, localInvocationIndex);
  if (localInvocationIndex == 0u) {
    // A subnormal escape can flush to zero in the subsequent f32 division.
    if (escape >= 0x1p-126f && isFiniteBits(escape)) {
      escapes[escapesOffset + pivot] = escape;
      ${gate.armWGSL}
    } else {
      control[controlOffset + 1u] = 1u;
    }
  }`,
      {
        ...cooperative,
        ...reductionGate.getGate(0),
        id: `${id}-escape-${pivot}`,
        declarations: `${IS_FINITE_BITS_WGSL}
${getPivotReductionWGSL('first + second')}`
      }
    );
    declareNode(
      'tiled-diagnostic-eliminate',
      invocationCount,
      [
        bind('control', control),
        bind('escapes', escapes),
        bind('chainWork', chainWork, 'read_write')
      ],
      `let pivot = control[controlOffset + 2u];
  if (index >= pivot * pivot) { return; }
  let origin = index / pivot;
  let destination = index % pivot;
  let address = chainWorkOffset + origin * STATE_COUNT + destination;
  let entry = chainWork[chainWorkOffset + origin * STATE_COUNT + pivot];
  // Normalize the pivot's exit row first. Its ratio is bounded, even for a tiny escape.
  let exitProbability = chainWork[chainWorkOffset + pivot * STATE_COUNT + destination] /
    escapes[escapesOffset + pivot];
  chainWork[address] += entry * exitProbability;`,
      {
        ...gate.getGate(0),
        id: `${id}-eliminate-${pivot}`,
        workgroupSize: STATE_TILE_SIZE
      }
    );
  }

  declareNode(
    'tiled-diagnostic-initialize-weights',
    stateCount,
    [bind('control', control, 'read_write'), bind('logWeights', logWeights, 'read_write')],
    `let root = control[controlOffset];
  logWeights[logWeightsOffset + index] = select(LOG_ZERO, 0.0, index == root);
  if (index == 0u) {
    control[controlOffset + 2u] = 0u;
  }`,
    {declarations: LOG_WEIGHT_WGSL}
  );
  for (let pivot = 1; pivot < stateCount; pivot++) {
    preparePivot('back-substitute', pivot);
    declareNode(
      'tiled-diagnostic-back-substitute',
      STATE_TILE_SIZE,
      [
        bind('control', control, 'read_write'),
        bind('chainWork', chainWork),
        bind('escapes', escapes),
        bind('logWeights', logWeights, 'read_write')
      ],
      `let pivot = control[controlOffset + 2u];
  var subtotal = LOG_ZERO;
  for (var tile = 0u; tile < STATE_TILE_COUNT; tile++) {
    let origin = tile * STATE_TILE_SIZE + localInvocationIndex;
    if (origin < pivot) {
      let entry = chainWork[chainWorkOffset + origin * STATE_COUNT + pivot];
      let weight = logWeights[logWeightsOffset + origin];
      if (entry > 0.0 && !isLogZero(weight)) {
        subtotal = addLogWeights(subtotal, weight + log(entry));
      }
    }
  }
  let weightedIncoming = reducePivot(subtotal, localInvocationIndex);
  if (localInvocationIndex == 0u) {
    // A zero incoming weight means the root cannot reach this state. Checking only the
    // descending escape sums would accept a chain that merely drains into the root.
    if (isLogZero(weightedIncoming)) {
      control[controlOffset + 1u] = 1u;
      return;
    }
    let logWeight = weightedIncoming - log(escapes[escapesOffset + pivot]);
    if (!isFiniteBits(logWeight)) {
      control[controlOffset + 1u] = 1u;
    } else {
      logWeights[logWeightsOffset + pivot] = logWeight;
    }
  }`,
      {
        ...cooperative,
        ...reductionGate.getGate(0),
        id: `${id}-back-substitute-${pivot}`,
        declarations: `${IS_FINITE_BITS_WGSL}
${LOG_WEIGHT_WGSL}
${getPivotReductionWGSL('addLogWeights(first, second)')}`
      }
    );
  }

  declareNode(
    'tiled-diagnostic-prepare-normalize',
    1,
    [bind('control', control), bind('logTotal', logTotal, 'read_write'), reductionGate.binding],
    `logTotal[logTotalOffset] = LOG_ZERO;
  ${reductionGate.armWGSL}
  if (control[controlOffset] == STATE_COUNT || control[controlOffset + 1u] != 0u) {
    ${reductionGate.disarmWGSL}
  }`,
    {declarations: LOG_WEIGHT_WGSL}
  );
  declareNode(
    'tiled-diagnostic-normalize',
    STATE_TILE_SIZE,
    [bind('logWeights', logWeights), bind('logTotal', logTotal, 'read_write')],
    `var subtotal = LOG_ZERO;
  for (var tile = 0u; tile < STATE_TILE_COUNT; tile++) {
    let state = tile * STATE_TILE_SIZE + localInvocationIndex;
    if (state < STATE_COUNT) {
      subtotal = addLogWeights(subtotal, logWeights[logWeightsOffset + state]);
    }
  }
  let total = reducePivot(subtotal, localInvocationIndex);
  if (localInvocationIndex == 0u) { logTotal[logTotalOffset] = total; }`,
    {
      ...cooperative,
      ...reductionGate.getGate(0),
      declarations: `${LOG_WEIGHT_WGSL}\n${getPivotReductionWGSL('addLogWeights(first, second)')}`
    }
  );

  const converged = status?.converged;
  declareNode(
    'tiled-diagnostic-publish',
    stateCount,
    [
      bind('control', control),
      bind('logWeights', logWeights),
      bind('logTotal', logTotal),
      bind('steadyStates', steadyStates, 'read_write'),
      ...(converged ? [bind('converged', converged, 'read_write')] : [])
    ],
    `let empty = control[controlOffset] == STATE_COUNT && control[controlOffset + 1u] == 0u;
  let total = logTotal[logTotalOffset];
  let solved = control[controlOffset + 1u] == 0u && !isLogZero(total) && isFiniteBits(total);
  var probability = getNaN();
  if (solved) {
    let weight = logWeights[logWeightsOffset + index];
    probability = 0.0;
    if (!isLogZero(weight)) { probability = exp(weight - total); }
  }
  steadyStates[steadyStatesOffset + index] = probability;
  ${converged ? 'if (index == 0u) { converged[convergedOffset] = u32(empty || solved); }' : ''}`,
    {declarations: `${GET_NAN_WGSL}\n${IS_FINITE_BITS_WGSL}\n${LOG_WEIGHT_WGSL}`}
  );
  return nodes;
}
