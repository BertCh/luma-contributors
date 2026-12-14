// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUNetworkStopTour} from './gpu-network-stop-tour';
import {
  getStopTourArcWGSL,
  STOP_TOUR_EXACT_LAYER_BODY,
  STOP_TOUR_EXACT_LAYER_WGSL,
  STOP_TOUR_LAYOUT_WGSL,
  STOP_TOUR_RECORDS_WGSL,
  STOP_TOUR_REDUCE_BODY,
  STOP_TOUR_ROUND_COST_WGSL,
  STOP_TOUR_SCORE_ROUTE_WGSL,
  STOP_TOUR_SCORE_WGSL,
  STOP_TOUR_STORE_BEST_WGSL
} from './stop-tour-kernels';
import {
  GPU_NETWORK_STOP_TOUR_MAXIMUM_TWO_OPT_STOP_COUNT,
  STOP_TOUR_OPERATION,
  STOP_TOUR_RECORD_WORD_COUNT,
  STOP_TOUR_STATE_WORD_COUNT
} from './stop-tour-parameters';

function readBinding(name: string, view: GraphDataView): WGSLKernelBinding {
  return {name, view, type: 'u32', access: 'read'};
}

function writeBinding(name: string, view: GraphDataView): WGSLKernelBinding {
  return {name, view, type: 'u32', access: 'read_write'};
}

/** Declares the validated subset passes or gated 2-opt passes and shared publication. @internal */
export function getStopTourNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  tour: GPUNetworkStopTour,
  recordCount: number,
  levels: readonly number[]
): GPUCommandNode<Parameters>[] {
  const {id, method, maximumIterations, props} = tour;
  const {matrix, output, stopIds, initialOrder} = props;
  const stopCount = matrix.rowCount;
  const exact = method === 'exact';
  const makeScratch = (role: string, length: number) =>
    createContributorTransientView(graph, `${id}-internal-${role}`, 'uint32', length);
  const state = makeScratch('state', STOP_TOUR_STATE_WORD_COUNT + stopCount);
  const records =
    recordCount > 0
      ? writeBinding('records', makeScratch('records', recordCount * STOP_TOUR_RECORD_WORD_COUNT))
      : undefined;
  const gate =
    !exact && maximumIterations > 0
      ? createWGSLDispatchGate(graph, {
          id: `${id}-internal-dispatch`,
          operation: STOP_TOUR_OPERATION,
          shapes: levels.map(count => [count] as const)
        })
      : undefined;
  const stateRead = readBinding('state', state);
  const stateWrite = writeBinding('state', state);
  const arcCosts = readBinding('arcCosts', matrix.values);
  const arcsWGSL = getStopTourArcWGSL(stopCount, matrix.direction === 'target-to-start');
  const stopCountWGSL = `const STOP_COUNT: u32 = ${stopCount}u;\nconst END_STOP: u32 = ${stopCount - 1}u;`;
  const nodes: GPUCommandNode<Parameters>[] = [];
  const add = (name: string, kernel: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>) => {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-${name}`,
        operation: STOP_TOUR_OPERATION,
        ...kernel
      })
    );
  };

  if (matrix.iterationLimitReached) {
    // Read the independent flag separately to keep the fully bound 2-opt initializer at eight
    // storage bindings. READY_WORD temporarily holds the upstream failure predicate.
    add('read-matrix-limit', {
      bindings: [stateWrite, readBinding('matrixLimit', matrix.iterationLimitReached)],
      invocationCount: 1,
      declarations: STOP_TOUR_LAYOUT_WGSL,
      body: 'state[stateOffset + READY_WORD] = matrixLimit[matrixLimitOffset];'
    });
  }

  add('initialize', {
    variant: exact ? 'exact-initialize' : 'two-opt-initialize',
    bindings: [
      stateWrite,
      readBinding('startNodes', matrix.startNodes),
      readBinding('targetNodes', matrix.targetNodes!),
      ...(matrix.converged ? [readBinding('matrixConverged', matrix.converged)] : []),
      ...(matrix.sourceComplete ? [readBinding('sourceComplete', matrix.sourceComplete)] : []),
      ...(initialOrder ? [readBinding('initialOrder', initialOrder)] : []),
      ...(exact ? [] : [arcCosts]),
      ...(gate ? [gate.binding] : [])
    ],
    invocationCount: 1,
    declarations: `${STOP_TOUR_SCORE_WGSL}
${STOP_TOUR_STORE_BEST_WGSL}
${exact ? stopCountWGSL : arcsWGSL + STOP_TOUR_SCORE_ROUTE_WGSL}`,
    body: /* wgsl */ `
  ${matrix.iterationLimitReached ? 'let matrixStopped = state[stateOffset + READY_WORD] != 0u;' : ''}
  state[stateOffset + READY_WORD] = 0u;
  state[stateOffset + ITERATION_WORD] = 0u;
  state[stateOffset + CONVERGED_WORD] = 0u;
  storeBestTourScore(missingTourScore());
  ${gate?.disarmWGSL ?? ''}
  ${matrix.iterationLimitReached ? 'if (matrixStopped) { return; }' : ''}
  ${matrix.converged ? 'if (matrixConverged[matrixConvergedOffset] != 1u) { return; }' : ''}
  ${matrix.sourceComplete ? 'if (sourceComplete[sourceCompleteOffset] != 1u) { return; }' : ''}
  // contract-allow: checks a fixed compact axis of at most ${GPU_NETWORK_STOP_TOUR_MAXIMUM_TWO_OPT_STOP_COUNT} stops.
  for (var position = 0u; position < STOP_COUNT; position++) {
    let nodeRow = startNodes[startNodesOffset + position];
    if (nodeRow == NONE || nodeRow != targetNodes[targetNodesOffset + position]) { return; }
  }
  ${
    exact
      ? ''
      : /* wgsl */ `
  ${
    initialOrder
      ? `var seenRows: array<u32, ${Math.ceil(GPU_NETWORK_STOP_TOUR_MAXIMUM_TWO_OPT_STOP_COUNT / 32)}>;`
      : ''
  }
  // contract-allow: seeds a bounded tour of at most ${GPU_NETWORK_STOP_TOUR_MAXIMUM_TWO_OPT_STOP_COUNT} rows.
  for (var position = 0u; position < STOP_COUNT; position++) {
    let stopRow = ${initialOrder ? 'initialOrder[initialOrderOffset + position]' : 'position'};
    ${
      initialOrder
        ? /* wgsl */ `
    if (stopRow >= STOP_COUNT || ((position == 0u || position == END_STOP) && stopRow != position)) {
      return;
    }
    let word = stopRow / 32u;
    let mask = 1u << (stopRow % 32u);
    if ((seenRows[word] & mask) != 0u) { return; }
    seenRows[word] |= mask;
    `
        : ''
    }
    state[stateOffset + ORDER_WORD + position] = stopRow;
  }
  storeBestTourScore(scoreTour(0u, 0u, 0u));
  ${gate?.armWGSL ?? ''}
  `
  }
  state[stateOffset + READY_WORD] = 1u;
`
  });

  if (exact && records) {
    const interiorCount = stopCount - 2;
    for (let subsetSize = 0; subsetSize <= interiorCount; subsetSize++) {
      add(`subset-${subsetSize}`, {
        variant: 'subset-layer',
        bindings: [stateRead, arcCosts, records],
        invocationCount: recordCount,
        declarations:
          STOP_TOUR_SCORE_WGSL + STOP_TOUR_RECORDS_WGSL + arcsWGSL + STOP_TOUR_EXACT_LAYER_WGSL,
        constants: {SUBSET_SIZE: subsetSize},
        body: STOP_TOUR_EXACT_LAYER_BODY
      });
    }
    add('trace', {
      variant: 'subset-trace',
      bindings: [stateWrite, records],
      invocationCount: 1,
      declarations: /* wgsl */ `
${STOP_TOUR_SCORE_WGSL}
${STOP_TOUR_RECORDS_WGSL}
${STOP_TOUR_STORE_BEST_WGSL}
${stopCountWGSL}`,
      body: /* wgsl */ `
  if (state[stateOffset + READY_WORD] == 0u) { return; }
  state[stateOffset + CONVERGED_WORD] = 1u;
  var remaining = (1u << (STOP_COUNT - 2u)) - 1u;
  let best = loadTourScore(remaining * END_STOP);
  storeBestTourScore(best);
  if (best.key == NONE) { return; }
  var currentStop = 0u;
  state[stateOffset + ORDER_WORD] = 0u;
  // contract-allow: reconstructs at most ten interior stops.
  for (var position = 1u; position < END_STOP; position++) {
    let nextStop = loadTourScore(remaining * END_STOP + currentStop).key;
    remaining ^= 1u << (nextStop - 1u);
    currentStop = nextStop;
    state[stateOffset + ORDER_WORD + position] = currentStop;
  }
  state[stateOffset + ORDER_WORD + END_STOP] = END_STOP;
`
    });
  }

  if (gate && records) {
    const scoreWGSL = STOP_TOUR_SCORE_WGSL + STOP_TOUR_RECORDS_WGSL;
    for (let pass = 0; pass < maximumIterations; pass++) {
      add(`score-${pass}`, {
        variant: 'score-reversal',
        bindings: [stateRead, arcCosts, records],
        invocationCount: levels[0],
        declarations: scoreWGSL + arcsWGSL + STOP_TOUR_SCORE_ROUTE_WGSL,
        body: /* wgsl */ `
  let firstPosition = index / STOP_COUNT;
  let lastPosition = index % STOP_COUNT;
  var score = missingTourScore();
  if (index == 0u || (firstPosition > 0u && firstPosition < lastPosition && lastPosition < END_STOP)) {
    score = scoreTour(firstPosition, lastPosition, index);
  }
  storeTourScore(index, score);
`,
        ...gate.getGate(0)
      });
      let inputBase = 0;
      for (let level = 1; level < levels.length; level++) {
        const inputCount = levels[level - 1];
        const outputBase = inputBase + inputCount;
        add(`reduce-${pass}-${level}`, {
          variant: 'reduce-reversals',
          bindings: [records],
          invocationCount: levels[level],
          declarations: /* wgsl */ `
${scoreWGSL}
override INPUT_BASE: u32;
override INPUT_COUNT: u32;
override OUTPUT_BASE: u32;`,
          constants: {INPUT_BASE: inputBase, INPUT_COUNT: inputCount, OUTPUT_BASE: outputBase},
          body: STOP_TOUR_REDUCE_BODY,
          ...gate.getGate(level)
        });
        inputBase = outputBase;
      }
      add(`apply-${pass}`, {
        variant: 'apply-reversal',
        bindings: [stateWrite, records, gate.binding],
        invocationCount: 1,
        declarations: scoreWGSL + STOP_TOUR_STORE_BEST_WGSL + stopCountWGSL,
        body: /* wgsl */ `
  if (state[stateOffset + READY_WORD] == 0u || state[stateOffset + CONVERGED_WORD] != 0u) { return; }
  state[stateOffset + ITERATION_WORD]++;
  let best = loadTourScore(${inputBase}u);
  // The unchanged route has key zero, so it wins every equal-cost comparison.
  if (best.key == NONE || best.key == 0u) {
    state[stateOffset + CONVERGED_WORD] = 1u;
    ${gate.disarmWGSL}
    return;
  }
  var firstPosition = best.key / STOP_COUNT;
  var lastPosition = best.key % STOP_COUNT;
  // contract-allow: swaps at most 63 interior position pairs of a 128-stop tour.
  while (firstPosition < lastPosition) {
    let firstIndex = stateOffset + ORDER_WORD + firstPosition;
    let lastIndex = stateOffset + ORDER_WORD + lastPosition;
    let firstStop = state[firstIndex];
    state[firstIndex] = state[lastIndex];
    state[lastIndex] = firstStop;
    firstPosition++;
    lastPosition--;
  }
  storeBestTourScore(best);
`
      });
    }
  }

  add('publish-order', {
    variant: 'publish-order',
    bindings: [
      stateRead,
      readBinding('startNodes', matrix.startNodes),
      ...(stopIds ? [readBinding('stopIds', stopIds)] : []),
      writeBinding('outRows', output.stopRows),
      writeBinding('outIds', output.sourceStopIds),
      writeBinding('outNodes', output.stopNodes)
    ],
    invocationCount: stopCount,
    declarations: STOP_TOUR_LAYOUT_WGSL,
    body: /* wgsl */ `
  var stopRow = NONE;
  var stopNode = NONE;
  var stopId = NONE;
  if (state[stateOffset + BEST_WORD + SUM_WORDS] != NONE) {
    stopRow = state[stateOffset + ORDER_WORD + index];
    stopNode = startNodes[startNodesOffset + stopRow];
    stopId = ${stopIds ? 'stopIds[stopIdsOffset + stopRow]' : 'stopNode'};
  }
  outRows[outRowsOffset + index] = stopRow;
  outNodes[outNodesOffset + index] = stopNode;
  outIds[outIdsOffset + index] = stopId;
`
  });
  add('publish-status', {
    variant: 'publish-status',
    bindings: [
      stateRead,
      writeBinding('outCost', output.cost),
      writeBinding('outValidity', output.validity),
      writeBinding('outComplete', output.status.complete),
      writeBinding('outConverged', output.status.converged),
      writeBinding('outIterations', output.status.iterationCount),
      writeBinding('outLimit', output.status.iterationLimitReached),
      writeBinding('outApproximation', output.status.approximation)
    ],
    invocationCount: 1,
    declarations: STOP_TOUR_LAYOUT_WGSL + STOP_TOUR_ROUND_COST_WGSL,
    body: /* wgsl */ `
  let usable = state[stateOffset + READY_WORD];
  let converged = state[stateOffset + CONVERGED_WORD];
  let valid = state[stateOffset + BEST_WORD + SUM_WORDS] != NONE;
  outCost[outCostOffset] = select(INFINITY_BITS, roundTourCost(), valid);
  outValidity[outValidityOffset] = u32(valid);
  outComplete[outCompleteOffset] = ${exact ? 'usable' : '0u'};
  outConverged[outConvergedOffset] = converged;
  outIterations[outIterationsOffset] = state[stateOffset + ITERATION_WORD];
  outLimit[outLimitOffset] = ${exact ? '0u' : 'usable * (1u - converged)'};
  outApproximation[outApproximationOffset] = ${exact ? '0u' : '1u'};
`
  });
  return nodes;
}
