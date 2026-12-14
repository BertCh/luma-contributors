// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUSort} from '@luma.gl/graph/gpu-primitives';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {validateGPUStorageBindingByteLength} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFillNode,
  createWGSLActiveCountDispatch,
  createWGSLDispatchGate,
  createWGSLKernelNode,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUParetoRankingProps} from './gpu-pareto-ranking';
import {
  ACCUMULATE_PARETO_CROWDING_WGSL,
  COUNT_PARETO_DOMINANCE_WGSL,
  DOMINANCE_TILE_WIDTH,
  getDominanceTileDeclarations,
  getInitializeParetoRowsBody,
  INITIALIZE_PARETO_ROWS_WGSL,
  MARK_PARETO_FRONT_WGSL,
  PARETO_CROWDING_DECLARATIONS,
  PARETO_STATE_WGSL,
  PARETO_WORKGROUP_SIZE,
  PUBLISH_PARETO_CROWDING_DECLARATIONS,
  PUBLISH_PARETO_CROWDING_WGSL,
  REMOVE_PARETO_FRONT_DECLARATIONS,
  REMOVE_PARETO_FRONT_WGSL
} from './pareto-ranking-kernels';
import {GPU_PARETO_RANKING_MISSING_ROW} from './pareto-ranking-parameters';
import {
  PARETO_EXACT_SCORE_BODY,
  PARETO_EXACT_SCORE_DECLARATIONS,
  PARETO_SCORE_TOURNAMENT_BODY,
  PARETO_SCORE_TOURNAMENT_DECLARATIONS,
  PARETO_SCORE_WORD_COUNT
} from './pareto-weighted-score-wgsl';

const OPERATION = 'GPUParetoRanking';
const STATE_LENGTH = 4;
const FRONTIER_COUNT_ROW = 3;
const INDIRECT_WORD_COUNT = 3;

type ParetoRankingNodeProps = Readonly<GPUParetoRankingProps> & {
  id: string;
  rowCount: number;
  maximumIterations: number;
};

type ParetoRankingKernelProps<Parameters> = Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>;

export function getParetoRankingCommandNodeCount(
  rowCount: number,
  objectiveCount: number,
  maximumIterations: number
): number {
  // Published bitonic sort takes at most one command per network stage plus init and gather.
  const levels = Math.ceil(Math.log2(rowCount));
  const maximumSortNodes = (levels * (levels + 1)) / 2 + 2;
  return (
    17 + 4 * Math.min(maximumIterations, rowCount) + objectiveCount * (4 + 2 * maximumSortNodes)
  );
}

export function getParetoRankingCommandNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: ParetoRankingNodeProps
): GPUCommandNode<Parameters>[] {
  const {id, rowCount, objectiveCount, weightVectorCount, maximumIterations, output} = props;
  const scoreCount = rowCount * weightVectorCount;
  const scoreTileCount = Math.ceil(rowCount / PARETO_WORKGROUP_SIZE);
  const scoreScratchLength = scoreCount * PARETO_SCORE_WORD_COUNT;
  const controlWordCount = (Math.floor(maximumIterations / 2) + 1) * INDIRECT_WORD_COUNT;
  for (const [name, length] of [
    ['ordered objective keys', rowCount * objectiveCount],
    ['front bounds', rowCount * 2],
    ['weighted score keys', scoreScratchLength],
    ['round control dispatches', controlWordCount]
  ] as const) {
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      name,
      length * 4,
      'reduce rowCount, objectiveCount or weightVectorCount'
    );
  }

  const {status, ...rowOutputs} = output;
  validateGraphChunkBindingRanges(graph, id, {
    objectives: props.objectives,
    mask: props.mask,
    parameters: props.parameters,
    ...Object.fromEntries(
      Object.entries(rowOutputs).map(([name, view]) => [`output.${name}`, view])
    ),
    ...Object.fromEntries(
      Object.entries(status).map(([name, view]) => [`output.status.${name}`, view])
    )
  });

  const words = (name: string, length: number, usage = Buffer.STORAGE) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length, usage);
  const kernel = (suffix: string, options: ParetoRankingKernelProps<Parameters>) =>
    createWGSLKernelNode(graph, {id: `${id}-${suffix}`, operation: OPERATION, ...options});
  const read = (
    name: string,
    view: GraphDataView,
    type: 'u32' | 'f32' = 'u32'
  ): WGSLKernelBinding => ({name, view, type, access: 'read'});
  const write = (
    name: string,
    view: GraphDataView,
    type: WGSLKernelBinding['type'] = 'u32'
  ): WGSLKernelBinding => ({name, view, type, access: 'read_write'});
  const clear = (name: string, view: GraphDataView<'uint32'>, value: number) =>
    createFillNode(graph, {
      id: `${id}-${name}`,
      operation: OPERATION,
      view,
      value: `${value}u`,
      type: 'u32'
    });

  const countDeclarations = /* wgsl */ `
const ROW_COUNT: u32 = ${rowCount}u;
const OBJECTIVE_COUNT: u32 = ${objectiveCount}u;
const MISSING: u32 = ${GPU_PARETO_RANKING_MISSING_ROW}u;`;
  const nodes: GPUCommandNode<Parameters>[] = [];
  const orderKeys = words('order-keys', rowCount * objectiveCount);
  const crowding = words('crowding', rowCount);
  const state = words('state', STATE_LENGTH);
  const pending = words('pending', rowCount);
  const frontier = words('frontier', rowCount);
  const validity = read('validity', output.validity);
  const rank = read('rank', output.rank);
  const parameters = read('parameters', props.parameters);
  const orderedObjectives = read('orderKeys', orderKeys);
  const tileCount = Math.ceil(rowCount / DOMINANCE_TILE_WIDTH);
  const gate = createWGSLDispatchGate(graph, {
    id: `${id}-front-gate`,
    operation: OPERATION,
    shapes: [[rowCount, PARETO_WORKGROUP_SIZE]]
  });

  // A round reads its own indirect slot and arms only the next slot. The slots
  // alternate buffers because indirect and writable storage uses cannot coexist.
  const controlDispatches = [
    words('even-round-controls', controlWordCount, Buffer.STORAGE | Buffer.INDIRECT),
    words('odd-round-controls', controlWordCount, Buffer.STORAGE | Buffer.INDIRECT)
  ];
  const removal = createWGSLActiveCountDispatch(graph, {
    id: `${id}-front-size`,
    operation: OPERATION,
    count: state,
    countRow: FRONTIER_COUNT_ROW,
    maximumItemCount: rowCount,
    workgroupSize: PARETO_WORKGROUP_SIZE,
    invocationsPerItem: rowCount
  });
  const updateRemoval = removal.updateNode;
  if (updateRemoval.type !== 'compute') {
    throw new Error(`${id} frontier dispatch updater must be a compute node`);
  }
  const removalDispatch = graph.createDataView(removal.condition.buffer, {
    format: 'uint32',
    length: INDIRECT_WORD_COUNT
  });

  nodes.push(
    clear('initialize-state', state, 0),
    clear('initialize-even-controls', controlDispatches[0], 0),
    clear('initialize-odd-controls', controlDispatches[1], 0),
    clear('initialize-removal-dispatch', removalDispatch, 0),
    kernel('initialize-rows', {
      invocationCount: rowCount,
      bindings: [
        read('objectives', props.objectives),
        parameters,
        write('validity', output.validity),
        write('rank', output.rank),
        write('dominanceCount', output.dominanceCount),
        write('orderKeys', orderKeys),
        write('state', state, 'atomic<u32>'),
        ...(props.mask ? [read('mask', props.mask)] : [])
      ],
      declarations: countDeclarations + INITIALIZE_PARETO_ROWS_WGSL,
      body: getInitializeParetoRowsBody(Boolean(props.mask))
    }),
    kernel('count-dominance', {
      invocationCount: tileCount * tileCount * PARETO_WORKGROUP_SIZE,
      workgroupSize: PARETO_WORKGROUP_SIZE,
      guardIndex: false,
      bindings: [
        orderedObjectives,
        validity,
        write('dominanceCount', output.dominanceCount, 'atomic<u32>')
      ],
      declarations: countDeclarations + getDominanceTileDeclarations(objectiveCount, rowCount),
      body: COUNT_PARETO_DOMINANCE_WGSL
    }),
    kernel('copy-pending-counts', {
      invocationCount: rowCount,
      bindings: [read('dominanceCount', output.dominanceCount), write('pending', pending)],
      body: 'pending[pendingOffset + index] = dominanceCount[dominanceCountOffset + index];'
    }),
    kernel('start-fronts', {
      invocationCount: 1,
      bindings: [write('state', state), gate.binding, write('firstControl', controlDispatches[0])],
      declarations: PARETO_STATE_WGSL,
      body: `
let validCount = state[stateOffset + VALID_COUNT];
state[stateOffset + UNRESOLVED_COUNT] = validCount;
${gate.armWGSL}
if (validCount == 0u) {
  ${gate.disarmWGSL}
} else {
  firstControl[firstControlOffset] = 1u;
  firstControl[firstControlOffset + 1u] = 1u;
  firstControl[firstControlOffset + 2u] = 1u;
}`
    })
  );

  for (let iteration = 0; iteration < maximumIterations; iteration++) {
    const control = controlDispatches[iteration % 2];
    const nextControl = controlDispatches[(iteration + 1) % 2];
    const nextControlOffset = Math.floor((iteration + 1) / 2) * INDIRECT_WORD_COUNT;
    const controlCondition = {
      id: `${id}-round-control-${iteration}`,
      source: 'gpu',
      mode: 'indirect',
      buffer: control.buffer,
      byteOffset: Math.floor(iteration / 2) * INDIRECT_WORD_COUNT * Uint32Array.BYTES_PER_ELEMENT
    } as const;
    nodes.push(
      kernel(`mark-front-${iteration}`, {
        invocationCount: rowCount,
        workgroupSize: PARETO_WORKGROUP_SIZE,
        ...gate.getGate(0),
        bindings: [
          validity,
          write('rank', output.rank),
          read('pending', pending),
          write('frontier', frontier),
          write('state', state, 'atomic<u32>')
        ],
        declarations: countDeclarations + PARETO_STATE_WGSL,
        body: MARK_PARETO_FRONT_WGSL
      }),
      {
        ...updateRemoval,
        id: `${id}-front-size-${iteration}`,
        condition: controlCondition,
        resources: [...(updateRemoval.resources ?? []), {buffer: control, usage: 'indirect'}]
      },
      kernel(`remove-front-${iteration}`, {
        invocationCount: rowCount * rowCount,
        workgroupSize: PARETO_WORKGROUP_SIZE,
        condition: removal.condition,
        extraResources: [{buffer: removalDispatch, usage: 'indirect'}],
        bindings: [
          validity,
          rank,
          orderedObjectives,
          read('state', state),
          read('frontier', frontier),
          write('pending', pending, 'atomic<u32>')
        ],
        declarations: countDeclarations + PARETO_STATE_WGSL + REMOVE_PARETO_FRONT_DECLARATIONS,
        body: REMOVE_PARETO_FRONT_WGSL
      }),
      kernel(`finish-front-${iteration}`, {
        invocationCount: 1,
        condition: controlCondition,
        extraResources: [{buffer: control, usage: 'indirect'}],
        bindings: [
          write('state', state),
          gate.binding,
          write('nextControl', nextControl),
          write('removalDispatch', removalDispatch)
        ],
        declarations: PARETO_STATE_WGSL + '\noverride NEXT_CONTROL_OFFSET: u32;',
        constants: {NEXT_CONTROL_OFFSET: nextControlOffset},
        body: `
let frontierSize = state[stateOffset + FRONTIER_COUNT];
state[stateOffset + ITERATION_COUNT] += 1u;
let remainingRows = state[stateOffset + UNRESOLVED_COUNT] - frontierSize;
state[stateOffset + UNRESOLVED_COUNT] = remainingRows;
state[stateOffset + FRONTIER_COUNT] = 0u;
removalDispatch[removalDispatchOffset] = 0u;
if (remainingRows == 0u) {
  ${gate.disarmWGSL}
} else {
  nextControl[nextControlOffset + NEXT_CONTROL_OFFSET] = 1u;
  nextControl[nextControlOffset + NEXT_CONTROL_OFFSET + 1u] = 1u;
  nextControl[nextControlOffset + NEXT_CONTROL_OFFSET + 2u] = 1u;
}`
      })
    );
  }

  // Stable sort by objective, then by rank. The input sequence is ascending row index,
  // so objective ties within a front retain row order across both sorts.
  const sortKeys = words('sort-keys', rowCount);
  const inputRows = words('input-rows', rowCount);
  const objectiveKeys = words('objective-keys', rowCount);
  const objectiveRows = words('objective-rows', rowCount);
  const frontKeys = words('front-keys', rowCount);
  const frontRows = words('front-rows', rowCount);
  const bounds = words('front-bounds', rowCount * 2);
  nodes.push(clear('initialize-crowding', crowding, 0));
  for (let objective = 0; maximumIterations > 0 && objective < objectiveCount; objective++) {
    const declarations = `${countDeclarations}\nconst OBJECTIVE_INDEX: u32 = ${objective}u;`;
    nodes.push(
      kernel(`prepare-objective-${objective}`, {
        invocationCount: rowCount,
        bindings: [orderedObjectives, write('sortKeys', sortKeys), write('inputRows', inputRows)],
        declarations,
        body: `
sortKeys[sortKeysOffset + index] = orderKeys[orderKeysOffset + index * OBJECTIVE_COUNT + OBJECTIVE_INDEX];
inputRows[inputRowsOffset + index] = index;`
      }),
      ...new GPUSort({
        id: `${id}-sort-objective-${objective}`,
        algorithm: 'bitonic',
        keys: sortKeys,
        values: inputRows,
        outputKeys: objectiveKeys,
        outputValues: objectiveRows
      }).getCommandNodes(graph),
      kernel(`prepare-front-keys-${objective}`, {
        invocationCount: rowCount,
        bindings: [rank, read('objectiveRows', objectiveRows), write('sortKeys', sortKeys)],
        body: 'sortKeys[sortKeysOffset + index] = rank[rankOffset + objectiveRows[objectiveRowsOffset + index]];'
      }),
      ...new GPUSort({
        id: `${id}-sort-front-${objective}`,
        algorithm: 'bitonic',
        keys: sortKeys,
        values: objectiveRows,
        outputKeys: frontKeys,
        outputValues: frontRows
      }).getCommandNodes(graph),
      kernel(`find-front-bounds-${objective}`, {
        invocationCount: rowCount,
        bindings: [read('frontKeys', frontKeys), write('bounds', bounds)],
        declarations: countDeclarations,
        body: `
let frontRank = frontKeys[frontKeysOffset + index];
if (frontRank == MISSING) { return; }
if (index == 0u || frontKeys[frontKeysOffset + index - 1u] != frontRank) {
  bounds[boundsOffset + 2u * frontRank] = index;
}
if (index + 1u == ROW_COUNT || frontKeys[frontKeysOffset + index + 1u] != frontRank) {
  bounds[boundsOffset + 2u * frontRank + 1u] = index;
}`
      }),
      kernel(`accumulate-crowding-${objective}`, {
        invocationCount: rowCount,
        bindings: [
          orderedObjectives,
          read('frontKeys', frontKeys),
          read('frontRows', frontRows),
          read('bounds', bounds),
          write('crowding', crowding)
        ],
        declarations: declarations + PARETO_CROWDING_DECLARATIONS,
        body: ACCUMULATE_PARETO_CROWDING_WGSL
      })
    );
  }

  nodes.push(
    kernel('publish-crowding', {
      invocationCount: rowCount,
      bindings: [
        rank,
        read('crowding', crowding),
        write('crowdingDistance', output.crowdingDistance, 'f32')
      ],
      declarations: countDeclarations + PUBLISH_PARETO_CROWDING_DECLARATIONS,
      body: PUBLISH_PARETO_CROWDING_WGSL
    })
  );

  const scores = words('weighted-score-keys', scoreScratchLength);
  const tileWinners = words('weight-tile-winners', scoreTileCount * weightVectorCount);
  const winCounts = words('winner-counts', rowCount);
  const tournamentDeclarations =
    countDeclarations +
    PARETO_SCORE_TOURNAMENT_DECLARATIONS +
    `\nconst SCORE_TILE_COUNT: u32 = ${scoreTileCount}u;
const WEIGHT_VECTOR_COUNT: u32 = ${weightVectorCount}u;`;
  nodes.push(
    kernel('score-weight-vectors', {
      invocationCount: scoreCount,
      bindings: [parameters, orderedObjectives, validity, write('scores', scores)],
      declarations: countDeclarations + PARETO_EXACT_SCORE_DECLARATIONS,
      body: PARETO_EXACT_SCORE_BODY
    }),
    kernel('find-weight-tile-winners', {
      invocationCount: scoreTileCount * weightVectorCount * PARETO_WORKGROUP_SIZE,
      workgroupSize: PARETO_WORKGROUP_SIZE,
      guardIndex: false,
      bindings: [read('scores', scores), write('tileWinners', tileWinners)],
      declarations: tournamentDeclarations,
      body: `
if (workgroupIndex >= WEIGHT_VECTOR_COUNT * SCORE_TILE_COUNT) { return; }
let vector = workgroupIndex / SCORE_TILE_COUNT;
let row = (workgroupIndex % SCORE_TILE_COUNT) * SCORE_LANES + localInvocationIndex;
var candidate = MISSING;
if (row < ROW_COUNT && scores[getScoreStart(vector, row) + SCORE_WORD_COUNT - 1u] != 0u) {
  candidate = row;
}
winners[localInvocationIndex] = candidate;
${PARETO_SCORE_TOURNAMENT_BODY}
if (localInvocationIndex == 0u) { tileWinners[tileWinnersOffset + workgroupIndex] = winners[0]; }`
    }),
    kernel('find-best-rows', {
      invocationCount: weightVectorCount * PARETO_WORKGROUP_SIZE,
      workgroupSize: PARETO_WORKGROUP_SIZE,
      guardIndex: false,
      bindings: [
        read('scores', scores),
        read('tileWinners', tileWinners),
        write('bestRows', output.bestRows)
      ],
      declarations: tournamentDeclarations,
      body: `
if (workgroupIndex >= WEIGHT_VECTOR_COUNT) { return; }
let vector = workgroupIndex;
var candidate = MISSING;
if (localInvocationIndex < SCORE_TILE_COUNT) {
  candidate = tileWinners[tileWinnersOffset + vector * SCORE_TILE_COUNT + localInvocationIndex];
}
winners[localInvocationIndex] = candidate;
${PARETO_SCORE_TOURNAMENT_BODY}
if (localInvocationIndex == 0u) { bestRows[bestRowsOffset + vector] = winners[0]; }`
    }),
    clear('initialize-winner-counts', winCounts, 0),
    kernel('count-wins', {
      invocationCount: weightVectorCount,
      bindings: [read('bestRows', output.bestRows), write('winCounts', winCounts, 'atomic<u32>')],
      declarations: countDeclarations,
      body: `
let bestRow = bestRows[bestRowsOffset + index];
if (bestRow != MISSING) { atomicAdd(&winCounts[winCountsOffset + bestRow], 1u); }`
    }),
    kernel('publish-fractions', {
      invocationCount: rowCount,
      bindings: [read('winCounts', winCounts), write('bestFraction', output.bestFraction, 'f32')],
      body: `bestFraction[bestFractionOffset + index] = f32(winCounts[winCountsOffset + index]) / f32(${weightVectorCount}u);`
    }),
    kernel('publish-status', {
      invocationCount: 1,
      bindings: [
        read('state', state),
        ...Object.entries(output.status).map(([name, view]) => write(name, view))
      ],
      declarations: countDeclarations + PARETO_STATE_WGSL,
      body: `
let remainingRows = state[stateOffset + UNRESOLVED_COUNT];
iterationCount[iterationCountOffset] = state[stateOffset + ITERATION_COUNT];
converged[convergedOffset] = u32(remainingRows == 0u);
iterationLimitReached[iterationLimitReachedOffset] = u32(remainingRows != 0u);
unresolvedCount[unresolvedCountOffset] = remainingRows;
invalidCount[invalidCountOffset] = ROW_COUNT - state[stateOffset + VALID_COUNT];`
    })
  );
  return nodes;
}
