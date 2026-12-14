// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createFillNode, createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getSparseRowBindings,
  SPARSE_ROW_COST_WGSL
} from '../location-allocation/location-allocation-sparse';
import type {GPUSparseFacilityLocationProps} from './gpu-sparse-facility-location';
import type {SparseFacilityCoverage} from './sparse-facility-coverage';
import {
  ALLOCATION_INVALID_WGSL,
  REACHABLE_COST_WGSL,
  readBinding,
  writeBinding
} from './sparse-facility-kernels';
import {
  SPARSE_FACILITY_LOCATION_OPERATION as OPERATION,
  SPARSE_FACILITY_WORKGROUP_SIZE as WORKGROUP_SIZE
} from './sparse-facility-location-parameters';
import {
  FACILITY_SCORE_SUM_TREE_WGSL,
  FACILITY_SCORE_WORD_COUNT,
  FACILITY_SWAP_RECORD_WORD_COUNT,
  FACILITY_WINNER_TREE_WGSL,
  getFacilityScoreWGSL,
  getFacilityWinnerBlockCounts,
  getLoadFacilityScoreWGSL,
  getStoreFacilityScoreWGSL
} from './sparse-facility-score';

export function createSparseFacilityGreedyNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  context: {
    id: string;
    props: GPUSparseFacilityLocationProps;
    coverage: SparseFacilityCoverage<Parameters>;
    start: number;
    startCount: number;
    selected: GraphDataView<'uint32'>;
    nearest: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters>[] {
  const {id, props, coverage, start, startCount, selected, nearest} = context;
  const {allocationStatus, sparseCosts} = coverage;
  const {offsets, demandRows, distances, weights} = props.output.coverage;
  const facilityCount = props.candidatePositions.length;
  const demandCount = props.demandPositions.length;
  const scoreWGSL = `${getFacilityScoreWGSL(props.objective === 'p-median')}
const SCORE_WORDS: u32 = ${FACILITY_SCORE_WORD_COUNT}u;
const RECORD_WORDS: u32 = ${FACILITY_SWAP_RECORD_WORD_COUNT}u;`;
  const scoreLengths = [facilityCount, ...getFacilityWinnerBlockCounts(facilityCount)];
  const scoreViews = scoreLengths.map((length, level) =>
    createTransientView(
      graph,
      `${id}-greedy-scores-${level}`,
      'uint32',
      FACILITY_SWAP_RECORD_WORD_COUNT * length
    )
  );
  const winner = scoreViews[scoreViews.length - 1];
  const chosen = createTransientView(graph, `${id}-chosen`, 'uint32', 1);
  const nodes: GPUCommandNode<Parameters>[] = [
    createFillNode(graph, {
      id: `${id}-clear-selection`,
      operation: OPERATION,
      view: selected,
      type: 'u32',
      value: '0u'
    }),
    createFillNode(graph, {
      id: `${id}-clear-nearest`,
      operation: OPERATION,
      view: nearest,
      type: 'u32',
      value: '0x7f800000u'
    })
  ];

  for (let step = 0; step < props.maximumFacilityCount; step++) {
    const stepId = `${id}-greedy-${step}`;
    const forced = step === 0 && start > 0;
    if (forced) {
      // Stratify the seed-rotated candidate order. Every nonbaseline start forces one first
      // facility and greedily fills the rest against the original, unchanged objective.
      const rotation = Math.floor(((start - 1) * facilityCount) / (startCount - 1));
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${stepId}-force-first`,
          operation: OPERATION,
          variant: 'force-first',
          invocationCount: 1,
          bindings: [
            readBinding('seed', props.seed!),
            readBinding('allocationStatus', allocationStatus),
            writeBinding('chosen', chosen),
            writeBinding('selected', selected)
          ],
          declarations: REACHABLE_COST_WGSL,
          body: `chosen[chosenOffset] = NONE;
  if (${ALLOCATION_INVALID_WGSL}) { return; }
  let facility = (seed[seedOffset] % ${facilityCount}u + ${rotation}u) % ${facilityCount}u;
  selected[selectedOffset + facility] = 1u;
  chosen[chosenOffset] = facility;`
        })
      );
    } else {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${stepId}-score-candidates`,
          operation: OPERATION,
          variant: 'greedy-score-candidates',
          invocationCount: facilityCount * WORKGROUP_SIZE,
          workgroupSize: WORKGROUP_SIZE,
          guardIndex: false,
          bindings: [
            readBinding('offsets', offsets),
            readBinding('demandRows', demandRows),
            readBinding('distances', distances),
            readBinding('weights', weights),
            readBinding('nearest', nearest),
            readBinding('selected', selected),
            readBinding('allocationStatus', allocationStatus),
            writeBinding('scores', scoreViews[0])
          ],
          declarations: `${scoreWGSL}
${FACILITY_SCORE_SUM_TREE_WGSL}
${getStoreFacilityScoreWGSL('scores', 'storeGreedyScore')}`,
          body: `let candidate = workgroupIndex;
  var score: FacilityScore;
  var choice = NONE;
  if (candidate < ${facilityCount}u && selected[selectedOffset + candidate] == 0u &&
      !(${ALLOCATION_INVALID_WGSL})) {
    choice = candidate;
    let begin = offsets[offsetsOffset + candidate];
    let end = offsets[offsetsOffset + candidate + 1u];
    for (var edge = begin + localInvocationIndex; edge < end; edge += WORKGROUP_SIZE) {
      let demand = demandRows[demandRowsOffset + edge];
      let before = nearest[nearestOffset + demand];
      let after = min(before, bitcast<u32>(distances[distancesOffset + edge]));
      score = accumulateFacilityChange(score, bitcast<f32>(before), bitcast<f32>(after),
        weights[weightsOffset + edge]);
    }
  }
  sumFacilityWorkgroup(localInvocationIndex, score);
  if (localInvocationIndex == 0u && candidate < ${facilityCount}u) {
    let base = RECORD_WORDS * candidate;
    storeGreedyScore(base, facilityPartials[0]);
    scores[scoresOffset + base + SCORE_WORDS] = choice;
  }`
        })
      );
      for (let level = 1; level < scoreViews.length; level++) {
        nodes.push(
          createWGSLKernelNode(graph, {
            id: `${stepId}-reduce-candidates-${level}`,
            operation: OPERATION,
            variant: 'greedy-reduce-candidates',
            invocationCount: scoreLengths[level] * WORKGROUP_SIZE,
            workgroupSize: WORKGROUP_SIZE,
            guardIndex: false,
            bindings: [
              readBinding('inputScores', scoreViews[level - 1]),
              writeBinding('scores', scoreViews[level])
            ],
            declarations: `${scoreWGSL}
${FACILITY_WINNER_TREE_WGSL}
${getLoadFacilityScoreWGSL('inputScores', 'loadGreedyScore')}
${getStoreFacilityScoreWGSL('scores', 'storeGreedyScore')}`,
            body: `var proposal: FacilityMove;
  proposal.pair = NONE;
  if (index < ${scoreLengths[level - 1]}u) {
    let base = RECORD_WORDS * index;
    proposal = FacilityMove(loadGreedyScore(base), inputScores[inputScoresOffset + base + SCORE_WORDS]);
  }
  selectFacilityMove(localInvocationIndex, proposal);
  if (localInvocationIndex == 0u && workgroupIndex < ${scoreLengths[level]}u) {
    let base = RECORD_WORDS * workgroupIndex;
    let best = facilityMoves[0];
    storeGreedyScore(base, best.score);
    scores[scoresOffset + base + SCORE_WORDS] = best.pair;
  }`
          })
        );
      }
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${stepId}-select`,
          operation: OPERATION,
          variant: 'greedy-select',
          invocationCount: 1,
          bindings: [
            readBinding('winner', winner),
            writeBinding('chosen', chosen),
            writeBinding('selected', selected)
          ],
          declarations: REACHABLE_COST_WGSL,
          body: `let facility = winner[winnerOffset + ${FACILITY_SCORE_WORD_COUNT}u];
  chosen[chosenOffset] = facility;
  if (facility != NONE) { selected[selectedOffset + facility] = 1u; }`
        })
      );
    }
    // The final round needs no nearest-cost update; swap prepare independently reads the CSR.
    if (step + 1 < props.maximumFacilityCount) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${stepId}-update-nearest`,
          operation: OPERATION,
          variant: 'greedy-update-nearest',
          invocationCount: demandCount,
          bindings: [
            ...getSparseRowBindings(sparseCosts),
            readBinding('chosen', chosen),
            writeBinding('nearest', nearest)
          ],
          declarations: `${REACHABLE_COST_WGSL}\n${SPARSE_ROW_COST_WGSL}`,
          body: `let facility = chosen[chosenOffset];
  if (facility == NONE) { return; }
  let cost = bitcast<u32>(getSparseRowCost(index, facility));
  nearest[nearestOffset + index] = min(nearest[nearestOffset + index], cost);`
        })
      );
    }
  }
  return nodes;
}
