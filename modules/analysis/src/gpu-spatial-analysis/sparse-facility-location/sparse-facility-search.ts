// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {createFillNode, createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUSparseFacilityLocationProps} from './gpu-sparse-facility-location';
import type {SparseFacilityCoverage} from './sparse-facility-coverage';
import {createFacilityDemandReduction} from './sparse-facility-demand-reduction';
import {FACILITY_SUM_PUBLICATION_WGSL} from './sparse-facility-exact-sum';
import {createSparseFacilityGreedyNodes} from './sparse-facility-greedy';
import {ALLOCATION_INVALID_WGSL, readBinding, writeBinding} from './sparse-facility-kernels';
import {SPARSE_FACILITY_LOCATION_OPERATION as OPERATION} from './sparse-facility-location-parameters';
import {
  FACILITY_SCORE_WORD_COUNT,
  getFacilityScoreWGSL,
  getLoadFacilityScoreWGSL,
  getStoreFacilityScoreWGSL
} from './sparse-facility-score';
import {createSparseFacilitySwapNodes} from './sparse-facility-swaps';

export function createSparseFacilitySearchNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  context: {
    id: string;
    props: GPUSparseFacilityLocationProps;
    coverage: SparseFacilityCoverage<Parameters>;
    maximumIterations: number;
    startCount: number;
  }
): GPUCommandNode<Parameters>[] {
  const {id, props, coverage, maximumIterations, startCount} = context;
  const {allocationStatus, edgeFacilities, usableDemandWeights} = coverage;
  const {output, maximumFacilityCount, objective} = props;
  const {demandRows, distances, status} = output.coverage;
  const facilityCount = props.candidatePositions.length;
  const demandCount = props.demandPositions.length;
  const edgeCapacity = demandRows.length;
  const pMedian = objective === 'p-median';
  const swapsPossible = maximumFacilityCount < facilityCount;
  const runSwaps = swapsPossible && maximumIterations > 0;

  const unsigned = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const selected = unsigned('start-selection', facilityCount);
  const nearest = unsigned('nearest', demandCount);
  const reduceStart = createFacilityDemandReduction(graph, `${id}-start-score`, demandCount, 1);
  const swapState = unsigned('swap-state', 2);
  const startScore = unsigned('start-score', FACILITY_SCORE_WORD_COUNT);
  const bestScore = unsigned('best-score', FACILITY_SCORE_WORD_COUNT);
  // [has winner, applied swaps, any unproven start, any exhausted start]
  const summary = unsigned('summary', 4);
  const replaceWinner = unsigned('replace-winner', 1);
  const clear = (nodeId: string, view: GraphDataView<'uint32'>, value: string) =>
    createFillNode(graph, {id: nodeId, operation: OPERATION, view, type: 'u32', value});
  const nodes: GPUCommandNode<Parameters>[] = [
    clear(`${id}-clear-summary`, summary, '0u'),
    clear(`${id}-clear-selected-facilities`, output.selectedFacilities, '0u')
  ];
  const readEdges = [
    readBinding('count', status.count),
    readBinding('edgeFacilities', edgeFacilities),
    readBinding('demandRows', demandRows),
    readBinding('distances', distances)
  ];
  const createNearestNodes = (nodeId: string, selection: GraphDataView<'uint32'>) => [
    clear(`${nodeId}-clear-nearest`, nearest, '0x7f800000u'),
    createWGSLKernelNode(graph, {
      id: `${nodeId}-nearest`,
      operation: OPERATION,
      variant: 'nearest-selected-cost',
      invocationCount: edgeCapacity,
      bindings: [
        ...readEdges,
        readBinding('selected', selection),
        writeBinding('nearest', nearest, true)
      ],
      body: `if (index >= count[countOffset]) { return; }
  let facility = edgeFacilities[edgeFacilitiesOffset + index];
  if (selected[selectedOffset + facility] != 0u) {
    let demand = demandRows[demandRowsOffset + index];
    atomicMin(&nearest[nearestOffset + demand], bitcast<u32>(distances[distancesOffset + index]));
  }`
    })
  ];

  const hasSwaps = runSwaps ? [readBinding('swapState', swapState)] : [];
  for (let start = 0; start < startCount; start++) {
    const startId = `${id}-start-${start}`;
    nodes.push(
      ...createSparseFacilityGreedyNodes(graph, {
        id: startId,
        props,
        coverage,
        start,
        startCount,
        selected,
        nearest
      })
    );
    if (runSwaps) {
      nodes.push(
        ...createSparseFacilitySwapNodes(graph, {
          id: startId,
          props,
          coverage,
          swapState,
          selected,
          maximumIterations
        })
      );
    }
    nodes.push(
      ...createNearestNodes(`${startId}-evaluation`, selected),
      ...reduceStart({
        id: `${startId}-exact-score`,
        bindings: [
          readBinding('nearest', nearest),
          readBinding('demandWeights', usableDemandWeights)
        ],
        output: startScore,
        declarations: getFacilityScoreWGSL(pMedian),
        body: `let distance = bitcast<f32>(nearest[nearestOffset + demand]);
    score = accumulateFacilityChange(score, getUnreachableCost(), distance, demandWeights[demandWeightsOffset + demand]);`
      }),
      createWGSLKernelNode(graph, {
        id: `${startId}-compare`,
        operation: OPERATION,
        variant: 'compare-start',
        invocationCount: 1,
        bindings: [
          readBinding('allocationStatus', allocationStatus),
          ...hasSwaps,
          writeBinding('summary', summary),
          writeBinding('replaceWinner', replaceWinner),
          readBinding('startScore', startScore),
          writeBinding('bestScore', bestScore)
        ],
        declarations: `${getFacilityScoreWGSL(pMedian)}
${getLoadFacilityScoreWGSL('startScore', 'loadStartScore')}
${getLoadFacilityScoreWGSL('bestScore', 'loadBestScore')}
${getStoreFacilityScoreWGSL('bestScore', 'storeBestScore')}`,
        body: `replaceWinner[replaceWinnerOffset] = 0u;
  if (${ALLOCATION_INVALID_WGSL}) { return; }
  let score = loadStartScore(0u);
  if (summary[summaryOffset] == 0u || compareFacilityScore(score, loadBestScore(0u)) > 0) {
    storeBestScore(0u, score);
    summary[summaryOffset] = 1u;
    replaceWinner[replaceWinnerOffset] = 1u;
  }
  summary[summaryOffset + 1u] += ${runSwaps ? 'swapState[swapStateOffset + 1u]' : '0u'};
  summary[summaryOffset + 2u] |= ${runSwaps ? 'select(0u, 1u, swapState[swapStateOffset] != 1u)' : swapsPossible ? '1u' : '0u'};
  summary[summaryOffset + 3u] |= ${runSwaps ? 'select(0u, 1u, swapState[swapStateOffset] == 0u)' : swapsPossible ? '1u' : '0u'};`
      }),
      createWGSLKernelNode(graph, {
        id: `${startId}-save-winner`,
        operation: OPERATION,
        variant: 'save-winner',
        invocationCount: facilityCount,
        bindings: [
          readBinding('replaceWinner', replaceWinner),
          readBinding('selected', selected),
          writeBinding('selectedFacilities', output.selectedFacilities)
        ],
        body: `if (replaceWinner[replaceWinnerOffset] != 0u) {
    selectedFacilities[selectedFacilitiesOffset + index] = selected[selectedOffset + index];
  }`
      })
    );
  }

  nodes.push(
    ...createNearestNodes(`${id}-winning`, output.selectedFacilities),
    clear(`${id}-clear-assignment`, output.assignments, '0xffffffffu'),
    createWGSLKernelNode(graph, {
      id: `${id}-assign-demand`,
      operation: OPERATION,
      variant: 'assign-nearest-selected',
      invocationCount: edgeCapacity,
      bindings: [
        ...readEdges,
        readBinding('selected', output.selectedFacilities),
        readBinding('nearest', nearest),
        writeBinding('assignments', output.assignments, true)
      ],
      body: `if (index >= count[countOffset]) { return; }
  let facility = edgeFacilities[edgeFacilitiesOffset + index];
  let demand = demandRows[demandRowsOffset + index];
  let distance = bitcast<u32>(distances[distancesOffset + index]);
  if (selected[selectedOffset + facility] != 0u && distance == nearest[nearestOffset + demand]) {
    atomicMin(&assignments[assignmentsOffset + demand], facility);
  }`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-costs`,
      operation: OPERATION,
      variant: 'publish-assigned-costs',
      invocationCount: demandCount,
      bindings: [
        readBinding('nearest', nearest),
        writeBinding('assignedCosts', output.assignedCosts)
      ],
      body: 'assignedCosts[assignedCostsOffset + index] = bitcast<f32>(nearest[nearestOffset + index]);'
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-objective`,
      operation: OPERATION,
      variant: 'publish-objective',
      // Publication reads only the winning reach and cost accumulators after parallel reduction.
      // contract-allow: single-invocation FACILITY_SUM_WORD_COUNT = 14 bounds each load, negation and rounding pass.
      invocationCount: 1,
      bindings: [
        readBinding('summary', summary),
        readBinding('bestScore', bestScore),
        writeBinding('objective', output.objective),
        writeBinding('coveredWeight', output.coveredWeight)
      ],
      declarations: `${GET_NAN_WGSL}
${getFacilityScoreWGSL(pMedian)}
${FACILITY_SUM_PUBLICATION_WGSL}
${getLoadFacilityScoreWGSL('bestScore', 'loadBestScore')}`,
      body: `var reach = getNaN();
  var value = getNaN();
  if (summary[summaryOffset] != 0u) {
    ${pMedian ? 'var zero: FacilitySum;' : ''}
    let score = loadBestScore(0u);
    reach = bitcast<f32>(roundFacilityMagnitude(score.reach));
    value = ${pMedian ? 'bitcast<f32>(roundFacilityMagnitude(subtractFacilitySum(zero, score.cost)))' : 'reach'};
  }
  objective[objectiveOffset] = value;
  coveredWeight[coveredWeightOffset] = reach;`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-search-status`,
      operation: OPERATION,
      variant: 'publish-search-status',
      invocationCount: 1,
      bindings: [
        readBinding('summary', summary),
        writeBinding('complete', output.status.complete),
        writeBinding('approximation', output.status.approximation),
        writeBinding('iterationCount', output.status.iterationCount),
        writeBinding('converged', output.status.converged),
        writeBinding('iterationLimitReached', output.status.iterationLimitReached)
      ],
      body: `let completeSolution = summary[summaryOffset];
  let unproven = summary[summaryOffset + 2u];
  complete[completeOffset] = completeSolution;
  approximation[approximationOffset] = completeSolution;
  iterationCount[iterationCountOffset] = summary[summaryOffset + 1u];
  converged[convergedOffset] = select(0u, completeSolution, unproven == 0u);
  iterationLimitReached[iterationLimitReachedOffset] = completeSolution & summary[summaryOffset + 3u];`
    })
  );
  return nodes;
}
