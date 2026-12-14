// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUReduction, GPUSegmentedReduction} from '@luma.gl/graph/gpu-primitives';
import {
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import type {
  GPUScenarioEnsembleLayout,
  GPUScenarioEnsembleModelContext
} from '../../analysis-core/scenario-ensemble/index';
import {GPUNetworkCostMatrix} from '../network-accessibility/gpu-network-cost-matrix';
import {
  LINK_CLOSURE_REDUCTION_BLOCK_SIZE,
  LINK_CRITICALITY_OPERATION,
  MAXIMUM_LINK_CLOSURE_EDGE_COST,
  MAXIMUM_LINK_CLOSURE_PAIR_VALUE,
  type LinkClosureModelPlan
} from './link-criticality-parameters';

const bind = getWGSLKernelBinding;

/** @internal Classify CSR weight words before the router reads them as float32. */
export const LINK_CLOSURE_WEIGHT_PREPARATION_WGSL = /* wgsl */ `
  let closedEdge = candidateEdge[candidateEdgeOffset];
  if (index == EDGE_COUNT) {
    closureInvalidTerms[closureInvalidTermsOffset + index] = u32(closedEdge >= EDGE_COUNT);
    return;
  }
  let rawWeight = originalWeightWords[originalWeightWordsOffset + index];
  let magnitude = rawWeight & 0x7fffffffu;
  let weightWord = select(rawWeight, 0u, magnitude == 0u);
  let maximumWord = bitcast<u32>(MAXIMUM_EDGE_COST);
  let oversized = weightWord > maximumWord && weightWord < 0x7f800000u;
  closureInvalidTerms[closureInvalidTermsOffset + index] = u32(oversized);
  let impassable = weightWord > maximumWord;
  scenarioWeightWords[scenarioWeightWordsOffset + index] =
    select(weightWord, 0xbf800000u, impassable || index == closedEdge);`;

export function getLinkClosureModelNodes(
  {graph, parameters, shared, state, output}: GPUScenarioEnsembleModelContext,
  {id, nodeCount, edgeCount, originCount, maximumIterations, localIterations}: LinkClosureModelPlan
): readonly GPUCommandNode[] {
  const complete = output.validity;
  validateRequirement(id, complete !== undefined, 'output.status.complete must supply one word');

  // The scenario adapter owns these layouts. Recreate typed views over its rebindable handles.
  const typedView = <Format extends GPUScenarioEnsembleLayout['format']>(
    view: GraphDataView<GPUScenarioEnsembleLayout['format']>,
    format: Format
  ) => graph.createDataView(view.buffer, {format, length: view.length});
  const candidateEdge = typedView(parameters, 'uint32');
  const baselineCosts = typedView(shared['baselineCosts'], 'float32');
  const pairCount = baselineCosts.length;
  const scratchBytes = Math.max(pairCount, edgeCount + 1, 2 * originCount * nodeCount) * 4;
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'routing and OD scratch',
    scratchBytes,
    'reduce originCount, targetCount or topology size'
  );
  validateMaximumCount(
    id,
    'routing and OD scratch bytes',
    scratchBytes,
    graph.device.limits.maxBufferSize
  );

  const scratch = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createContributorTransientView(graph, `${id}-internal-${name}`, format, length);
  const weights = scratch('weights', 'float32', edgeCount);
  const closureInvalidTerms = scratch('closure-invalid-terms', 'uint32', edgeCount + 1);
  const closureInvalidCount = scratch('closure-invalid-count', 'uint32', 1);
  const scenarioCosts = typedView(state['costs'], 'float32');
  const converged = typedView(state['converged'], 'uint32');
  const demandTerms = scratch('demand-terms', 'float32', pairCount);
  const costTerms = scratch('cost-terms', 'float32', pairCount);
  const disconnectedTerms = scratch('disconnected-terms', 'uint32', pairCount);
  const invalidTerms = scratch('invalid-terms', 'uint32', pairCount);

  const prepareClosure = createWGSLKernelNode(graph, {
    id: `${id}-prepare-closure`,
    operation: LINK_CRITICALITY_OPERATION,
    invocationCount: edgeCount + 1,
    bindings: [
      bind('candidateEdge', candidateEdge),
      {...bind('originalWeightWords', shared['weights']), type: 'u32'},
      {...bind('scenarioWeightWords', weights, 'read_write'), type: 'u32'},
      bind('closureInvalidTerms', closureInvalidTerms, 'read_write')
    ],
    constants: {EDGE_COUNT: edgeCount, MAXIMUM_EDGE_COST: MAXIMUM_LINK_CLOSURE_EDGE_COST},
    declarations: 'override EDGE_COUNT: u32;\noverride MAXIMUM_EDGE_COST: f32;',
    body: LINK_CLOSURE_WEIGHT_PREPARATION_WGSL
  });
  const closureValidation = new GPUReduction({
    id: `${id}-internal-closure-validation`,
    input: closureInvalidTerms,
    output: closureInvalidCount,
    operation: 'sum'
  });
  const routing = new GPUNetworkCostMatrix({
    id: `${id}-routing`,
    topology: {
      offsets: typedView(shared['offsets'], 'uint32'),
      neighbors: typedView(shared['neighbors'], 'uint32'),
      weights
    },
    startNodes: typedView(shared['origins'], 'uint32'),
    targetNodes: typedView(shared['destinations'], 'uint32'),
    laneCount: originCount,
    maximumIterations,
    localIterations,
    output: {costs: scenarioCosts, status: {converged}}
  });
  const makeTerms = createWGSLKernelNode(graph, {
    id: `${id}-pair-terms`,
    operation: LINK_CRITICALITY_OPERATION,
    invocationCount: pairCount,
    bindings: [
      {...bind('baselineWords', baselineCosts), type: 'u32'},
      {...bind('scenarioWords', scenarioCosts), type: 'u32'},
      {...bind('demandWords', shared['demand']), type: 'u32'},
      bind('demandTerms', demandTerms, 'read_write'),
      bind('costTerms', costTerms, 'read_write'),
      bind('disconnectedTerms', disconnectedTerms, 'read_write'),
      bind('invalidTerms', invalidTerms, 'read_write')
    ],
    constants: {MAXIMUM_PAIR_VALUE: MAXIMUM_LINK_CLOSURE_PAIR_VALUE},
    declarations: /* wgsl */ `
override MAXIMUM_PAIR_VALUE: f32;
const INFINITY_WORD: u32 = 0x7f800000u;

fn normalizeZero(word: u32) -> u32 {
  return select(word, 0u, (word & 0x7fffffffu) == 0u);
}`,
    body: /* wgsl */ `
  let baselineWord = normalizeZero(baselineWords[baselineWordsOffset + index]);
  let scenarioWord = normalizeZero(scenarioWords[scenarioWordsOffset + index]);
  let demandWord = normalizeZero(demandWords[demandWordsOffset + index]);
  let maximumWord = bitcast<u32>(MAXIMUM_PAIR_VALUE);
  let baselineFinite = baselineWord <= maximumWord;
  let scenarioFinite = scenarioWord <= maximumWord;
  let validPair = (baselineFinite || baselineWord == INFINITY_WORD) &&
    (scenarioFinite || scenarioWord == INFINITY_WORD) && demandWord <= maximumWord;
  var demandDelta = 0.0;
  var costDelta = 0.0;
  var disconnected = 0u;
  if (validPair) {
    let demandValue = bitcast<f32>(demandWord);
    demandDelta = select(0.0, demandValue, scenarioFinite) - select(0.0, demandValue, baselineFinite);
    if (baselineFinite && scenarioFinite && baselineWord != scenarioWord) {
      costDelta = bitcast<f32>(scenarioWord) - bitcast<f32>(baselineWord);
    }
    disconnected = u32(baselineFinite && !scenarioFinite);
  }
  demandTerms[demandTermsOffset + index] = demandDelta;
  costTerms[costTermsOffset + index] = costDelta;
  disconnectedTerms[disconnectedTermsOffset + index] = disconnected;
  invalidTerms[invalidTermsOffset + index] = u32(!validPair);`
  });

  // Fixed segments keep the float addition order independent of dispatch order. Use one
  // workgroup per 256 pairs, followed by a single segment over at most 4096 partials.
  const blockSize = LINK_CLOSURE_REDUCTION_BLOCK_SIZE;
  const blockCount = Math.ceil(pairCount / blockSize);
  const blockOffsets = scratch('block-offsets', 'uint32', blockCount + 1);
  const totalOffsets = scratch('total-offsets', 'uint32', 2);
  const makeOffsets = createWGSLKernelNode(graph, {
    id: `${id}-reduction-offsets`,
    operation: LINK_CRITICALITY_OPERATION,
    invocationCount: blockCount + 1,
    bindings: [
      bind('blockOffsets', blockOffsets, 'read_write'),
      bind('totalOffsets', totalOffsets, 'read_write')
    ],
    constants: {BLOCK_SIZE: blockSize, BLOCK_COUNT: blockCount, PAIR_COUNT: pairCount},
    declarations:
      'override BLOCK_SIZE: u32;\noverride BLOCK_COUNT: u32;\noverride PAIR_COUNT: u32;',
    body: /* wgsl */ `
  blockOffsets[blockOffsetsOffset + index] = min(index * BLOCK_SIZE, PAIR_COUNT);
  if (index == 0u) {
    totalOffsets[totalOffsetsOffset] = 0u;
    totalOffsets[totalOffsetsOffset + 1u] = BLOCK_COUNT;
  }`
  });
  const reductionNodes: GPUCommandNode[] = [];
  const sumTerms = <Format extends 'float32' | 'uint32'>(
    name: string,
    terms: GraphDataView<Format>
  ) => {
    const partial = scratch(`${name}-partial`, terms.format, blockCount);
    const total = scratch(`${name}-total`, terms.format, 1);
    reductionNodes.push(
      ...new GPUSegmentedReduction({
        id: `${id}-internal-${name}-blocks`,
        input: terms,
        segmentOffsets: blockOffsets,
        output: partial,
        operation: 'sum'
      }).getCommandNodes(graph),
      ...new GPUSegmentedReduction({
        id: `${id}-internal-${name}-sum`,
        input: partial,
        segmentOffsets: totalOffsets,
        output: total,
        operation: 'sum'
      }).getCommandNodes(graph)
    );
    return total;
  };
  const demandTotal = sumTerms('demand', demandTerms);
  const costTotal = sumTerms('cost', costTerms);
  const disconnectedTotal = sumTerms('disconnected', disconnectedTerms);
  const invalidTotal = sumTerms('invalid', invalidTerms);

  const certify = createWGSLKernelNode(graph, {
    id: `${id}-certify`,
    operation: LINK_CRITICALITY_OPERATION,
    invocationCount: 1,
    bindings: [
      bind('baselineComplete', shared['baselineComplete']),
      bind('converged', converged),
      bind('closureInvalidCount', closureInvalidCount),
      bind('pairInvalidCount', invalidTotal),
      bind('complete', complete, 'read_write'),
      bind('inputIncomplete', state['inputIncomplete'], 'read_write'),
      bind('iterationLimitReached', state['iterationLimitReached'], 'read_write'),
      bind('invalidCount', state['invalidCount'], 'read_write')
    ],
    body: /* wgsl */ `
  let baselineCertified = baselineComplete[baselineCompleteOffset] == 1u;
  let scenarioConverged = converged[convergedOffset] == 1u;
  let invalidRows = pairInvalidCount[pairInvalidCountOffset] + closureInvalidCount[closureInvalidCountOffset];
  invalidCount[invalidCountOffset] = invalidRows;
  inputIncomplete[inputIncompleteOffset] = u32(!baselineCertified);
  iterationLimitReached[iterationLimitReachedOffset] = u32(!scenarioConverged);
  complete[completeOffset] = u32(baselineCertified && scenarioConverged && invalidRows == 0u);`
  });
  const publish = createWGSLKernelNode(graph, {
    id: `${id}-publish`,
    operation: LINK_CRITICALITY_OPERATION,
    invocationCount: 1,
    bindings: [
      bind('complete', complete),
      bind('demandTotal', demandTotal),
      bind('costTotal', costTotal),
      bind('disconnectedTotal', disconnectedTotal),
      bind('reachableDemandDelta', state['reachableDemandDelta'], 'read_write'),
      bind('finiteCostDelta', output.values, 'read_write'),
      bind('newlyDisconnectedPairs', state['newlyDisconnectedPairs'], 'read_write')
    ],
    declarations: GET_NAN_WGSL,
    body: /* wgsl */ `
  let certified = complete[completeOffset] == 1u;
  reachableDemandDelta[reachableDemandDeltaOffset] = select(getNaN(), demandTotal[demandTotalOffset], certified);
  finiteCostDelta[finiteCostDeltaOffset] = select(getNaN(), costTotal[costTotalOffset], certified);
  newlyDisconnectedPairs[newlyDisconnectedPairsOffset] = select(0u, disconnectedTotal[disconnectedTotalOffset], certified);`
  });
  return [
    prepareClosure,
    ...closureValidation.getCommandNodes(graph),
    ...routing.getCommandNodes(graph),
    makeTerms,
    makeOffsets,
    ...reductionNodes,
    certify,
    publish
  ];
}
