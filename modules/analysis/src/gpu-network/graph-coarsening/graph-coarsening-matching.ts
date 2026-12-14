// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUScan} from '@luma.gl/graph/gpu-primitives';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getWGSLKernelBinding,
  type WGSLDispatchGate
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {gateNetworkLouvainPrimitive} from '../network-optimization/network-louvain-dispatch';
import {
  CAN_MATCH_WGSL,
  COARSENING_CHOICE_WGSL,
  COARSENING_CONTRACTION_PREDICATE,
  COARSENING_ROUND_PREDICATE,
  COARSENING_STAGE_WGSL,
  COARSENING_STATE_WGSL,
  type AddCoarseningKernel,
  type CoarseningRoundInput
} from './graph-coarsening-kernels';
import {
  GPU_GRAPH_COARSENING_MAXIMUM_ROW_SLOT_COUNT,
  type GPUGraphCoarseningLevel
} from './graph-coarsening-parameters';

export type CoarseningMatchScratch = {
  state: GraphDataView<'uint32'>;
  stage: GraphDataView<'uint32'>;
  /** Two words per node: strength and tie-broken neighbor. */
  choices: GraphDataView<'uint32'>;
  /** Previous-level matched peer or missing. */
  partners: GraphDataView<'uint32'>;
  edgeSources: GraphDataView<'uint32'>;
  edgeStrengths: GraphDataView<'uint32'>;
  pairFlags: GraphDataView<'uint32'>;
  pairRanks: GraphDataView<'uint32'>;
  nodeMask: GraphDataView<'uint32'>;
};

const bind = getWGSLKernelBinding;

function addGatedPairScan<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  id: string,
  scratch: CoarseningMatchScratch,
  predicate: string
): void {
  const rankNodes = new GPUScan({
    id,
    input: scratch.pairFlags,
    output: scratch.pairRanks
  }).getCommandNodes(graph);
  for (const command of rankNodes) {
    validateRequirement(id, command.type === 'compute', 'pair ranking must declare compute nodes');
    nodes.push(gateNetworkLouvainPrimitive(command, scratch.stage, predicate));
  }
}

/** Repeat proposals over unmatched vertices, then rank the accumulated followers for CSR labels. */
export function addCoarseningMatchingNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  addKernel: AddCoarseningKernel<Parameters>,
  id: string,
  source: CoarseningRoundInput,
  output: GPUGraphCoarseningLevel,
  scratch: CoarseningMatchScratch,
  matchingGate: WGSLDispatchGate<Parameters>,
  contractionGate: WGSLDispatchGate<Parameters>,
  maximumMatchingIterations: number
): void {
  const {state, stage, partners, edgeSources, edgeStrengths, pairFlags, pairRanks, nodeMask} =
    scratch;
  const {offsets, neighbors, weights} = source.topology;
  const nodeCapacity = pairFlags.length;
  const slotCapacity = edgeSources.length;
  const rowLimit = `${GPU_GRAPH_COARSENING_MAXIMUM_ROW_SLOT_COUNT}u`;
  addKernel({
    id: 'arm-row-check',
    bindings: [bind('state', state), bind('stage', stage, 'read_write'), matchingGate.binding],
    invocationCount: 1,
    declarations: COARSENING_STATE_WGSL + COARSENING_STAGE_WGSL + CAN_MATCH_WGSL,
    body: `stage[stageOffset + ROW_LIMIT_EXCEEDED] = 0u;
  ${matchingGate.armWGSL}
  if (!canMatch()) { ${matchingGate.disarmWGSL} }`
  });
  addKernel({
    id: 'check-source-row-capacity',
    bindings: [bind('state', state), bind('offsets', offsets), bind('stage', stage, 'atomic')],
    invocationCount: nodeCapacity,
    ...matchingGate.getGate(0),
    declarations: COARSENING_STATE_WGSL + COARSENING_STAGE_WGSL,
    body: `if (index >= state[stateOffset + LIVE_NODE_COUNT]) { return; }
  let slots = offsets[offsetsOffset + index + 1u] - offsets[offsetsOffset + index];
  if (slots > ${rowLimit}) { atomicOr(&stage[stageOffset + ROW_LIMIT_EXCEEDED], 1u); }`
  });
  addKernel({
    id: 'begin-matching',
    bindings: [
      bind('state', state, 'read_write'),
      bind('stage', stage, 'read_write'),
      matchingGate.binding
    ],
    invocationCount: 1,
    declarations: COARSENING_STATE_WGSL + COARSENING_STAGE_WGSL + CAN_MATCH_WGSL,
    body: `let requested = canMatch();
  let exceedsRowLimit = stage[stageOffset + ROW_LIMIT_EXCEEDED] != 0u;
  let enabled = requested && !exceedsRowLimit;
  if (requested && exceedsRowLimit) { state[stateOffset + CANDIDATE_OVERFLOW] = 1u; }
  let liveNodes = state[stateOffset + LIVE_NODE_COUNT];
  stage[stageOffset + PREVIOUS_COUNT] = select(0u, liveNodes, enabled);
  stage[stageOffset + ACCEPTED_PAIR_COUNT] = 0u;
  stage[stageOffset + PAIR_LIMIT] = select(0u, liveNodes - state[stateOffset + TARGET_NODE_COUNT], enabled);
  stage[stageOffset + MATCH_ROUND_ENABLED] = select(0u, 1u, enabled);
  stage[stageOffset + ROUND_ACCEPTED_COUNT] = 0u;
  stage[stageOffset + HAS_UNMATCHED_PAIR] = 0u;
  if (enabled) {
    state[stateOffset + ITERATION_COUNT] += 1u;
    ${matchingGate.armWGSL}
  } else {
    ${matchingGate.disarmWGSL}
  }`
  });
  addKernel({
    id: 'clear-partners',
    bindings: [bind('partners', partners, 'read_write')],
    invocationCount: nodeCapacity,
    ...matchingGate.getGate(0),
    declarations: COARSENING_CHOICE_WGSL,
    body: 'partners[partnersOffset + index] = MISSING;'
  });

  // Input CSR rows can be unsorted and contain parallel arcs. Quotient rows are sorted and
  // unique, so later levels can use a binary search for the sole possible reverse arc.
  const reverseLookup = source.edgeMinimum
    ? `let reverseSlot = lowerBoundNeighbors(reverseStart, reverseEnd, row);
    if (reverseSlot < reverseEnd && neighbors[neighborsOffset + reverseSlot] == row) {
      priority = max(forwardWeight, bitcast<u32>(weights[weightsOffset + reverseSlot]) & 0x7fffffffu);
    }`
    : `let boundedEnd = min(reverseEnd, reverseStart + ${rowLimit});
    for (var reverseSlot = reverseStart; reverseSlot < boundedEnd; reverseSlot++) {
      if (neighbors[neighborsOffset + reverseSlot] == row) {
        let reverseWeight = bitcast<u32>(weights[weightsOffset + reverseSlot]) & 0x7fffffffu;
        if (priority == MISSING) { priority = forwardWeight; }
        priority = max(priority, reverseWeight);
      }
    }`;
  // Keep the missing sentinel distinct from the valid zero-weight priority.
  addKernel({
    id: 'edge-owners-and-reciprocal-priorities',
    bindings: [
      bind('stage', stage),
      bind('offsets', offsets),
      bind('neighbors', neighbors),
      bind('weights', weights),
      bind('edgeSources', edgeSources, 'read_write'),
      bind('edgeStrengths', edgeStrengths, 'read_write')
    ],
    invocationCount: slotCapacity,
    ...matchingGate.getGate(1),
    declarations:
      COARSENING_STAGE_WGSL +
      COARSENING_CHOICE_WGSL +
      getBinarySearchWGSL('offsets') +
      (source.edgeMinimum ? getBinarySearchWGSL('neighbors') : ''),
    body: `let liveNodes = stage[stageOffset + PREVIOUS_COUNT];
  var owner = MISSING;
  var priority = MISSING;
  if (index < offsets[offsetsOffset + liveNodes]) {
    let row = upperBoundOffsets(0u, liveNodes + 1u, index) - 1u;
    let destination = neighbors[neighborsOffset + index];
    if (destination < liveNodes && destination != row) {
      owner = row;
      let forwardWeight = bitcast<u32>(weights[weightsOffset + index]) & 0x7fffffffu;
      let reverseStart = offsets[offsetsOffset + destination];
      let reverseEnd = offsets[offsetsOffset + destination + 1u];
      ${reverseLookup}
    }
  }
  edgeSources[edgeSourcesOffset + index] = owner;
  edgeStrengths[edgeStrengthsOffset + index] = priority;`
  });

  for (let index = 0; index < maximumMatchingIterations; index++) {
    const prefix = `round-${index}`;
    addMatchingRound(
      graph,
      nodes,
      settings => addKernel({...settings, id: `${prefix}-${settings.id}`}),
      `${id}-${prefix}`,
      neighbors,
      scratch,
      matchingGate
    );
  }
  // When the last budgeted round made progress, check maximality against the final matching.
  // The highest-ranked remaining reciprocal edge always produces at least one mutual proposal.
  addKernel({
    id: 'check-maximality',
    bindings: [
      bind('stage', stage, 'atomic'),
      bind('neighbors', neighbors),
      bind('partners', partners),
      bind('edgeSources', edgeSources),
      bind('edgeStrengths', edgeStrengths)
    ],
    invocationCount: slotCapacity,
    ...matchingGate.getGate(1),
    declarations: COARSENING_STAGE_WGSL + COARSENING_CHOICE_WGSL,
    body: `let priority = edgeStrengths[edgeStrengthsOffset + index];
  if (priority == MISSING) { return; }
  let sourceNode = edgeSources[edgeSourcesOffset + index];
  let destination = neighbors[neighborsOffset + index];
  if (partners[partnersOffset + sourceNode] == MISSING &&
      partners[partnersOffset + destination] == MISSING) {
    atomicOr(&stage[stageOffset + HAS_UNMATCHED_PAIR], 1u);
  }`
  });
  addKernel({
    id: 'finish-matching',
    bindings: [
      bind('state', state, 'read_write'),
      bind('stage', stage, 'read_write'),
      bind('nodeCountOut', output.nodeCount, 'read_write'),
      contractionGate.binding
    ],
    invocationCount: 1,
    declarations: COARSENING_STATE_WGSL + COARSENING_STAGE_WGSL,
    body: `let liveNodes = stage[stageOffset + PREVIOUS_COUNT];
  var accepted = stage[stageOffset + ACCEPTED_PAIR_COUNT];
  if (liveNodes > 0u) {
    if (stage[stageOffset + HAS_UNMATCHED_PAIR] != 0u) {
      state[stateOffset + MATCHING_LIMIT_REACHED] = 1u;
      accepted = 0u;
    } else if (accepted == 0u) {
      state[stateOffset + STALLED] = 1u;
    } else {
      state[stateOffset + LIVE_NODE_COUNT] = liveNodes - accepted;
      state[stateOffset + LEVEL_COUNT] += 1u;
    }
  }
  stage[stageOffset + ACCEPTED_PAIR_COUNT] = accepted;
  nodeCountOut[nodeCountOutOffset] = select(0u, liveNodes - accepted, accepted != 0u);
  ${contractionGate.armWGSL}
  if (accepted == 0u) { ${contractionGate.disarmWGSL} }`
  });
  addKernel({
    id: 'final-follower-flags',
    bindings: [bind('partners', partners), bind('pairFlags', pairFlags, 'read_write')],
    invocationCount: nodeCapacity,
    ...contractionGate.getGate(0),
    body: 'pairFlags[pairFlagsOffset + index] = select(0u, 1u, partners[partnersOffset + index] < index);'
  });
  addGatedPairScan(
    graph,
    nodes,
    `${id}-rank-final-followers`,
    scratch,
    COARSENING_CONTRACTION_PREDICATE
  );
  addKernel({
    id: 'dense-labels',
    bindings: [
      bind('stage', stage),
      bind('partners', partners),
      bind('pairRanks', pairRanks),
      bind('nodeMask', nodeMask, 'read_write'),
      bind('mapping', output.fineToCoarse, 'read_write'),
      bind('liveMaskOut', output.nodeMask, 'read_write')
    ],
    invocationCount: nodeCapacity,
    ...contractionGate.getGate(0),
    declarations: COARSENING_STAGE_WGSL + COARSENING_CHOICE_WGSL,
    body: `let previousCount = stage[stageOffset + PREVIOUS_COUNT];
  var group = MISSING;
  if (index < previousCount) {
    let representative = min(index, partners[partnersOffset + index]);
    group = representative - pairRanks[pairRanksOffset + representative];
  }
  mapping[mappingOffset + index] = group;
  nodeMask[nodeMaskOffset + index] = select(0u, 1u, index < previousCount);
  let coarseCount = previousCount - stage[stageOffset + ACCEPTED_PAIR_COUNT];
  liveMaskOut[liveMaskOutOffset + index] = select(0u, 1u, index < coarseCount);`
  });
}

function addMatchingRound<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  nodes: GPUCommandNode<Parameters>[],
  addKernel: AddCoarseningKernel<Parameters>,
  id: string,
  neighbors: GraphDataView<'uint32'>,
  scratch: CoarseningMatchScratch,
  gate: WGSLDispatchGate<Parameters>
): void {
  const {stage, choices, partners, edgeSources, edgeStrengths, pairFlags, pairRanks} = scratch;
  const nodeCapacity = pairFlags.length;
  const slotCapacity = edgeSources.length;
  const readUnmatchedEdge = `let priority = edgeStrengths[edgeStrengthsOffset + index];
  if (priority == MISSING) { return; }
  let sourceNode = edgeSources[edgeSourcesOffset + index];
  let destination = neighbors[neighborsOffset + index];
  if (partners[partnersOffset + sourceNode] != MISSING ||
      partners[partnersOffset + destination] != MISSING) { return; }
  let choiceBase = choicesOffset + CHOICE_STRIDE * sourceNode;`;
  const edgeBindings = [
    bind('edgeSources', edgeSources),
    bind('edgeStrengths', edgeStrengths),
    bind('neighbors', neighbors),
    bind('partners', partners),
    bind('choices', choices, 'atomic')
  ];
  addKernel({
    id: 'initialize-proposals',
    bindings: [bind('choices', choices, 'read_write')],
    invocationCount: nodeCapacity,
    ...gate.getGate(0),
    declarations: COARSENING_CHOICE_WGSL,
    body: `let base = choicesOffset + CHOICE_STRIDE * index;
  choices[base + STRENGTH_WORD] = 0u;
  choices[base + NEIGHBOR_WORD] = MISSING;`
  });
  addKernel({
    id: 'proposal-strength',
    bindings: edgeBindings,
    invocationCount: slotCapacity,
    ...gate.getGate(1),
    declarations: COARSENING_CHOICE_WGSL,
    body: `${readUnmatchedEdge}
  atomicMax(&choices[choiceBase + STRENGTH_WORD], priority);`
  });
  addKernel({
    id: 'proposal-neighbor',
    bindings: edgeBindings,
    invocationCount: slotCapacity,
    ...gate.getGate(1),
    declarations: COARSENING_CHOICE_WGSL,
    body: `${readUnmatchedEdge}
  if (priority == atomicLoad(&choices[choiceBase + STRENGTH_WORD])) {
    atomicMin(&choices[choiceBase + NEIGHBOR_WORD], destination);
  }`
  });
  addKernel({
    id: 'pair-flags',
    bindings: [
      bind('stage', stage),
      bind('choices', choices),
      bind('pairFlags', pairFlags, 'read_write')
    ],
    invocationCount: nodeCapacity,
    ...gate.getGate(0),
    declarations: COARSENING_STAGE_WGSL + COARSENING_CHOICE_WGSL,
    body: `var paired = false;
  if (index < stage[stageOffset + PREVIOUS_COUNT]) {
    let peer = choices[choicesOffset + CHOICE_STRIDE * index + NEIGHBOR_WORD];
    if (peer < index) {
      paired = choices[choicesOffset + CHOICE_STRIDE * peer + NEIGHBOR_WORD] == index;
    }
  }
  pairFlags[pairFlagsOffset + index] = select(0u, 1u, paired);`
  });
  addGatedPairScan(graph, nodes, `${id}-rank-pairs`, scratch, COARSENING_ROUND_PREDICATE);
  addKernel({
    id: 'clip-pairs',
    bindings: [
      bind('stage', stage, 'read_write'),
      bind('pairFlags', pairFlags),
      bind('pairRanks', pairRanks)
    ],
    invocationCount: 1,
    ...gate.getGate(2),
    declarations: COARSENING_STAGE_WGSL,
    body: `let last = ${nodeCapacity - 1}u;
  let proposed = pairFlags[pairFlagsOffset + last] + pairRanks[pairRanksOffset + last];
  let accepted = min(proposed, stage[stageOffset + PAIR_LIMIT] - stage[stageOffset + ACCEPTED_PAIR_COUNT]);
  stage[stageOffset + ROUND_ACCEPTED_COUNT] = accepted;
  stage[stageOffset + ACCEPTED_PAIR_COUNT] += accepted;`
  });
  addKernel({
    id: 'write-pairs',
    bindings: [
      bind('stage', stage),
      bind('choices', choices),
      bind('pairRanks', pairRanks),
      bind('partners', partners, 'read_write')
    ],
    invocationCount: nodeCapacity,
    ...gate.getGate(0),
    declarations: COARSENING_STAGE_WGSL + COARSENING_CHOICE_WGSL,
    body: `let peer = choices[choicesOffset + CHOICE_STRIDE * index + NEIGHBOR_WORD];
  let accepted = stage[stageOffset + ROUND_ACCEPTED_COUNT];
  if (peer == MISSING || accepted == 0u) { return; }
  if (choices[choicesOffset + CHOICE_STRIDE * peer + NEIGHBOR_WORD] == index &&
      pairRanks[pairRanksOffset + max(index, peer)] < accepted) {
    partners[partnersOffset + index] = peer;
  }`
  });
  addKernel({
    id: 'advance-matching',
    bindings: [bind('stage', stage, 'read_write'), gate.binding],
    invocationCount: 1,
    declarations: COARSENING_STAGE_WGSL,
    body: `if (stage[stageOffset + MATCH_ROUND_ENABLED] != 0u &&
      (stage[stageOffset + ROUND_ACCEPTED_COUNT] == 0u ||
       stage[stageOffset + ACCEPTED_PAIR_COUNT] == stage[stageOffset + PAIR_LIMIT])) {
    stage[stageOffset + MATCH_ROUND_ENABLED] = 0u;
    ${gate.disarmWGSL}
  }`
  });
}
