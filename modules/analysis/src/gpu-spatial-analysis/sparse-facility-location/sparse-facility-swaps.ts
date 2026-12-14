// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLDispatchGate,
  createWGSLKernelNode
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {createFacilitySelectedCompaction} from '../location-allocation/facility-selected-compaction';
import {
  getSparseRowBindings,
  SPARSE_ROW_COST_WGSL
} from '../location-allocation/location-allocation-sparse';
import type {GPUSparseFacilityLocationProps} from './gpu-sparse-facility-location';
import type {SparseFacilityCoverage} from './sparse-facility-coverage';
import {
  createFacilityDemandReduction,
  getFacilityDemandTileCount
} from './sparse-facility-demand-reduction';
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

const EDGE_TILE_SIZE = 2048;

export function getFacilitySwapEdgeTileCount(demandCount: number, edgeCapacity: number): number {
  return Math.min(demandCount, edgeCapacity) > EDGE_TILE_SIZE
    ? Math.ceil(edgeCapacity / EDGE_TILE_SIZE)
    : 0;
}

export function createSparseFacilitySwapNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  context: {
    id: string;
    props: GPUSparseFacilityLocationProps;
    coverage: SparseFacilityCoverage<Parameters>;
    selected: GraphDataView<'uint32'>;
    swapState: GraphDataView<'uint32'>;
    maximumIterations: number;
  }
): GPUCommandNode<Parameters>[] {
  const {id, props, coverage, selected, swapState, maximumIterations} = context;
  const {allocationStatus, sparseCosts, usableDemandWeights, edgeFacilities} = coverage;
  const {offsets, demandRows, distances} = props.output.coverage;
  const facilityCount = props.candidatePositions.length;
  const demandCount = props.demandPositions.length;
  const openCount = props.maximumFacilityCount;
  const pairCount = openCount * facilityCount;
  const blockCounts = getFacilityWinnerBlockCounts(pairCount);
  const demandTileCount = getFacilityDemandTileCount(demandCount);
  const edgeTileCount = getFacilitySwapEdgeTileCount(demandCount, demandRows.length);
  const edgeTileWorkgroups = 2 * edgeTileCount * openCount;
  const unsigned = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const selectedList = unsigned('selected-list', openCount);
  const slotOfFacility = unsigned('slot-of-facility', facilityCount);
  const demandState = unsigned('demand-state', 3 * demandCount);
  const pairPartials = unsigned(
    'pair-partials',
    FACILITY_SCORE_WORD_COUNT * (openCount + edgeTileWorkgroups)
  );
  const reduceRemovals = createFacilityDemandReduction(
    graph,
    `${id}-removal`,
    demandCount,
    openCount
  );
  const reduceVerification = createFacilityDemandReduction(
    graph,
    `${id}-verification`,
    demandCount,
    1
  );
  const blockScores = blockCounts.map((count, level) =>
    unsigned(`swap-block-scores-${level}`, FACILITY_SWAP_RECORD_WORD_COUNT * count)
  );
  const winner = blockScores[blockScores.length - 1];
  const verifiedScore = unsigned('verified-score', FACILITY_SCORE_WORD_COUNT);
  const scoreDispatch = blockCounts.map(count => [count * WORKGROUP_SIZE, WORKGROUP_SIZE] as const);
  const [
    prepareSlot,
    removalTileSlot,
    removalSumSlot,
    verifyTileSlot,
    verifySumSlot,
    edgeTileSlot,
    firstWinnerSlot
  ] = [1, 2, 3, 4, 5, 6, 7] as const;
  const gate = createWGSLDispatchGate(graph, {
    id: `${id}-swap-dispatch`,
    operation: OPERATION,
    shapes: [
      [1],
      [demandCount],
      [openCount * demandTileCount * WORKGROUP_SIZE, WORKGROUP_SIZE],
      [openCount * WORKGROUP_SIZE, WORKGROUP_SIZE],
      [demandTileCount * WORKGROUP_SIZE, WORKGROUP_SIZE],
      [WORKGROUP_SIZE, WORKGROUP_SIZE],
      [Math.max(1, edgeTileWorkgroups) * WORKGROUP_SIZE, WORKGROUP_SIZE],
      ...scoreDispatch
    ]
  });
  const compact = createFacilitySelectedCompaction(graph, {
    id,
    facilityCount,
    slots: openCount,
    selected,
    status: allocationStatus,
    swapState,
    swapDispatch: gate.view,
    selectedList,
    slotOfFacility
  });
  const declarations = `const FACILITY_COUNT: u32 = ${facilityCount}u;
const OPEN_COUNT: u32 = ${openCount}u;
const PAIR_COUNT: u32 = ${pairCount}u;
const SCORE_WORDS: u32 = ${FACILITY_SCORE_WORD_COUNT}u;
const RECORD_WORDS: u32 = ${FACILITY_SWAP_RECORD_WORD_COUNT}u;`;
  const scoreWGSL = `${declarations}\n${getFacilityScoreWGSL(props.objective === 'p-median')}`;
  const demandBindings = [
    readBinding('demandState', demandState),
    readBinding('weights', usableDemandWeights)
  ];
  const getRemainingCost = `fn getRemainingCost(base: u32, removed: u32) -> f32 {
  return bitcast<f32>(select(demandState[base], demandState[base + 1u],
    demandState[base + 2u] == removed));
}`;
  const edgeBindings = [
    ...demandBindings,
    readBinding('offsets', offsets),
    readBinding('demandRows', demandRows),
    readBinding('distances', distances),
    readBinding('selected', selected)
  ];
  const edgeTileWGSL = `const EDGE_TILE_SIZE: u32 = ${EDGE_TILE_SIZE}u;
const EDGE_TILE_COUNT: u32 = ${edgeTileCount}u;
fn getEdgePartialBase(removal: u32, tile: u32, side: u32) -> u32 {
  return SCORE_WORDS * (OPEN_COUNT + 2u * (removal * EDGE_TILE_COUNT + tile) + side);
}`;
  const scoreEdgeWGSL = `${getRemainingCost}
fn accumulateSwapEdge(score: FacilityScore, edge: u32, removal: u32) -> FacilityScore {
  let demand = demandRows[demandRowsOffset + edge];
  let before = getRemainingCost(demandStateOffset + 3u * demand, removal);
  let after = bitcast<f32>(min(bitcast<u32>(before), bitcast<u32>(distances[distancesOffset + edge])));
  return accumulateFacilityChange(score, before, after, weights[weightsOffset + demand]);
}`;
  const reduceMoves = `selectFacilityMove(localInvocationIndex, proposal);
  if (localInvocationIndex == 0u && workgroupIndex < BLOCK_COUNT) {
    let choice = facilityMoves[0];
    let outputBase = RECORD_WORDS * workgroupIndex;
    storeFacilityMove(outputBase, choice.score);
    blockOutput[blockOutputOffset + outputBase + SCORE_WORDS] = choice.pair;
  }`;

  const nodes: GPUCommandNode<Parameters>[] = [
    createWGSLKernelNode(graph, {
      id: `${id}-arm-swaps`,
      operation: OPERATION,
      variant: 'arm-swaps',
      invocationCount: 1,
      bindings: [
        readBinding('allocationStatus', allocationStatus),
        writeBinding('swapState', swapState),
        gate.binding
      ],
      body: `swapState[swapStateOffset] = 0u;
  swapState[swapStateOffset + 1u] = 0u;
  if (${ALLOCATION_INVALID_WGSL}) {
    ${gate.disarmWGSL}
  } else {
    ${gate.armWGSL}
  }`
    })
  ];

  for (let iteration = 0; iteration < maximumIterations; iteration++) {
    const round = `${id}-swap-${iteration}`;
    nodes.push(
      ...compact(iteration),
      createWGSLKernelNode(graph, {
        id: `${round}-prepare-demand`,
        operation: OPERATION,
        variant: 'swap-prepare-demand',
        invocationCount: demandCount,
        ...gate.getGate(prepareSlot),
        bindings: [
          ...getSparseRowBindings(sparseCosts),
          readBinding('selectedList', selectedList),
          writeBinding('demandState', demandState)
        ],
        declarations: `${declarations}\n${REACHABLE_COST_WGSL}\n${SPARSE_ROW_COST_WGSL}`,
        body: `var first = UNREACHABLE_BITS;
  var second = UNREACHABLE_BITS;
  var slot = NONE;
  for (var openSlot = 0u; openSlot < OPEN_COUNT; openSlot++) {
    let facility = selectedList[selectedListOffset + openSlot];
    let distance = bitcast<u32>(getSparseRowCost(index, facility));
    if (distance < first) {
      second = first;
      first = distance;
      slot = openSlot;
    } else if (distance < second) {
      second = distance;
    }
  }
  let base = demandStateOffset + 3u * index;
  demandState[base] = first;
  demandState[base + 1u] = second;
  demandState[base + 2u] = slot;`
      }),
      ...reduceRemovals({
        id: `${round}-removal-scores`,
        bindings: demandBindings,
        output: pairPartials,
        declarations: scoreWGSL,
        dispatch: {tiles: gate.getGate(removalTileSlot), combine: gate.getGate(removalSumSlot)},
        body: `let base = demandStateOffset + 3u * demand;
    if (demandState[base + 2u] == scoreGroup) {
      score = accumulateFacilityChange(score, bitcast<f32>(demandState[base]),
        bitcast<f32>(demandState[base + 1u]), weights[weightsOffset + demand]);
    }`
      })
    );
    if (edgeTileCount > 0) {
      // A long row crosses a tile boundary, so each fixed edge tile contains at most two
      // long rows: the rows at its endpoints. Short rows need no partial-score storage.
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${round}-long-row-tiles`,
          operation: OPERATION,
          variant: 'swap-long-row-tiles',
          invocationCount: edgeTileWorkgroups * WORKGROUP_SIZE,
          workgroupSize: WORKGROUP_SIZE,
          guardIndex: false,
          ...gate.getGate(edgeTileSlot),
          bindings: [
            ...edgeBindings,
            readBinding('edgeFacilities', edgeFacilities),
            writeBinding('pairPartials', pairPartials)
          ],
          declarations: `${scoreWGSL}
${edgeTileWGSL}
${scoreEdgeWGSL}
${FACILITY_SCORE_SUM_TREE_WGSL}
${getStoreFacilityScoreWGSL('pairPartials', 'storeEdgePartial')}`,
          body: `let removal = workgroupIndex / (2u * EDGE_TILE_COUNT);
  let tile = (workgroupIndex / 2u) % EDGE_TILE_COUNT;
  let side = workgroupIndex % 2u;
  var activeTile = false;
  var score: FacilityScore;
  if (removal < OPEN_COUNT) {
    let first = tile * EDGE_TILE_SIZE;
    let last = min(first + EDGE_TILE_SIZE, ${demandRows.length}u) - 1u;
    let firstCandidate = edgeFacilities[edgeFacilitiesOffset + first];
    let candidate = edgeFacilities[edgeFacilitiesOffset + select(first, last, side != 0u)];
    if (candidate < FACILITY_COUNT && (side == 0u || firstCandidate != candidate) &&
        selected[selectedOffset + candidate] == 0u) {
      let begin = offsets[offsetsOffset + candidate];
      let end = offsets[offsetsOffset + candidate + 1u];
      activeTile = end - begin > EDGE_TILE_SIZE;
      if (activeTile) {
        let tileEnd = min(end, last + 1u);
        for (var edge = max(begin, first) + localInvocationIndex; edge < tileEnd; edge += WORKGROUP_SIZE) {
          score = accumulateSwapEdge(score, edge, removal);
        }
      }
    }
  }
  sumFacilityWorkgroup(localInvocationIndex, score);
  if (localInvocationIndex == 0u && activeTile) {
    storeEdgePartial(getEdgePartialBase(removal, tile, side), facilityPartials[0]);
  }`
        })
      );
    }
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${round}-score-pairs`,
        operation: OPERATION,
        variant: 'swap-score-pairs',
        invocationCount: scoreDispatch[0][0],
        workgroupSize: WORKGROUP_SIZE,
        guardIndex: false,
        ...gate.getGate(firstWinnerSlot),
        bindings: [
          ...edgeBindings,
          readBinding('pairPartials', pairPartials),
          writeBinding('blockOutput', blockScores[0])
        ],
        declarations: `${scoreWGSL}
${FACILITY_WINNER_TREE_WGSL}
const BLOCK_COUNT: u32 = ${blockCounts[0]}u;
${edgeTileWGSL}
${scoreEdgeWGSL}
${getLoadFacilityScoreWGSL('pairPartials', 'loadPairPartial')}
${getStoreFacilityScoreWGSL('blockOutput', 'storeFacilityMove')}`,
        // Sum the removal once per open slot. Then visit just the closed site's CSR row to
        // add its effect on the remaining selection, still as exact signed integer scores.
        body: `var proposal: FacilityMove;
  proposal.pair = NONE;
  if (index < PAIR_COUNT) {
    let removal = index / FACILITY_COUNT;
    let candidate = index % FACILITY_COUNT;
    if (selected[selectedOffset + candidate] == 0u) {
      var score = loadPairPartial(SCORE_WORDS * removal);
      let begin = offsets[offsetsOffset + candidate];
      let end = offsets[offsetsOffset + candidate + 1u];
      ${
        edgeTileCount > 0
          ? `if (end - begin > EDGE_TILE_SIZE) {
        let firstTile = begin / EDGE_TILE_SIZE;
        let lastTile = (end - 1u) / EDGE_TILE_SIZE;
        // A row that starts inside the first tile occupies its right endpoint. All later
        // tiles start inside this row and read the left partial.
        for (var tile = firstTile; tile <= lastTile; tile++) {
          let side = u32(tile == firstTile && begin % EDGE_TILE_SIZE != 0u);
          score = addFacilityScore(score, loadPairPartial(getEdgePartialBase(removal, tile, side)));
        }
      } else`
          : ''
      } {
        for (var edge = begin; edge < end; edge++) {
          score = accumulateSwapEdge(score, edge, removal);
        }
      }
      var zero: FacilityScore;
      if (compareFacilityScore(score, zero) > 0) { proposal = FacilityMove(score, index); }
    }
  }
  ${reduceMoves}`
      })
    );

    for (let level = 1; level < blockCounts.length; level++) {
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${round}-reduce-moves-${level}`,
          operation: OPERATION,
          variant: 'swap-reduce-moves',
          invocationCount: scoreDispatch[level][0],
          workgroupSize: WORKGROUP_SIZE,
          guardIndex: false,
          ...gate.getGate(firstWinnerSlot + level),
          bindings: [
            readBinding('blockInput', blockScores[level - 1]),
            writeBinding('blockOutput', blockScores[level])
          ],
          declarations: `${scoreWGSL}\n${FACILITY_WINNER_TREE_WGSL}
const INPUT_COUNT: u32 = ${blockCounts[level - 1]}u;
const BLOCK_COUNT: u32 = ${blockCounts[level]}u;
${getLoadFacilityScoreWGSL('blockInput', 'loadFacilityMove')}
${getStoreFacilityScoreWGSL('blockOutput', 'storeFacilityMove')}`,
          body: `var proposal: FacilityMove;
  proposal.pair = NONE;
  if (index < INPUT_COUNT) {
    let base = RECORD_WORDS * index;
    proposal = FacilityMove(loadFacilityMove(base), blockInput[blockInputOffset + base + SCORE_WORDS]);
  }
  ${reduceMoves}`
        })
      );
    }

    nodes.push(
      ...reduceVerification({
        id: `${round}-verify-changed-rows`,
        bindings: [
          ...demandBindings,
          ...getSparseRowBindings(sparseCosts),
          readBinding('winner', winner)
        ],
        output: verifiedScore,
        declarations: scoreWGSL,
        tileDeclarations: `${SPARSE_ROW_COST_WGSL}
${getRemainingCost}`,
        dispatch: {tiles: gate.getGate(verifyTileSlot), combine: gate.getGate(verifySumSlot)},
        // Compare incumbent and proposed assignments directly, without the pair partials.
        prepare: 'let pair = winner[winnerOffset + SCORE_WORDS];',
        body: `if (pair != NONE) {
      let removal = pair / FACILITY_COUNT;
      let candidate = pair % FACILITY_COUNT;
      let base = demandStateOffset + 3u * demand;
      let before = bitcast<f32>(demandState[base]);
      let remaining = bitcast<u32>(getRemainingCost(base, removal));
      let addition = bitcast<u32>(getSparseRowCost(demand, candidate));
      let after = bitcast<f32>(min(remaining, addition));
      score = accumulateFacilityChange(score, before, after, weights[weightsOffset + demand]);
    }`
      }),
      createWGSLKernelNode(graph, {
        id: `${round}-apply-verified-move`,
        operation: OPERATION,
        variant: 'swap-apply-verified-move',
        invocationCount: 1,
        bindings: [
          readBinding('winner', winner),
          readBinding('verified', verifiedScore),
          readBinding('selectedList', selectedList),
          writeBinding('selected', selected),
          writeBinding('swapState', swapState),
          gate.binding
        ],
        declarations: `${scoreWGSL}
${getLoadFacilityScoreWGSL('winner', 'loadWinningScore')}
${getLoadFacilityScoreWGSL('verified', 'loadVerifiedScore')}`,
        body: `if (swapState[swapStateOffset] != 0u || dispatch[dispatchOffset] == 0u) { return; }
  let pair = winner[winnerOffset + SCORE_WORDS];
  if (pair == NONE) {
    swapState[swapStateOffset] = 1u;
    ${gate.disarmWGSL}
    return;
  }
  let verified = loadVerifiedScore(0u);
  var zero: FacilityScore;
  if (compareFacilityScore(verified, zero) <= 0 ||
      compareFacilityScore(verified, loadWinningScore(0u)) != 0) {
    swapState[swapStateOffset] = 2u;
    ${gate.disarmWGSL}
    return;
  }
  let removal = selectedList[selectedListOffset + pair / FACILITY_COUNT];
  selected[selectedOffset + removal] = 0u;
  selected[selectedOffset + pair % FACILITY_COUNT] = 1u;
  swapState[swapStateOffset + 1u] += 1u;`
      })
    );
  }
  return nodes;
}
