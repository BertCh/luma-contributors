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
  validateGPUStorageBindingByteLength,
  validateMaximumCount
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createFillNode,
  createPublishNode,
  createWGSLDispatchGate,
  createWGSLKernelNode,
  getAutomaticWGSLKernelWorkgroupSize,
  getWGSLFloatLiteral,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUViewshedCoveragePlacementProps} from './gpu-viewshed-coverage-placement';
import {
  COVERAGE_SCORE_WORKGROUP_SIZE,
  COVERAGE_WEIGHT_LIMB_COUNT,
  GPU_VIEWSHED_COVERAGE_MAXIMUM_COST,
  GPU_VIEWSHED_COVERAGE_MAXIMUM_WEIGHT,
  GPU_VIEWSHED_COVERAGE_MINIMUM_POSITIVE_WEIGHT
} from './coverage-placement-parameters';
import {
  COMPARE_COST_WEIGHTED_COVERAGE_WGSL,
  COMPARE_COVERAGE_WEIGHTS_WGSL,
  COVERAGE_WEIGHT_TREE_WGSL,
  COVERAGE_WEIGHT_WGSL,
  LOAD_COVERAGE_WEIGHT_WGSL,
  REDUCE_COVERAGE_WEIGHTS_WGSL,
  ROUND_COVERAGE_WEIGHT_WGSL,
  STORE_COVERAGE_WEIGHT_WGSL,
  UNIT_COVERAGE_WORD_WGSL,
  WEIGHTED_COVERAGE_WORD_WGSL
} from './coverage-weight-wgsl';

const OPERATION = 'GPUViewshedCoveragePlacement';
const STATE_WORD_COUNT = 6;
const STATE_WGSL = /* wgsl */ `
const PICK_COUNT = 0u;
const INVALID_COUNT = 1u;
const REMAINING_COST = 2u;
const STOPPED = 3u;
const LIMIT_REACHED = 4u;
const CHOSEN = 5u;
const NO_CANDIDATE = 0xffffffffu;
`;

type CoveragePlacementTopology = {
  id: string;
  props: GPUViewshedCoveragePlacementProps;
  wordCount: number;
  tilesPerCandidate: number;
  maximumIterations: number;
  roundCount: number;
};

/** Declares packed scoring, gated greedy rounds, and coverage/status publication. @internal */
export function getViewshedCoveragePlacementNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  {
    id,
    props,
    wordCount,
    tilesPerCandidate,
    maximumIterations,
    roundCount
  }: CoveragePlacementTopology
): GPUCommandNode<Parameters>[] {
  const {candidateCount, targetCount, targetWeights, fixedSites, costs, parameters, output} = props;
  const fixedCount = fixedSites?.length ?? 0;
  const candidateInvocationCount = candidateCount * COVERAGE_SCORE_WORKGROUP_SIZE;
  const scoreInvocationCount = candidateInvocationCount * tilesPerCandidate;
  const gateShapes = [
    [scoreInvocationCount, COVERAGE_SCORE_WORKGROUP_SIZE],
    [candidateInvocationCount, COVERAGE_SCORE_WORKGROUP_SIZE],
    [COVERAGE_SCORE_WORKGROUP_SIZE, COVERAGE_SCORE_WORKGROUP_SIZE],
    [wordCount]
  ] as const;
  const weightTileWordCount = tilesPerCandidate * COVERAGE_WEIGHT_LIMB_COUNT;
  const scoreTileWordCount = candidateCount * weightTileWordCount;

  // Refuse unsupported routes before declaring any named scratch on the caller's graph.
  const {limits} = graph.device;
  // Status publication uses six bindings. Only a commit that writes a pick and debits a cost uses seven.
  validateMaximumCount(
    id,
    'storage bindings per shader stage',
    costs && maximumIterations > 0 ? 7 : 6,
    limits.maxStorageBuffersPerShaderStage,
    'maxStorageBuffersPerShaderStage'
  );
  validateMaximumCount(
    id,
    'workgroup size',
    COVERAGE_SCORE_WORKGROUP_SIZE,
    limits.maxComputeWorkgroupSizeX,
    'maxComputeWorkgroupSizeX'
  );
  validateMaximumCount(
    id,
    'workgroup invocations',
    COVERAGE_SCORE_WORKGROUP_SIZE,
    limits.maxComputeInvocationsPerWorkgroup,
    'maxComputeInvocationsPerWorkgroup'
  );
  // A chooser lane stores two uint32 fields alongside the weight limbs.
  validateMaximumCount(
    id,
    'workgroup storage bytes',
    COVERAGE_SCORE_WORKGROUP_SIZE *
      (COVERAGE_WEIGHT_LIMB_COUNT + (roundCount ? 2 : 0)) *
      Uint32Array.BYTES_PER_ELEMENT,
    limits.maxComputeWorkgroupStorageSize,
    'maxComputeWorkgroupStorageSize'
  );
  const maximumLinearInvocations = Math.max(candidateCount, targetCount);
  validateMaximumCount(
    id,
    'dispatch workgroups',
    Math.max(
      Math.ceil(
        maximumLinearInvocations / getAutomaticWGSLKernelWorkgroupSize(maximumLinearInvocations)
      ),
      tilesPerCandidate * (roundCount ? candidateCount : 1)
    ),
    limits.maxComputeWorkgroupsPerDimension ** 3,
    'maxComputeWorkgroupsPerDimension cubed'
  );
  const maximumScratchByteLength =
    Uint32Array.BYTES_PER_ELEMENT *
    Math.max(
      STATE_WORD_COUNT,
      candidateCount,
      wordCount,
      roundCount ? scoreTileWordCount : weightTileWordCount,
      roundCount ? 3 * gateShapes.length : 0
    );
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'placement scratch',
    maximumScratchByteLength,
    'reduce candidateCount or targetCount'
  );
  validateMaximumCount(
    id,
    'placement scratch bytes',
    maximumScratchByteLength,
    limits.maxBufferSize
  );

  const state = createTransientView(graph, `${id}-state`, 'uint32', STATE_WORD_COUNT);
  const selected = createTransientView(graph, `${id}-selected`, 'uint32', candidateCount);
  const covered = createTransientView(graph, `${id}-covered`, 'uint32', wordCount);
  const coveredTileWeights = createTransientView(
    graph,
    `${id}-covered-tile-weights`,
    'uint32',
    weightTileWordCount
  );
  const gate = roundCount
    ? createWGSLDispatchGate(graph, {
        id: `${id}-round-gates`,
        operation: OPERATION,
        shapes: gateShapes
      })
    : undefined;

  const declarations = /* wgsl */ `
const CANDIDATE_COUNT = ${candidateCount}u;
const TARGET_COUNT = ${targetCount}u;
const WORD_COUNT = ${wordCount}u;
const FIXED_COUNT = ${fixedCount}u;
const TILES_PER_CANDIDATE = ${tilesPerCandidate}u;
const WORKGROUP_SIZE = ${COVERAGE_SCORE_WORKGROUP_SIZE}u;
const WEIGHT_UNIT_EXPONENT = ${targetWeights ? '-123i' : '0i'};
${STATE_WGSL}
fn getWordMask(word: u32) -> u32 {
  let lastWordMask = 0xffffffffu >> ((32u - TARGET_COUNT % 32u) % 32u);
  return select(0xffffffffu, lastWordMask, word == WORD_COUNT - 1u);
}
`;
  const exactWeightDeclarations = declarations + COVERAGE_WEIGHT_WGSL;
  const weightTreeDeclarations = exactWeightDeclarations + COVERAGE_WEIGHT_TREE_WGSL;
  const weightWordWGSL = targetWeights ? WEIGHTED_COVERAGE_WORD_WGSL : UNIT_COVERAGE_WORD_WGSL;
  const compareWGSL = costs ? COMPARE_COST_WEIGHTED_COVERAGE_WGSL : COMPARE_COVERAGE_WEIGHTS_WGSL;
  const kernel = (
    variant: string,
    options: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation' | 'variant'>
  ) =>
    createWGSLKernelNode(graph, {
      id: `${id}-${variant}`,
      operation: OPERATION,
      variant,
      ...options
    });
  const read = (
    name: string,
    view: GraphDataView,
    type: WGSLKernelBinding['type'] = 'u32'
  ): WGSLKernelBinding => ({name, view, type, access: 'read'});
  const write = (
    name: string,
    view: GraphDataView,
    type: WGSLKernelBinding['type'] = 'u32'
  ): WGSLKernelBinding => ({name, view, type, access: 'read_write'});
  const masks = read('masks', props.visibilityMasks);
  const weights = targetWeights ? [read('weights', targetWeights, 'f32')] : [];
  const fixed = fixedSites && fixedCount > 0 ? [read('fixedSites', fixedSites)] : [];
  const candidateCosts = costs ? [read('costs', costs)] : [];
  const nodes = [
    kernel('initialize', {
      invocationCount: 1,
      bindings: [write('state', state), ...(parameters ? [read('parameters', parameters)] : [])],
      declarations,
      body: /* wgsl */ `
  state[stateOffset + PICK_COUNT] = 0u;
  state[stateOffset + INVALID_COUNT] = 0u;
  state[stateOffset + REMAINING_COST] = ${parameters ? 'parameters[parametersOffset]' : '0u'};
  state[stateOffset + STOPPED] = 0u;
  state[stateOffset + LIMIT_REACHED] = 0u;
  state[stateOffset + CHOSEN] = NO_CANDIDATE;`
    }),
    createFillNode(graph, {
      id: `${id}-clear-selected`,
      operation: OPERATION,
      view: selected,
      type: 'u32',
      value: '0u'
    })
  ];

  if (weights.length || candidateCosts.length || fixed.length) {
    nodes.push(
      kernel('validate-inputs', {
        invocationCount: Math.max(
          targetWeights ? targetCount : 0,
          costs ? candidateCount : 0,
          fixedCount
        ),
        bindings: [
          write('state', state, 'atomic<u32>'),
          ...(fixed.length ? [write('selected', selected, 'atomic<u32>')] : []),
          ...weights,
          ...candidateCosts,
          ...fixed
        ],
        declarations,
        body: /* wgsl */ `
  var invalid = 0u;${
    targetWeights
      ? `
  if (index < TARGET_COUNT) {
    // Check bits before any floating-point operation can flush an invalid tiny weight.
    let bits = bitcast<u32>(weights[weightsOffset + index]);
    if ((bits & 0x7fffffffu) != 0u &&
        (bits < bitcast<u32>(${getWGSLFloatLiteral(GPU_VIEWSHED_COVERAGE_MINIMUM_POSITIVE_WEIGHT)}) ||
         bits > bitcast<u32>(${getWGSLFloatLiteral(GPU_VIEWSHED_COVERAGE_MAXIMUM_WEIGHT)}))) {
      invalid += 1u;
    }
  }`
      : ''
  }${
    costs
      ? `
  if (index < CANDIDATE_COUNT) {
    let cost = costs[costsOffset + index];
    if (cost == 0u || cost > ${GPU_VIEWSHED_COVERAGE_MAXIMUM_COST}u) { invalid += 1u; }
  }`
      : ''
  }${
    fixed.length
      ? `
  if (index < FIXED_COUNT) {
    let candidate = fixedSites[fixedSitesOffset + index];
    if (candidate >= CANDIDATE_COUNT) {
      invalid += 1u;
    } else if (atomicExchange(&selected[selectedOffset + candidate], 1u) != 0u) {
      invalid += 1u;
    }
  }`
      : ''
  }
  if (invalid != 0u) { atomicAdd(&state[stateOffset + INVALID_COUNT], invalid); }`
      })
    );
  }

  nodes.push(
    kernel('seed', {
      invocationCount: wordCount,
      bindings: [
        masks,
        read('state', state),
        write('covered', covered),
        ...fixed,
        ...(gate ? [gate.binding] : [])
      ],
      declarations,
      body: /* wgsl */ `
  let accepted = state[stateOffset + INVALID_COUNT] == 0u;
  var visible = 0u;${
    fixed.length
      ? `
  if (accepted) {
    for (var fixedIndex = 0u; fixedIndex < FIXED_COUNT; fixedIndex++) {
      let candidate = fixedSites[fixedSitesOffset + fixedIndex];
      visible |= masks[masksOffset + candidate * WORD_COUNT + index];
    }
  }`
      : ''
  }
  covered[coveredOffset + index] = visible & getWordMask(index);${
    gate
      ? `
  if (index == 0u) {
    if (accepted) { ${gate.armWGSL} } else { ${gate.disarmWGSL} }
  }`
      : ''
  }`
    })
  );

  if (gate) {
    const tileTotals = createTransientView(
      graph,
      `${id}-tile-totals`,
      'uint32',
      scoreTileWordCount
    );
    const scores = createTransientView(
      graph,
      `${id}-scores`,
      'uint32',
      candidateCount * COVERAGE_WEIGHT_LIMB_COUNT
    );
    // Candidate index, followed by the rounded float32 marginal gain's bits.
    const proposed = createTransientView(graph, `${id}-proposed`, 'uint32', 2);
    for (let round = 0; round < roundCount; round++) {
      nodes.push(
        kernel(`score-tiles-${round}`, {
          invocationCount: scoreInvocationCount,
          workgroupSize: COVERAGE_SCORE_WORKGROUP_SIZE,
          guardIndex: false,
          ...gate.getGate(0),
          bindings: [
            masks,
            read('covered', covered),
            read('selected', selected),
            write('weightOutput', tileTotals),
            ...weights
          ],
          declarations: weightTreeDeclarations + weightWordWGSL + STORE_COVERAGE_WEIGHT_WGSL,
          body: /* wgsl */ `
  let tile = index / WORKGROUP_SIZE;
  let candidate = tile / TILES_PER_CANDIDATE;
  let word = (tile % TILES_PER_CANDIDATE) * WORKGROUP_SIZE + localInvocationIndex;
  var partialSum: CoverageWeight;
  if (candidate < CANDIDATE_COUNT && word < WORD_COUNT && selected[selectedOffset + candidate] == 0u) {
    let visible = masks[masksOffset + candidate * WORD_COUNT + word];
    let newlyVisible = visible & ~covered[coveredOffset + word] & getWordMask(word);
    partialSum = getWordWeight(newlyVisible, word);
  }
  ${REDUCE_COVERAGE_WEIGHTS_WGSL}
  if (localInvocationIndex == 0u && candidate < CANDIDATE_COUNT) {
    storeCoverageWeight(tile, coverageWeights[0]);
  }`
        }),
        kernel(`score-candidates-${round}`, {
          invocationCount: candidateInvocationCount,
          workgroupSize: COVERAGE_SCORE_WORKGROUP_SIZE,
          guardIndex: false,
          ...gate.getGate(1),
          bindings: [read('weightInput', tileTotals), write('weightOutput', scores)],
          declarations:
            weightTreeDeclarations + LOAD_COVERAGE_WEIGHT_WGSL + STORE_COVERAGE_WEIGHT_WGSL,
          body: /* wgsl */ `
  let candidate = index / WORKGROUP_SIZE;
  var partialSum: CoverageWeight;
  if (candidate < CANDIDATE_COUNT && localInvocationIndex < TILES_PER_CANDIDATE) {
    partialSum = loadCoverageWeight(candidate * TILES_PER_CANDIDATE + localInvocationIndex);
  }
  ${REDUCE_COVERAGE_WEIGHTS_WGSL}
  if (localInvocationIndex == 0u && candidate < CANDIDATE_COUNT) {
    storeCoverageWeight(candidate, coverageWeights[0]);
  }`
        }),
        kernel(`choose-${round}`, {
          invocationCount: COVERAGE_SCORE_WORKGROUP_SIZE,
          workgroupSize: COVERAGE_SCORE_WORKGROUP_SIZE,
          guardIndex: false,
          ...gate.getGate(2),
          bindings: [
            read('weightInput', scores),
            write('proposed', proposed),
            ...(costs ? [read('state', state)] : []),
            ...candidateCosts
          ],
          declarations:
            exactWeightDeclarations +
            LOAD_COVERAGE_WEIGHT_WGSL +
            compareWGSL +
            ROUND_COVERAGE_WEIGHT_WGSL +
            CHOOSE_WGSL,
          body: getChooseBody(Boolean(costs))
        })
      );
      // This dispatch must remain direct because it writes the indirect arguments.
      const probe = round === maximumIterations;
      nodes.push(
        kernel(`commit-${round}`, {
          invocationCount: 1,
          bindings: [
            write('state', state),
            read('proposed', proposed),
            gate.binding,
            ...(!probe
              ? [
                  write('selected', selected),
                  write('chosenSites', output.ids),
                  write('marginalGains', output.marginalGains, 'f32'),
                  ...candidateCosts
                ]
              : [])
          ],
          declarations,
          body: /* wgsl */ `
  if (state[stateOffset + INVALID_COUNT] != 0u || state[stateOffset + STOPPED] != 0u) { return; }
  let candidate = proposed[proposedOffset];
  if (candidate == NO_CANDIDATE) {
    state[stateOffset + STOPPED] = 1u;
    ${gate.disarmWGSL}
    return;
  }${
    probe
      ? `
  state[stateOffset + LIMIT_REACHED] = 1u;`
      : `
  let pickIndex = state[stateOffset + PICK_COUNT];
  chosenSites[chosenSitesOffset + pickIndex] = candidate;
  marginalGains[marginalGainsOffset + pickIndex] = bitcast<f32>(proposed[proposedOffset + 1u]);
  selected[selectedOffset + candidate] = 1u;
  state[stateOffset + CHOSEN] = candidate;
  state[stateOffset + PICK_COUNT] = pickIndex + 1u;${
    costs
      ? `
  state[stateOffset + REMAINING_COST] -= costs[costsOffset + candidate];`
      : ''
  }`
  }`
        })
      );
      if (!probe) {
        nodes.push(
          kernel(`update-${round}`, {
            invocationCount: wordCount,
            ...gate.getGate(3),
            bindings: [masks, read('state', state), write('covered', covered)],
            declarations,
            body: /* wgsl */ `
  let candidate = state[stateOffset + CHOSEN];
  covered[coveredOffset + index] |=
    masks[masksOffset + candidate * WORD_COUNT + index] & getWordMask(index);`
          })
        );
      }
    }
  }
  nodes.push(
    kernel('coverage-counts', {
      invocationCount: targetCount,
      bindings: [
        masks,
        read('state', state),
        write('coverageCounts', output.coverageCounts),
        ...fixed,
        ...(maximumIterations > 0 ? [read('chosenSites', output.ids)] : [])
      ],
      declarations,
      body: /* wgsl */ `
  var count = 0u;
  if (state[stateOffset + INVALID_COUNT] == 0u) {
    let word = index / 32u;
    let bitMask = 1u << (index % 32u);${
      fixed.length
        ? `
    for (var fixedIndex = 0u; fixedIndex < FIXED_COUNT; fixedIndex++) {
      let candidate = fixedSites[fixedSitesOffset + fixedIndex];
      count += select(0u, 1u, (masks[masksOffset + candidate * WORD_COUNT + word] & bitMask) != 0u);
    }`
        : ''
    }${
      maximumIterations > 0
        ? `
    let pickCount = min(state[stateOffset + PICK_COUNT], ${maximumIterations}u);
    for (var pickIndex = 0u; pickIndex < pickCount; pickIndex++) {
      let candidate = chosenSites[chosenSitesOffset + pickIndex];
      count += select(0u, 1u, (masks[masksOffset + candidate * WORD_COUNT + word] & bitMask) != 0u);
    }`
        : ''
    }
  }
  coverageCounts[coverageCountsOffset + index] = count;`
    }),
    kernel('covered-tile-weights', {
      invocationCount: tilesPerCandidate * COVERAGE_SCORE_WORKGROUP_SIZE,
      workgroupSize: COVERAGE_SCORE_WORKGROUP_SIZE,
      guardIndex: false,
      bindings: [read('covered', covered), write('weightOutput', coveredTileWeights), ...weights],
      declarations: weightTreeDeclarations + weightWordWGSL + STORE_COVERAGE_WEIGHT_WGSL,
      body: /* wgsl */ `
  let tile = index / WORKGROUP_SIZE;
  var partialSum: CoverageWeight;
  if (index < WORD_COUNT) {
    partialSum = getWordWeight(covered[coveredOffset + index], index);
  }
  ${REDUCE_COVERAGE_WEIGHTS_WGSL}
  if (localInvocationIndex == 0u && tile < TILES_PER_CANDIDATE) {
    storeCoverageWeight(tile, coverageWeights[0]);
  }`
    }),
    kernel('covered-weight', {
      invocationCount: COVERAGE_SCORE_WORKGROUP_SIZE,
      workgroupSize: COVERAGE_SCORE_WORKGROUP_SIZE,
      guardIndex: false,
      bindings: [
        read('weightInput', coveredTileWeights),
        write('coveredWeight', output.coveredWeight, 'f32')
      ],
      declarations: weightTreeDeclarations + LOAD_COVERAGE_WEIGHT_WGSL + ROUND_COVERAGE_WEIGHT_WGSL,
      body: /* wgsl */ `
  var partialSum: CoverageWeight;
  if (localInvocationIndex < TILES_PER_CANDIDATE) {
    partialSum = loadCoverageWeight(localInvocationIndex);
  }
  ${REDUCE_COVERAGE_WEIGHTS_WGSL}
  if (localInvocationIndex == 0u) {
    coveredWeight[coveredWeightOffset] = roundCoverageWeight(coverageWeights[0]);
  }`
    }),
    createPublishNode(graph, {
      id: `${id}-publish-cardinality`,
      operation: OPERATION,
      // PICK_COUNT is the first word of state and fits the compact selection's capacity.
      requiredCount: graph.createDataView(state.buffer, {format: 'uint32', length: 1}),
      output,
      extraCounts: [output.status.iterationCount]
    }),
    kernel('publish-status', {
      invocationCount: 1,
      bindings: [
        read('state', state),
        write('invalidCount', output.status.invalidCount),
        write('complete', output.status.complete),
        write('converged', output.status.converged),
        write('approximation', output.status.approximation),
        write('iterationLimitReached', output.status.iterationLimitReached)
      ],
      declarations,
      body: /* wgsl */ `
  let rejected = state[stateOffset + INVALID_COUNT];
  let limited = state[stateOffset + LIMIT_REACHED];
  let finished = select(0u, 1u, rejected == 0u && limited == 0u);
  invalidCount[invalidCountOffset] = rejected;
  complete[completeOffset] = finished;
  converged[convergedOffset] = finished;
  approximation[approximationOffset] = select(0u, 1u, rejected == 0u);
  iterationLimitReached[iterationLimitReachedOffset] = limited;`
    })
  );
  return nodes;
}

const CHOOSE_WGSL = /* wgsl */ `
struct CoverageChoice {
  gain: CoverageWeight,
  candidate: u32,
  cost: u32,
}
var<workgroup> choices: array<CoverageChoice, WORKGROUP_SIZE>;
fn isBetterCoverageChoice(first: CoverageChoice, second: CoverageChoice) -> bool {
  let order = compareCoverageRatios(first.gain, second.gain, first.cost, second.cost);
  // A zero-gain candidate cannot replace the sentinel.
  return order > 0i || (order == 0i &&
    second.candidate != NO_CANDIDATE && first.candidate < second.candidate);
}
`;

function getChooseBody(hasCosts: boolean): string {
  return /* wgsl */ `
  var zero: CoverageWeight;
  var best = CoverageChoice(zero, NO_CANDIDATE, 1u);
  // The host cap of 4096 candidates gives each lane at most 16 comparisons.
  for (var candidate = localInvocationIndex; candidate < CANDIDATE_COUNT; candidate += WORKGROUP_SIZE) {
    ${
      hasCosts
        ? `
    let cost = costs[costsOffset + candidate];
    if (cost > state[stateOffset + REMAINING_COST]) { continue; }
    let next = CoverageChoice(loadCoverageWeight(candidate), candidate, cost);`
        : `
    let next = CoverageChoice(loadCoverageWeight(candidate), candidate, 1u);`
    }
    if (isBetterCoverageChoice(next, best)) { best = next; }
  }
  choices[localInvocationIndex] = best;
  workgroupBarrier();
  for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride = stride / 2u) {
    if (localInvocationIndex < stride &&
        isBetterCoverageChoice(choices[localInvocationIndex + stride], choices[localInvocationIndex])) {
      choices[localInvocationIndex] = choices[localInvocationIndex + stride];
    }
    workgroupBarrier();
  }
  if (localInvocationIndex == 0u) {
    proposed[proposedOffset] = choices[0].candidate;
    proposed[proposedOffset + 1u] = bitcast<u32>(roundCoverageWeight(choices[0].gain));
  }
`;
}
