// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUSegmentedReduction, GPUSegmentedSort} from '@luma.gl/graph/gpu-primitives';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {type AnalysisSegmentedReductionOperation} from '../../analysis-core/kernels/analysis-port-types';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {GET_NAN_WGSL, GET_ORDERED_KEY_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPURobustFacilityChoiceProps} from './gpu-robust-facility-choice';
import {
  ROBUST_FACILITY_COST_SUM_WGSL,
  ROBUST_FACILITY_COST_WORKGROUP_SIZE,
  ROBUST_FACILITY_TAIL_WGSL
} from './robust-facility-cost-sums';
import {
  GPU_ROBUST_FACILITY_CHOICE_MAXIMUM_ABSOLUTE_COST,
  GPU_ROBUST_FACILITY_CHOICE_SELECTION
} from './robust-facility-parameters';

/** Seven local kernels, six segmented reductions and one occupied sort-width bucket. */
export const ROBUST_FACILITY_CHOICE_NODE_COUNT = 14;
/** Mark unreachable cells and reduce the markers to one exclusion flag per decision. */
export const ROBUST_FACILITY_CHOICE_INFEASIBILITY_NODE_COUNT = 2;
/** Status publication uses eight bindings when the upstream certificate is supplied. */
export const ROBUST_FACILITY_CHOICE_KERNEL_BINDING_COUNT = 8;
/** Workgroup width of the published GPUSegmentedReduction implementation. */
export const ROBUST_FACILITY_CHOICE_REDUCTION_WIDTH = 256;

const SHAPE_WGSL = /* wgsl */ `
override DECISION_COUNT: u32;
override SCENARIO_COUNT: u32;
`;
const MINIMUM_NORMAL_WGSL = 'const MINIMUM_NORMAL_BITS: u32 = 0x00800000u;';
const {minimaxRegret, conditionalValueAtRisk, expectedCost} = GPU_ROBUST_FACILITY_CHOICE_SELECTION;

/** Forms scenario baselines, exact empirical tail weights and three stable decision selections. */
export function getRobustFacilityChoiceNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPURobustFacilityChoiceProps
): readonly GPUCommandNode<Parameters>[] {
  const {
    decisionCount,
    scenarioCount,
    costs,
    parameters,
    costsComplete,
    allowInfeasibleCosts,
    output
  } = props;
  const cellCount = decisionCount * scenarioCount;
  const operation = 'GPURobustFacilityChoice';
  const shape = {DECISION_COUNT: decisionCount, SCENARIO_COUNT: scenarioCount};
  const scratch = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createContributorTransientView(graph, `${id}-internal-${name}`, format, length);
  const reduce = <Format extends 'float32' | 'uint32'>(
    name: string,
    reduction: AnalysisSegmentedReductionOperation,
    input: GraphDataView<Format>,
    segmentOffsets: GraphDataView<'uint32'>,
    destination: GraphDataView<Format>
  ) =>
    new GPUSegmentedReduction({
      id: `${id}-${name}`,
      input,
      segmentOffsets,
      output: destination,
      operation: reduction
    }).getCommandNodes(graph);
  const bind = getWGSLKernelBinding;

  const scenarioOffsets = scratch('scenario-offsets', 'uint32', scenarioCount + 1);
  const decisionOffsets = scratch('decision-offsets', 'uint32', decisionCount + 1);
  const objectiveOffsets = scratch('objective-offsets', 'uint32', 4);
  const invalidTotalOffsets = scratch('invalid-total-offsets', 'uint32', 2);
  const transposedCosts = scratch('transposed-costs', 'float32', cellCount);
  const costKeys = scratch('cost-keys', 'uint32', cellCount);
  const invalidCells = scratch('invalid-cells', 'uint32', cellCount);
  const scenarioMinima = scratch('scenario-minima', 'float32', scenarioCount);
  const invalidByDecision = scratch('invalid-by-decision', 'uint32', decisionCount);
  const invalidTotal = scratch('invalid-total', 'uint32', 1);
  const tail = scratch('tail', 'uint32', 3);
  const sortedCostKeys = scratch('sorted-cost-keys', 'uint32', cellCount);
  // Carry the invalidity flags as the sort payload, then count them in the sorted rows.
  const sortedInvalidCells = scratch('sorted-invalid-cells', 'uint32', cellCount);
  const rawRegrets = scratch('raw-regrets', 'float32', cellCount);
  const regretMaxima = scratch('regret-maxima', 'float32', decisionCount);
  const averages = scratch('averages', 'float32', 2 * decisionCount);
  const scores = scratch('scores', 'float32', 3 * decisionCount);
  const bestScores = scratch('best-scores', 'float32', 3);
  const matchingDecisions = scratch('matching-decisions', 'uint32', 3 * decisionCount);
  const infeasibleCells = allowInfeasibleCosts
    ? scratch('infeasible-cells', 'uint32', cellCount)
    : undefined;
  const infeasibleDecisions = allowInfeasibleCosts
    ? scratch('infeasible-decisions', 'uint32', decisionCount)
    : undefined;
  const eligibleDecision = (decision: string) =>
    infeasibleDecisions
      ? `infeasibleDecisions[infeasibleDecisionsOffset + ${decision}] == 0u`
      : 'true';
  const feasibilityBindings = infeasibleDecisions
    ? [bind('infeasibleDecisions', infeasibleDecisions)]
    : [];

  const sorter = new GPUSegmentedSort({
    id: `${id}-scenario-sort`,
    keys: costKeys,
    values: invalidCells,
    outputKeys: sortedCostKeys,
    outputValues: sortedInvalidCells,
    direction: 'descending',
    segments: Array.from({length: decisionCount}, (_, decision) => {
      const offset = decision * scenarioCount;
      return {
        keysOffset: offset,
        valuesOffset: offset,
        outputKeysOffset: offset,
        outputValuesOffset: offset,
        length: scenarioCount
      };
    })
  });

  return [
    createWGSLKernelNode(graph, {
      id: `${id}-offsets`,
      operation,
      variant: 'offsets',
      invocationCount: Math.max(decisionCount + 1, scenarioCount + 1, 4),
      constants: shape,
      bindings: [
        bind('scenarioOffsets', scenarioOffsets, 'read_write'),
        bind('decisionOffsets', decisionOffsets, 'read_write'),
        bind('objectiveOffsets', objectiveOffsets, 'read_write'),
        bind('invalidTotalOffsets', invalidTotalOffsets, 'read_write')
      ],
      declarations: SHAPE_WGSL,
      body: /* wgsl */ `
  if (index <= SCENARIO_COUNT) { scenarioOffsets[scenarioOffsetsOffset + index] = index * DECISION_COUNT; }
  if (index <= DECISION_COUNT) { decisionOffsets[decisionOffsetsOffset + index] = index * SCENARIO_COUNT; }
  if (index < 4u) { objectiveOffsets[objectiveOffsetsOffset + index] = index * DECISION_COUNT; }
  if (index < 2u) { invalidTotalOffsets[invalidTotalOffsetsOffset + index] = index * DECISION_COUNT; }`
    }),
    ...(infeasibleCells && infeasibleDecisions
      ? [
          createWGSLKernelNode(graph, {
            id: `${id}-mark-infeasible`,
            operation,
            variant: 'mark-infeasible',
            invocationCount: cellCount,
            bindings: [
              {...bind('costBits', costs), type: 'u32'},
              bind('infeasibleCells', infeasibleCells, 'read_write')
            ],
            body: /* wgsl */ `
  let unreachable = costBits[costBitsOffset + index] == 0x7f800000u;
  infeasibleCells[infeasibleCellsOffset + index] = select(0u, 1u, unreachable);`
          }),
          ...reduce(
            'infeasible-by-decision',
            'max',
            infeasibleCells,
            decisionOffsets,
            infeasibleDecisions
          )
        ]
      : []),
    createWGSLKernelNode(graph, {
      id: `${id}-prepare-costs`,
      operation,
      variant: 'prepare-costs',
      invocationCount: cellCount,
      constants: {
        ...shape,
        MAXIMUM_ABSOLUTE_COST: GPU_ROBUST_FACILITY_CHOICE_MAXIMUM_ABSOLUTE_COST
      },
      bindings: [
        {...bind('costBits', costs), type: 'u32'},
        bind('transposedCosts', transposedCosts, 'read_write'),
        bind('invalidCells', invalidCells, 'read_write'),
        bind('costKeys', costKeys, 'read_write'),
        ...feasibilityBindings
      ],
      declarations: /* wgsl */ `
${SHAPE_WGSL}
override MAXIMUM_ABSOLUTE_COST: f32;
${MINIMUM_NORMAL_WGSL}
${GET_ORDERED_KEY_WGSL}`,
      body: /* wgsl */ `
  let decision = index / SCENARIO_COUNT;
  let scenario = index % SCENARIO_COUNT;
  // Read raw bytes so the subnormal-input policy cannot depend on device flush-to-zero.
  let bits = costBits[costBitsOffset + index];
  let magnitude = bits & 0x7fffffffu;
  let usable = magnitude == 0u ||
    (magnitude >= MINIMUM_NORMAL_BITS && magnitude <= bitcast<u32>(MAXIMUM_ABSOLUTE_COST));
  let cost = bitcast<f32>(select(0u, bits, usable && magnitude != 0u));
  transposedCosts[transposedCostsOffset + scenario * DECISION_COUNT + decision] = ${
    infeasibleDecisions
      ? `select(2.0 * MAXIMUM_ABSOLUTE_COST, cost, ${eligibleDecision('decision')})`
      : 'cost'
  };
  invalidCells[invalidCellsOffset + index] = select(1u, 0u, ${
    infeasibleDecisions ? 'usable || bits == 0x7f800000u' : 'usable'
  });
  costKeys[costKeysOffset + index] = getOrderedKey(cost);`
    }),
    ...reduce('scenario-minimum', 'min', transposedCosts, scenarioOffsets, scenarioMinima),
    ...sorter.getCommandNodes(graph),
    ...reduce(
      'invalid-by-decision-count',
      'sum',
      sortedInvalidCells,
      decisionOffsets,
      invalidByDecision
    ),
    ...reduce('invalid-cell-count', 'sum', invalidByDecision, invalidTotalOffsets, invalidTotal),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-status`,
      operation,
      variant: 'publish-status',
      invocationCount: scenarioCount,
      constants: infeasibleDecisions
        ? {
            SCENARIO_COUNT: scenarioCount,
            MAXIMUM_ABSOLUTE_COST: GPU_ROBUST_FACILITY_CHOICE_MAXIMUM_ABSOLUTE_COST
          }
        : {SCENARIO_COUNT: scenarioCount},
      bindings: [
        {...bind('parameterBits', parameters), type: 'u32'},
        bind('invalidTotal', invalidTotal),
        bind('scenarioMinima', scenarioMinima),
        bind('tail', tail, 'read_write'),
        bind('scenarioMinimum', output.scenarioMinimum, 'read_write'),
        bind('complete', output.status.complete, 'read_write'),
        bind('invalidCount', output.status.invalidCount, 'read_write'),
        ...(costsComplete ? [bind('costsComplete', costsComplete)] : [])
      ],
      declarations: /* wgsl */ `
override SCENARIO_COUNT: u32;
${infeasibleDecisions ? 'override MAXIMUM_ABSOLUTE_COST: f32;' : ''}
${GET_NAN_WGSL}
${ROBUST_FACILITY_TAIL_WGSL}`,
      body: /* wgsl */ `
  let alphaBits = parameterBits[parameterBitsOffset];
  // Nonnegative finite encodings below +1, plus the signed zero encoding.
  let alphaValid = alphaBits < 0x3f800000u || alphaBits == 0x80000000u;
  let count = invalidTotal[invalidTotalOffset];
  let certified = ${costsComplete ? 'costsComplete[costsCompleteOffset] == 1u' : 'true'};
  let completeResult = count == 0u && alphaValid && certified${
    // Every scenario has an eligible entry if any whole decision row is eligible.
    infeasibleDecisions
      ? ' && scenarioMinima[scenarioMinimaOffset + index] <= MAXIMUM_ABSOLUTE_COST'
      : ''
  };
  scenarioMinimum[scenarioMinimumOffset + index] =
    select(getNaN(), scenarioMinima[scenarioMinimaOffset + index], completeResult);
  if (index == 0u) {
    complete[completeOffset] = select(0u, 1u, completeResult);
    invalidCount[invalidCountOffset] = count;
    var tailState = vec3u(0u);
    if (completeResult) {
      tailState = getRobustTail(alphaBits, SCENARIO_COUNT);
    }
    tail[tailOffset] = tailState.x;
    tail[tailOffset + 1u] = tailState.y;
    tail[tailOffset + 2u] = tailState.z;
  }`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-regret-profiles`,
      operation,
      variant: 'regret-profiles',
      invocationCount: cellCount,
      constants: shape,
      bindings: [
        bind('transposedCosts', transposedCosts),
        bind('scenarioMinima', scenarioMinima),
        bind('tail', tail),
        bind('rawRegrets', rawRegrets, 'read_write'),
        bind('regrets', output.regrets, 'read_write'),
        ...feasibilityBindings
      ],
      declarations: /* wgsl */ `
${SHAPE_WGSL}
${MINIMUM_NORMAL_WGSL}
${GET_NAN_WGSL}`,
      body: /* wgsl */ `
  let decision = index / SCENARIO_COUNT;
  let scenario = index % SCENARIO_COUNT;
  let cost = transposedCosts[transposedCostsOffset + scenario * DECISION_COUNT + decision];
  let difference = cost - scenarioMinima[scenarioMinimaOffset + scenario];
  let bits = bitcast<u32>(difference);
  let regret = select(0.0, difference, bits >= MINIMUM_NORMAL_BITS && bits < 0x80000000u);
  rawRegrets[rawRegretsOffset + index] = regret;
  regrets[regretsOffset + index] =
    select(getNaN(), regret, tail[tailOffset] != 0u && ${eligibleDecision('decision')});`
    }),
    ...reduce('worst-regret', 'max', rawRegrets, decisionOffsets, regretMaxima),
    createWGSLKernelNode(graph, {
      id: `${id}-cost-averages`,
      operation,
      variant: 'cost-averages',
      workgroupSize: ROBUST_FACILITY_COST_WORKGROUP_SIZE,
      invocationCount: 2 * decisionCount * ROBUST_FACILITY_COST_WORKGROUP_SIZE,
      guardIndex: false,
      constants: shape,
      bindings: [
        bind('sortedCostKeys', sortedCostKeys),
        bind('tail', tail),
        bind('averages', averages, 'read_write')
      ],
      declarations: /* wgsl */ `
${SHAPE_WGSL}
${ROBUST_FACILITY_COST_SUM_WGSL}`,
      body: /* wgsl */ `
  if (workgroupIndex >= 2u * DECISION_COUNT) { return; }
  let isTail = workgroupIndex >= DECISION_COUNT;
  let decision = workgroupIndex % DECISION_COUNT;
  let lane = localInvocationIndex;
  let tailCount = tail[tailOffset];
  let termCount = select(SCENARIO_COUNT, tailCount, isTail);
  let fraction = select(0u, tail[tailOffset + 1u], isTail);
  let fractionShift = tail[tailOffset + 2u];
  var term: RobustCostWords;
  if (tailCount != 0u && lane < termCount) {
    let excess = select(0u, fraction, lane + 1u == termCount);
    let key = sortedCostKeys[sortedCostKeysOffset + decision * SCENARIO_COUNT + lane];
    term = getRobustCostTerm(key, excess, fractionShift);
  }
  costSumTree[lane] = term;
  workgroupBarrier();
  for (var stride = ${ROBUST_FACILITY_COST_WORKGROUP_SIZE / 2}u; stride > 0u; stride = stride / 2u) {
    if (lane < stride) {
      costSumTree[lane] = combineRobustCostWords(costSumTree[lane], costSumTree[lane + stride], false);
    }
    workgroupBarrier();
  }
  if (lane == 0u) {
    var score = 0.0;
    if (tailCount != 0u) {
      var denominator = getRobustShiftedProduct(vec2u(0u, termCount), 149u);
      if (fraction != 0u) {
        let fractionalPart = getRobustShiftedProduct(vec2u(0u, fraction), 149u - fractionShift);
        denominator = combineRobustCostWords(denominator, fractionalPart, true);
      }
      score = roundRobustCostRatio(costSumTree[0], denominator);
    }
    averages[averagesOffset + workgroupIndex] = score;
  }`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-scores`,
      operation,
      variant: 'publish-scores',
      invocationCount: decisionCount,
      constants: {DECISION_COUNT: decisionCount},
      bindings: [
        bind('regretMaxima', regretMaxima),
        bind('averages', averages),
        bind('tail', tail),
        bind('scores', scores, 'read_write'),
        bind('maximumRegret', output.maximumRegret, 'read_write'),
        bind('conditionalValueAtRisk', output.conditionalValueAtRisk, 'read_write'),
        bind('expectedCost', output.expectedCost, 'read_write'),
        ...feasibilityBindings
      ],
      declarations: /* wgsl */ `
override DECISION_COUNT: u32;
${GET_NAN_WGSL}`,
      body: /* wgsl */ `
  let eligible = ${eligibleDecision('index')};
  let valid = tail[tailOffset] != 0u && eligible;
  let regretScore = regretMaxima[regretMaximaOffset + index];
  let meanScore = averages[averagesOffset + index];
  let tailScore = averages[averagesOffset + DECISION_COUNT + index];
  // 2^127 is finite and exceeds every eligible regret or cost score.
  let excludedScore = bitcast<f32>(0x7f000000u);
  scores[scoresOffset + ${minimaxRegret}u * DECISION_COUNT + index] = select(excludedScore, regretScore, eligible);
  scores[scoresOffset + ${conditionalValueAtRisk}u * DECISION_COUNT + index] = select(excludedScore, tailScore, eligible);
  scores[scoresOffset + ${expectedCost}u * DECISION_COUNT + index] = select(excludedScore, meanScore, eligible);
  let missing = getNaN();
  maximumRegret[maximumRegretOffset + index] = select(missing, regretScore, valid);
  conditionalValueAtRisk[conditionalValueAtRiskOffset + index] = select(missing, tailScore, valid);
  expectedCost[expectedCostOffset + index] = select(missing, meanScore, valid);`
    }),
    ...reduce('best-objective-scores', 'min', scores, objectiveOffsets, bestScores),
    createWGSLKernelNode(graph, {
      id: `${id}-match-best-scores`,
      operation,
      variant: 'match-best-scores',
      invocationCount: 3 * decisionCount,
      constants: {DECISION_COUNT: decisionCount},
      bindings: [
        bind('scores', scores),
        bind('bestScores', bestScores),
        bind('tail', tail),
        bind('matchingDecisions', matchingDecisions, 'read_write')
      ],
      declarations: 'override DECISION_COUNT: u32;',
      body: /* wgsl */ `
  let objective = index / DECISION_COUNT;
  let decision = index % DECISION_COUNT;
  let matches = tail[tailOffset] != 0u &&
    scores[scoresOffset + index] == bestScores[bestScoresOffset + objective];
  matchingDecisions[matchingDecisionsOffset + index] = select(0xffffffffu, decision, matches);`
    }),
    ...reduce(
      'select-decisions',
      'min',
      matchingDecisions,
      objectiveOffsets,
      output.selectedDecisions
    )
  ];
}
