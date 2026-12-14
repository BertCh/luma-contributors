// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUSegmentedReduction} from '@luma.gl/graph/gpu-primitives';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createContributorTransientView} from '../../../analysis-core/kernels/contributor-transient-view';
import {GET_NAN_WGSL} from '../../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPU_ROBUST_FACILITY_CHOICE_MAXIMUM_ABSOLUTE_COST} from '../robust-facility-parameters';
import {GPU_FACILITY_SCENARIO_MAXIMUM_INPUT} from './facility-scenario-parameters';
import type {
  GPUFacilityScenarioDemandSource,
  GPUFacilityScenarioEvaluationProps
} from './gpu-facility-scenario-evaluation';

const OPERATION = 'GPUFacilityScenarioEvaluation';
const bind = getWGSLKernelBinding;

export function buildFacilityScenarioCosts<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  source: GPUFacilityScenarioDemandSource,
  decisionCount: number,
  scenarioCount: number,
  hasGeneratedCandidates: boolean
): {
  costs: GraphDataView<'float32'>;
  cellStatus: GraphDataView<'uint32'>;
  nodes: readonly GPUCommandNode<Parameters>[];
} {
  const {facilityCount, selectCount, demandCount, selectedFacilities, travelCosts, demand} = source;
  const cellCount = decisionCount * scenarioCount;
  const termCount = cellCount * demandCount;
  const scratch = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createContributorTransientView(graph, `${id}-internal-${name}`, format, length);
  const terms = scratch('terms', 'float32', termCount);
  const termStatus = scratch('term-status', 'uint32', termCount);
  const offsets = scratch('offsets', 'uint32', cellCount + 1);
  const costs = scratch('sums', 'float32', cellCount);
  const cellStatus = scratch('cell-status', 'uint32', cellCount);
  return {
    costs,
    cellStatus,
    nodes: [
      createWGSLKernelNode(graph, {
        id: `${id}-score-demand`,
        operation: OPERATION,
        variant: 'score-demand',
        invocationCount: Math.max(cellCount + 1, termCount),
        constants: {
          FACILITY_COUNT: facilityCount,
          SELECT_COUNT: selectCount,
          DEMAND_COUNT: demandCount,
          SCENARIO_COUNT: scenarioCount,
          CELL_COUNT: cellCount,
          MAXIMUM_INPUT: GPU_FACILITY_SCENARIO_MAXIMUM_INPUT
        },
        bindings: [
          bind('selectedFacilities', selectedFacilities),
          {...bind('travelCostBits', travelCosts), type: 'u32'},
          {...bind('demandBits', demand), type: 'u32'},
          bind('terms', terms, 'read_write'),
          bind('termStatus', termStatus, 'read_write'),
          bind('offsets', offsets, 'read_write')
        ],
        declarations: /* wgsl */ `
override FACILITY_COUNT: u32;
override SELECT_COUNT: u32;
override DEMAND_COUNT: u32;
override SCENARIO_COUNT: u32;
override CELL_COUNT: u32;
override MAXIMUM_INPUT: f32;
const MINIMUM_NORMAL_BITS: u32 = 0x00800000u;
// Max reduction keeps malformed operands observable even in an infeasible cell.
const UNREACHABLE: u32 = 1u;
const MALFORMED: u32 = 2u;

fn isUsableOperand(bits: u32) -> bool {
  return (bits & 0x7fffffffu) == 0u ||
    (bits >= MINIMUM_NORMAL_BITS && bits <= bitcast<u32>(MAXIMUM_INPUT));
}

fn getDemandTerm(decision: u32, scenarioRow: u32, demandRow: u32) -> vec2u {${
          hasGeneratedCandidates
            ? `
  // Empty capacity rows contribute an infeasible decision without reading demand or travel costs.
  if (selectedFacilities[selectedFacilitiesOffset + decision * SELECT_COUNT] == 0xffffffffu) {
    return vec2u(0u, UNREACHABLE);
  }`
            : ''
        }
  let weightBits = demandBits[demandBitsOffset + scenarioRow * DEMAND_COUNT + demandRow];
  if (!isUsableOperand(weightBits)) { return vec2u(0u, MALFORMED); }
  let hasDemand = (weightBits & 0x7fffffffu) != 0u;
  var selectedMask = 0u;
  var nearestCost = MAXIMUM_INPUT;
  var reachable = false;
  for (var slot = 0u; slot < SELECT_COUNT; slot++) {
    let facilityRow = selectedFacilities[selectedFacilitiesOffset + decision * SELECT_COUNT + slot];
    if (facilityRow >= FACILITY_COUNT) { return vec2u(0u, MALFORMED); }
    let facilityBit = 1u << facilityRow;
    if ((selectedMask & facilityBit) != 0u) { return vec2u(0u, MALFORMED); }
    selectedMask |= facilityBit;
    if (hasDemand) {
      let bits = travelCostBits[travelCostBitsOffset + facilityRow * DEMAND_COUNT + demandRow];
      if (bits != 0x7f800000u) {
        if (!isUsableOperand(bits)) { return vec2u(0u, MALFORMED); }
        let cost = bitcast<f32>(select(bits, 0u, (bits & 0x7fffffffu) == 0u));
        nearestCost = min(nearestCost, cost);
        reachable = true;
      }
    }
  }
  if (!hasDemand) { return vec2u(0u, 0u); }
  if (!reachable) { return vec2u(0u, UNREACHABLE); }
  let weightedCostBits = bitcast<u32>(bitcast<f32>(weightBits) * nearestCost);
  return vec2u(select(0u, weightedCostBits, weightedCostBits >= MINIMUM_NORMAL_BITS), 0u);
}`,
        body: /* wgsl */ `
  if (index <= CELL_COUNT) {
    offsets[offsetsOffset + index] = index * DEMAND_COUNT;
  }
  if (index < CELL_COUNT * DEMAND_COUNT) {
    let cell = index / DEMAND_COUNT;
    let contribution =
      getDemandTerm(cell / SCENARIO_COUNT, cell % SCENARIO_COUNT, index % DEMAND_COUNT);
    terms[termsOffset + index] = bitcast<f32>(contribution.x);
    termStatus[termStatusOffset + index] = contribution.y;
  }`
      }),
      ...new GPUSegmentedReduction({
        id: `${id}-sum-demand`,
        input: terms,
        segmentOffsets: offsets,
        output: costs,
        operation: 'sum'
      }).getCommandNodes(graph),
      ...new GPUSegmentedReduction({
        id: `${id}-reduce-demand-status`,
        input: termStatus,
        segmentOffsets: offsets,
        output: cellStatus,
        operation: 'max'
      }).getCommandNodes(graph)
    ]
  };
}

export function buildFacilityScenarioPublicationNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUFacilityScenarioEvaluationProps,
  inputCosts: GraphDataView<'float32'>,
  costsComplete: GraphDataView<'uint32'>,
  cellStatus?: GraphDataView<'uint32'>
): GPUCommandNode<Parameters> {
  const {scenario, candidatesComplete, output, decisionCount, scenarioCount} = props;
  const certificates = [
    ['candidatesComplete', candidatesComplete],
    ['sourceCostsComplete', scenario.costsComplete],
    ['demandComplete', scenario.demandComplete]
  ] as const;
  const certifiedExpressions = certificates
    .filter(([, view]) => view !== undefined)
    .map(([name]) => `${name}[${name}Offset] == 1u`);
  return createWGSLKernelNode(graph, {
    id: `${id}-publish-costs`,
    operation: OPERATION,
    variant: cellStatus ? 'publish-generated-costs' : 'publish-supplied-costs',
    invocationCount: decisionCount * scenarioCount,
    constants: cellStatus ? {MAXIMUM_COST: GPU_ROBUST_FACILITY_CHOICE_MAXIMUM_ABSOLUTE_COST} : {},
    bindings: [
      {...bind('sourceCostBits', inputCosts), type: 'u32'},
      {...bind('costBits', output.costs, 'read_write'), type: 'u32'},
      bind('costsComplete', costsComplete, 'read_write'),
      bind('inputIncomplete', output.status.inputIncomplete, 'read_write'),
      ...(cellStatus ? [bind('cellStatus', cellStatus)] : []),
      ...certificates.flatMap(([name, view]) => (view === undefined ? [] : [bind(name, view)]))
    ],
    declarations: cellStatus ? `override MAXIMUM_COST: f32;\n${GET_NAN_WGSL}` : '',
    body: /* wgsl */ `
  let bits = sourceCostBits[sourceCostBitsOffset + index];
  ${
    cellStatus
      ? `let classification = cellStatus[cellStatusOffset + index];
  let malformed = classification == 2u || bits > bitcast<u32>(MAXIMUM_COST);
  let costOrUnreachable = select(bits, 0x7f800000u, classification == 1u);
  costBits[costBitsOffset + index] = select(costOrUnreachable, bitcast<u32>(getNaN()), malformed);`
      : 'costBits[costBitsOffset + index] = bits;'
  }
  if (index == 0u) {
    let certified = ${certifiedExpressions.join(' && ') || 'true'};
    costsComplete[costsCompleteOffset] = select(0u, 1u, certified);
    inputIncomplete[inputIncompleteOffset] = select(1u, 0u, certified);
  }`
  });
}

export function buildFacilityScenarioIdentityNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPUFacilityScenarioEvaluationProps
): GPUCommandNode<Parameters> {
  const {candidateIds, decisionCount, output} = props;
  return createWGSLKernelNode(graph, {
    id: `${id}-publish-identities`,
    operation: OPERATION,
    variant: 'publish-identities',
    invocationCount: 3,
    constants: {DECISION_COUNT: decisionCount},
    bindings: [
      bind('candidateIds', candidateIds),
      bind('selectedDecisions', output.selectedDecisions),
      bind('selectedDecisionIds', output.selectedDecisionIds, 'read_write')
    ],
    declarations: 'override DECISION_COUNT: u32;',
    body: /* wgsl */ `
  let decision = selectedDecisions[selectedDecisionsOffset + index];
  var identity = 0xffffffffu;
  if (decision < DECISION_COUNT) {
    identity = candidateIds[candidateIdsOffset + decision];
  }
  selectedDecisionIds[selectedDecisionIdsOffset + index] = identity;`
  });
}
