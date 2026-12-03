// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandNode,
  type GPUCommandNodeProducer,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPURobustFacilityChoice,
  type GPURobustFacilityChoiceOutput,
  type GPURobustFacilityChoiceStatus,
  validateRobustFacilityChoiceDeviceLimits
} from '../gpu-robust-facility-choice';
import {
  ROBUST_FACILITY_CHOICE_INFEASIBILITY_NODE_COUNT,
  ROBUST_FACILITY_CHOICE_NODE_COUNT
} from '../robust-facility-kernels';
import {
  GPU_ROBUST_FACILITY_CHOICE_MAXIMUM_DECISION_COUNT,
  GPU_ROBUST_FACILITY_CHOICE_MAXIMUM_SCENARIO_COUNT
} from '../robust-facility-parameters';
import {
  buildFacilityScenarioCosts,
  buildFacilityScenarioIdentityNode,
  buildFacilityScenarioPublicationNode
} from './facility-scenario-kernels';
import {
  FACILITY_SCENARIO_EVALUATION_ID,
  GPU_FACILITY_SCENARIO_MAXIMUM_DEMAND_COUNT,
  GPU_FACILITY_SCENARIO_MAXIMUM_FACILITY_COUNT,
  GPU_FACILITY_SCENARIO_MAXIMUM_SELECT_COUNT,
  GPU_FACILITY_SCENARIO_MAXIMUM_TERM_COUNT
} from './facility-scenario-parameters';

/** Reuses a decision-major cost table, including all original float32 encodings. */
export type GPUFacilityScenarioCostSource = {
  readonly kind: 'costs';
  readonly costs: GraphDataView<'float32'>;
  /** When true, a +Infinity cell excludes its entire decision. Defaults to false. */
  readonly allowInfeasibleCosts?: boolean;
  /** When supplied, one uint32 word whose value must be exactly 1 to permit ranking. */
  readonly costsComplete?: GraphDataView<'uint32'>;
  /** Optional one-word certificate for the demand used upstream to produce the supplied costs. */
  readonly demandComplete?: GraphDataView<'uint32'>;
};

/** Uncapacitated weighted demand over fixed facility-to-demand travel costs. */
export type GPUFacilityScenarioDemandSource = {
  readonly kind: 'demand';
  readonly facilityCount: number;
  readonly selectCount: number;
  readonly demandCount: number;
  /** decisionCount * selectCount uint32 facility row indices, distinct within each decision. */
  readonly selectedFacilities: GraphDataView<'uint32'>;
  /** facilityCount * demandCount float32 costs, at facilityRow * demandCount + demandRow. */
  readonly travelCosts: GraphDataView<'float32'>;
  /** scenarioCount * demandCount float32 weights, at scenario * demandCount + demandRow. */
  readonly demand: GraphDataView<'float32'>;
  /** Optional one-word uint32 certificates for travel costs and demand; only 1 certifies. */
  readonly costsComplete?: GraphDataView<'uint32'>;
  readonly demandComplete?: GraphDataView<'uint32'>;
};

/** Scalar uint32 results, overwritten on each submission. */
export type GPUFacilityScenarioEvaluationStatus = GPURobustFacilityChoiceStatus & {
  /** One if any supplied upstream certificate differs from 1. */
  readonly inputIncomplete: GraphDataView<'uint32'>;
};

export type GPUFacilityScenarioEvaluationOutput = Omit<GPURobustFacilityChoiceOutput, 'status'> & {
  /** The decision-major matrix passed to the selector. Available for diagnostics on incomplete runs. */
  readonly costs: GraphDataView<'float32'>;
  /** Three candidateIds in selector objective order, or 0xffffffff on incomplete runs. */
  readonly selectedDecisionIds: GraphDataView<'uint32'>;
  readonly status: GPUFacilityScenarioEvaluationStatus;
};

export type GPUFacilityScenarioEvaluationProps = {
  readonly id?: string;
  readonly decisionCount: number;
  readonly scenarioCount: number;
  /** One opaque uint32 identity per decision row. The row order breaks objective ties. */
  readonly candidateIds: GraphDataView<'uint32'>;
  /** When supplied, only a one-word uint32 certificate with value 1 permits ranking. */
  readonly candidatesComplete?: GraphDataView<'uint32'>;
  readonly scenario: GPUFacilityScenarioCostSource | GPUFacilityScenarioDemandSource;
  /** Use getGPURobustFacilityChoiceParameterValues to pack the replayable risk level. */
  readonly parameters: GraphDataView<'float32'>;
  readonly output: GPUFacilityScenarioEvaluationOutput;
};

type NamedViews = Record<string, GraphDataView | undefined>;
type NamedViewShape = readonly [
  name: string,
  view: GraphDataView,
  format: 'float32' | 'uint32',
  length: number
];

const STATUS_FIELDS = ['complete', 'invalidCount', 'inputIncomplete'] as const;

/**
 * Ranks candidate facility sets by expected cost, minimax regret and empirical upper-tail CVaR.
 * Each generated cost sums demand times the cheapest reachable selected facility's travel cost.
 * The nearest-site scan is bounded by selectCount, and a published segmented reduction sums demand
 * contributions in a fixed float32 tree. Both routes use GPURobustFacilityChoice for ranking.
 *
 * Compile-time: source kind, counts, packed view shapes, presence of certificates and the
 * supplied-cost infeasibility policy.
 * Per-frame: facility rows, candidate IDs, costs, demand, alpha and certificate contents.
 * Demand and travel costs accept zero or positive normal float32 values up to 2^59. Positive
 * infinity denotes unreachable travel. Unreachable positive demand publishes an infinite cell
 * and excludes its decision from all objectives. Malformed used inputs, invalid facility rows
 * and generated cell sums above 2^118 produce NaN cost cells and invalidate ranking. Costs at
 * zero-weight rows are unread and subnormal products become zero. The output matrix remains
 * diagnostic on incomplete runs. Set scenario.allowInfeasibleCosts to read a generated matrix
 * as supplied costs with the same decision exclusions. Inspect status.complete before using rankings.
 */
export class GPUFacilityScenarioEvaluation implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: GPUFacilityScenarioEvaluationProps;
  private readonly allowInfeasibleCosts: boolean;
  private readonly inputViews: NamedViews;
  private readonly outputViews: NamedViews;

  constructor(props: GPUFacilityScenarioEvaluationProps) {
    const input = captureConstructionFields(props, [
      'id',
      'decisionCount',
      'scenarioCount',
      'candidateIds',
      'candidatesComplete',
      'scenario',
      'parameters',
      'output'
    ]);
    const id = input.id ?? FACILITY_SCENARIO_EVALUATION_ID;
    this.id = id;
    const scenario = captureScenarioSource(id, input.scenario);
    this.allowInfeasibleCosts = scenario.kind === 'demand' || scenario.allowInfeasibleCosts === true;
    validateRequirement(
      id,
      typeof input.output === 'object' && input.output !== null,
      'output must contain the caller-owned views'
    );
    const output = captureConstructionFields(input.output, [
      'costs',
      'scenarioMinimum',
      'regrets',
      'maximumRegret',
      'conditionalValueAtRisk',
      'expectedCost',
      'selectedDecisions',
      'selectedDecisionIds',
      'status'
    ]);
    validateRequirement(
      id,
      typeof output.status === 'object' && output.status !== null,
      'output.status must contain complete, invalidCount and inputIncomplete'
    );
    const status = captureWritableStatusFields(id, output.status, STATUS_FIELDS);
    this.props = {...input, scenario, output: {...output, status}};

    const {decisionCount, scenarioCount} = input;
    validateCapacity(
      id,
      'decisionCount',
      decisionCount,
      1,
      GPU_ROBUST_FACILITY_CHOICE_MAXIMUM_DECISION_COUNT
    );
    validateCapacity(
      id,
      'scenarioCount',
      scenarioCount,
      1,
      GPU_ROBUST_FACILITY_CHOICE_MAXIMUM_SCENARIO_COUNT
    );
    const cellCount = decisionCount * scenarioCount;
    const sourceShapes: NamedViewShape[] = [];
    if (scenario.kind === 'costs') {
      sourceShapes.push(['scenario.costs', scenario.costs, 'float32', cellCount]);
    } else {
      const {facilityCount, selectCount, demandCount} = scenario;
      validateCapacity(
        id,
        'scenario.facilityCount',
        facilityCount,
        1,
        GPU_FACILITY_SCENARIO_MAXIMUM_FACILITY_COUNT
      );
      validateCapacity(
        id,
        'scenario.selectCount',
        selectCount,
        1,
        Math.min(facilityCount, GPU_FACILITY_SCENARIO_MAXIMUM_SELECT_COUNT)
      );
      validateCapacity(
        id,
        'scenario.demandCount',
        demandCount,
        1,
        GPU_FACILITY_SCENARIO_MAXIMUM_DEMAND_COUNT
      );
      validateMaximumCount(
        id,
        'decisionCount * scenarioCount * scenario.demandCount',
        cellCount * demandCount,
        GPU_FACILITY_SCENARIO_MAXIMUM_TERM_COUNT
      );
      sourceShapes.push(
        [
          'scenario.selectedFacilities',
          scenario.selectedFacilities,
          'uint32',
          decisionCount * selectCount
        ],
        ['scenario.travelCosts', scenario.travelCosts, 'float32', facilityCount * demandCount],
        ['scenario.demand', scenario.demand, 'float32', scenarioCount * demandCount]
      );
    }
    if (scenario.demandComplete !== undefined) {
      sourceShapes.push(['scenario.demandComplete', scenario.demandComplete, 'uint32', 1]);
    }
    if (input.candidatesComplete !== undefined) {
      sourceShapes.push(['candidatesComplete', input.candidatesComplete, 'uint32', 1]);
    }
    if (scenario.costsComplete !== undefined) {
      sourceShapes.push(['scenario.costsComplete', scenario.costsComplete, 'uint32', 1]);
    }

    this.inputViews = validateNamedViews(id, [
      ['candidateIds', input.candidateIds, 'uint32', decisionCount],
      ['parameters', input.parameters, 'float32', 1],
      ...sourceShapes
    ]);
    const choiceViews = validateNamedViews(id, [
      ['output.scenarioMinimum', output.scenarioMinimum, 'float32', scenarioCount],
      ['output.regrets', output.regrets, 'float32', cellCount],
      ['output.maximumRegret', output.maximumRegret, 'float32', decisionCount],
      ['output.conditionalValueAtRisk', output.conditionalValueAtRisk, 'float32', decisionCount],
      ['output.expectedCost', output.expectedCost, 'float32', decisionCount],
      ['output.selectedDecisions', output.selectedDecisions, 'uint32', 3],
      ['output.status.complete', status.complete, 'uint32', 1],
      ['output.status.invalidCount', status.invalidCount, 'uint32', 1]
    ]);
    this.outputViews = {
      ...choiceViews,
      ...validateNamedViews(id, [
        ['output.costs', output.costs, 'float32', cellCount],
        ['output.selectedDecisionIds', output.selectedDecisionIds, 'uint32', 3],
        ['output.status.inputIncomplete', status.inputIncomplete, 'uint32', 1]
      ])
    };
    validateDisjointWritableViews(id, this.outputViews);
    validateGraphOutputsDisjointFromInputs(id, this.outputViews, this.inputViews);
    validateGraphOutputsDisjointFromInputs(id, choiceViews, {'output.costs': output.costs});
    validateWritableBuffersDisjointFromReadOnly(
      id,
      {'output.selectedDecisionIds': output.selectedDecisionIds},
      {'output.selectedDecisions': output.selectedDecisions}
    );

    this.estimatedCommandNodeCount =
      ROBUST_FACILITY_CHOICE_NODE_COUNT +
      2 +
      (scenario.kind === 'demand' ? 3 : 0) +
      (this.allowInfeasibleCosts ? ROBUST_FACILITY_CHOICE_INFEASIBILITY_NODE_COUNT : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {decisionCount, scenarioCount, scenario, parameters, output} = props;
    validateGraphChunkBindingRanges(graph, id, {...this.inputViews, ...this.outputViews});
    if (scenario.kind === 'demand') {
      const cellCount = decisionCount * scenarioCount;
      const scratchBytes = Math.max(cellCount + 1, cellCount * scenario.demandCount) * 4;
      const scratchName = 'decisionCount * scenarioCount * scenario.demandCount scratch';
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        scratchName,
        scratchBytes,
        'reduce decisionCount, scenarioCount or scenario.demandCount'
      );
      validateMaximumCount(
        id,
        `${scratchName} byteLength`,
        scratchBytes,
        graph.device.limits.maxBufferSize
      );
    }

    const selectorId = `${id}-choice`;
    validateRobustFacilityChoiceDeviceLimits(graph.device, selectorId, decisionCount, scenarioCount);
    const costsComplete = createTransientView(graph, `${id}-costs-complete`, 'uint32', 1);
    const {complete, invalidCount} = output.status;
    const selector = new GPURobustFacilityChoice({
      id: selectorId,
      decisionCount,
      scenarioCount,
      parameters,
      costs: output.costs,
      costsComplete,
      allowInfeasibleCosts: this.allowInfeasibleCosts,
      output: {...output, status: {complete, invalidCount}}
    });
    const choiceNodes = selector.getCommandNodes(graph);
    const source =
      scenario.kind === 'costs'
        ? {costs: scenario.costs, nodes: [], cellStatus: undefined}
        : buildFacilityScenarioCosts(graph, id, scenario, decisionCount, scenarioCount);

    return [
      ...source.nodes,
      buildFacilityScenarioPublicationNode(
        graph,
        id,
        props,
        source.costs,
        costsComplete,
        source.cellStatus
      ),
      ...choiceNodes,
      buildFacilityScenarioIdentityNode(graph, id, props)
    ];
  }
}

function captureScenarioSource(
  id: string,
  source: GPUFacilityScenarioEvaluationProps['scenario']
): GPUFacilityScenarioEvaluationProps['scenario'] {
  validateRequirement(
    id,
    typeof source === 'object' && source !== null,
    'scenario must supply the costs or demand source'
  );
  const kind = source.kind;
  validateRequirement(
    id,
    kind === 'costs' || kind === 'demand',
    'scenario.kind must be costs or demand'
  );
  if (kind === 'costs') {
    const supplied = captureConstructionFields(source, [
      'costs',
      'costsComplete',
      'demandComplete',
      'allowInfeasibleCosts'
    ]);
    validateRequirement(
      id,
      supplied.allowInfeasibleCosts === undefined || typeof supplied.allowInfeasibleCosts === 'boolean',
      'scenario.allowInfeasibleCosts must be a boolean'
    );
    return {kind, ...supplied};
  }
  return {
    kind,
    ...captureConstructionFields(source, [
      'facilityCount',
      'selectCount',
      'demandCount',
      'selectedFacilities',
      'travelCosts',
      'demand',
      'costsComplete',
      'demandComplete'
    ])
  };
}

function validateNamedViews(id: string, shapes: readonly NamedViewShape[]): NamedViews {
  const views: NamedViews = {};
  for (const [name, view, format, length] of shapes) {
    validateSinglePackedView(view, [format], {id, contributor: 'GPUFacilityScenarioEvaluation'}, name);
    validateViewLength(id, name, view, length);
    views[name] = view;
  }
  return views;
}
