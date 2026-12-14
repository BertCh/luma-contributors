// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {ROBUST_FACILITY_COST_WORKGROUP_BYTES} from './robust-facility-cost-sums';
import {
  getRobustFacilityChoiceNodes,
  ROBUST_FACILITY_CHOICE_INFEASIBILITY_NODE_COUNT,
  ROBUST_FACILITY_CHOICE_KERNEL_BINDING_COUNT,
  ROBUST_FACILITY_CHOICE_NODE_COUNT,
  ROBUST_FACILITY_CHOICE_REDUCTION_WIDTH
} from './robust-facility-kernels';
import {
  GPU_ROBUST_FACILITY_CHOICE_MAXIMUM_DECISION_COUNT,
  GPU_ROBUST_FACILITY_CHOICE_MAXIMUM_SCENARIO_COUNT,
  ROBUST_FACILITY_CHOICE_ID
} from './robust-facility-parameters';

/** One-row uint32 views rewritten on every submission. */
export type GPURobustFacilityChoiceStatus = Readonly<
  Required<GPUCompletenessStatusPort & GPUInvalidStatusPort>
>;

/** Packed caller-owned destinations. An incomplete run publishes NaN in all float outputs. */
export type GPURobustFacilityChoiceOutput = {
  /** Minimum cost among eligible decisions, one row per scenario. */
  readonly scenarioMinimum: GraphDataView<'float32'>;
  /** Cost minus scenarioMinimum, in the same decision-major order as costs. */
  readonly regrets: GraphDataView<'float32'>;
  /** Largest scenario regret for each decision. */
  readonly maximumRegret: GraphDataView<'float32'>;
  /** Upper-tail CVaR of scenario costs for each decision. */
  readonly conditionalValueAtRisk: GraphDataView<'float32'>;
  /** Arithmetic mean of scenario costs for each decision. */
  readonly expectedCost: GraphDataView<'float32'>;
  /** Three decision indices in GPU_ROBUST_FACILITY_CHOICE_SELECTION order, or 0xffffffff. */
  readonly selectedDecisions: GraphDataView<'uint32'>;
  /** complete certifies the ranking. invalidCount counts malformed costs, excluding opted-in +Infinity. */
  readonly status: GPURobustFacilityChoiceStatus;
};

export type GPURobustFacilityChoiceProps = {
  readonly id?: string;
  readonly decisionCount: number;
  readonly scenarioCount: number;
  /** Packed zero or normal float32 costs at decision * scenarioCount + scenario. Lower is better. */
  readonly costs: GraphDataView<'float32'>;
  /** One float32 alpha in [0, 1) from getGPURobustFacilityChoiceParameterValues. */
  readonly parameters: GraphDataView<'float32'>;
  /** Optional upstream one-row uint32 certificate. When supplied, only 1 certifies the matrix. */
  readonly costsComplete?: GraphDataView<'uint32'>;
  /** Treat +Infinity as known infeasibility and exclude its entire decision row from ranking. */
  readonly allowInfeasibleCosts?: boolean;
  readonly output: GPURobustFacilityChoiceOutput;
};

const STATUS_FIELDS = ['complete', 'invalidCount'] as const;

/**
 * Selects the lowest-scoring supplied decision for minimax regret, upper-tail cost CVaR and
 * expected cost over equally probable scenarios. Each objective breaks exact float32 score ties
 * by lowest decision index. The scenario minima compare only the decisions supplied by the caller.
 * Use graph.add() to declare the fixed schedule. All inputs and outputs stay on the graph device.
 *
 * Compile-time: counts, view shapes, presence of the upstream certificate and allowInfeasibleCosts.
 * Per-frame: contents of costs, the alpha parameter and the upstream certificate. Costs can be signed with magnitude
 * in `[2^-126, GPU_ROBUST_FACILITY_CHOICE_MAXIMUM_ABSOLUTE_COST]` or zero and must share units
 * across scenarios. Subnormal result values become +0. Invalid cost cells, an invalid alpha or a
 * supplied certificate other than 1 invalidate the frame.
 * With allowInfeasibleCosts, positive infinity excludes its decision in every scenario.
 * Excluded decisions have NaN scores and regrets, and an empty eligible set clears complete.
 * Malformed cells still invalidate the frame, including cells in excluded rows.
 */
export class GPURobustFacilityChoice implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: GPURobustFacilityChoiceProps;

  constructor(props: GPURobustFacilityChoiceProps) {
    const input = captureConstructionFields(props, [
      'id',
      'decisionCount',
      'scenarioCount',
      'costs',
      'parameters',
      'costsComplete',
      'allowInfeasibleCosts'
    ]);
    this.id = input.id ?? ROBUST_FACILITY_CHOICE_ID;
    const suppliedOutput = props.output;
    validateRequirement(
      this.id,
      typeof suppliedOutput === 'object' && suppliedOutput !== null,
      'output must contain the caller-owned views'
    );
    const output = captureConstructionFields(suppliedOutput, [
      'scenarioMinimum',
      'regrets',
      'maximumRegret',
      'conditionalValueAtRisk',
      'expectedCost',
      'selectedDecisions',
      'status'
    ]);
    validateRequirement(
      this.id,
      typeof output.status === 'object' && output.status !== null,
      'output.status must contain complete and invalidCount'
    );
    const status = captureWritableStatusFields(this.id, output.status, STATUS_FIELDS);
    this.props = {...input, output: {...output, status}};
    const {id} = this;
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
    validateRequirement(
      id,
      input.allowInfeasibleCosts === undefined || typeof input.allowInfeasibleCosts === 'boolean',
      'allowInfeasibleCosts must be a boolean'
    );
    this.estimatedCommandNodeCount =
      ROBUST_FACILITY_CHOICE_NODE_COUNT +
      (input.allowInfeasibleCosts ? ROBUST_FACILITY_CHOICE_INFEASIBILITY_NODE_COUNT : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);

    const cellCount = decisionCount * scenarioCount;
    for (const [name, view, format, length] of [
      ['costs', input.costs, 'float32', cellCount],
      ['parameters', input.parameters, 'float32', 1],
      ['output.scenarioMinimum', output.scenarioMinimum, 'float32', scenarioCount],
      ['output.regrets', output.regrets, 'float32', cellCount],
      ['output.maximumRegret', output.maximumRegret, 'float32', decisionCount],
      ['output.conditionalValueAtRisk', output.conditionalValueAtRisk, 'float32', decisionCount],
      ['output.expectedCost', output.expectedCost, 'float32', decisionCount],
      ['output.selectedDecisions', output.selectedDecisions, 'uint32', 3],
      ['output.status.complete', status.complete, 'uint32', 1],
      ['output.status.invalidCount', status.invalidCount, 'uint32', 1]
    ] as const) {
      validateSinglePackedView(view, [format], `${id} ${name}`);
      validateViewLength(id, name, view, length);
    }
    if (input.costsComplete !== undefined) {
      validateSinglePackedView(input.costsComplete, ['uint32'], `${id} costsComplete`);
      validateViewLength(id, 'costsComplete', input.costsComplete, 1);
    }
    const outputViews = this.getOutputViews();
    validateDisjointWritableViews(id, outputViews);
    validateGraphOutputsDisjointFromInputs(id, outputViews, {
      costs: input.costs,
      parameters: input.parameters,
      costsComplete: input.costsComplete
    });
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {decisionCount, scenarioCount, costs, parameters, costsComplete} = props;
    const views = {costs, parameters, costsComplete, ...this.getOutputViews()};
    validateGraphChunkBindingRanges(graph, id, views);
    validateRobustFacilityChoiceDeviceLimits(graph.device, id, decisionCount, scenarioCount);
    return getRobustFacilityChoiceNodes(graph, id, props);
  }

  private getOutputViews(): Record<string, GraphDataView> {
    const {output} = this.props;
    return {
      'output.scenarioMinimum': output.scenarioMinimum,
      'output.regrets': output.regrets,
      'output.maximumRegret': output.maximumRegret,
      'output.conditionalValueAtRisk': output.conditionalValueAtRisk,
      'output.expectedCost': output.expectedCost,
      'output.selectedDecisions': output.selectedDecisions,
      'output.status.complete': output.status.complete,
      'output.status.invalidCount': output.status.invalidCount
    };
  }
}

/** @internal Preflights the selector before a composing contributor declares resources. */
export function validateRobustFacilityChoiceDeviceLimits(
  device: Device,
  id: string,
  decisionCount: number,
  scenarioCount: number
): void {
  const {limits} = device;
  const maximumScratchRows = Math.max(
    decisionCount * scenarioCount,
    3 * decisionCount,
    decisionCount + 1,
    scenarioCount + 1,
    4
  );
  const scratchBytes = maximumScratchRows * 4;
  validateGPUStorageBindingByteLength(
    device,
    id,
    'decisionCount and scenarioCount scratch',
    scratchBytes,
    'reduce decisionCount or scenarioCount'
  );
  validateMaximumCount(id, 'scratch byteLength', scratchBytes, limits.maxBufferSize);
  validateMaximumCount(
    id,
    'storage bindings per kernel',
    ROBUST_FACILITY_CHOICE_KERNEL_BINDING_COUNT,
    limits.maxStorageBuffersPerShaderStage
  );
  validateMaximumCount(
    id,
    'segmented reduction workgroupSize',
    ROBUST_FACILITY_CHOICE_REDUCTION_WIDTH,
    Math.min(limits.maxComputeWorkgroupSizeX, limits.maxComputeInvocationsPerWorkgroup)
  );
  validateMaximumCount(
    id,
    'cost accumulation workgroup storage bytes',
    ROBUST_FACILITY_COST_WORKGROUP_BYTES,
    limits.maxComputeWorkgroupStorageSize
  );
}
