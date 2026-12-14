// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort,
  GPUIterationStatusPort
} from '../../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateNetworkOptimizationBindings,
  validateNetworkOptimizationInputOutputBuffers
} from '../network-optimization-bindings';
import {validateNetworkOptimizationStatus} from '../network-optimization-status';
import {validateOptimizationCosts} from '../optimization-cost-completeness';
import {
  createCapacitatedPMedianNodes,
  getCapacitatedPMedianScratchLengths
} from './capacitated-p-median-nodes';
import {
  DEFAULT_MAXIMUM_ITERATIONS,
  DEFAULT_MAXIMUM_TRANSPORT_ITERATIONS,
  GPU_CAPACITATED_P_MEDIAN_LIMITS
} from './capacitated-p-median-parameters';
import {
  DEFAULT_MAXIMUM_UNSPLIT_ITERATIONS,
  MAXIMUM_UNSPLIT_ITERATIONS,
  getUnsplitSearchWordCount
} from './capacitated-p-median-unsplit';

const STATUS_FIELDS = [
  'complete',
  'invalidCount',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'approximation',
  'inputIncomplete'
] as const;

const UNSPLIT_SEARCH_STATUS_FIELDS = [
  'complete',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'approximation'
] as const;

export type GPUCapacitatedPMedianOutput = {
  /** One 0/1 uint32 flag per facility. All zero when no fractional incumbent is available. */
  selectedFacilities: GraphDataView<'uint32'>;
  /** Demand-major rows of assigned quantity quanta. All zero without an incumbent. */
  allocation: GraphDataView<'uint32'>;
  /** One uint32 objective in quantity quanta times cost quanta. 0xffffffff means no incumbent. */
  objective: GraphDataView<'uint32'>;
  /** One exact lower bound for the split and unsplit problems. 0xffffffff means no bound. */
  lowerBound: GraphDataView<'uint32'>;
  /** One absolute gap for the fractional model. 0xffffffff means no incumbent. */
  optimalityGap: GraphDataView<'uint32'>;
  /** Required with unsplitAssignments or unsplitSearch. Both scalars are missing without a witness. */
  unsplit?: {
    objective: GraphDataView<'uint32'>;
    /** Difference from the fractional lowerBound, even when the unsplit optimum is proved. */
    optimalityGap: GraphDataView<'uint32'>;
    /** Required with unsplitSearch. */
    search?: {
      /** One facility index per demand row. 0xffffffff for zero demand or without a witness. */
      assignments: GraphDataView<'uint32'>;
      /** One 0/1 flag per facility. All zero without a witness. */
      selectedFacilities: GraphDataView<'uint32'>;
      /** Distinct one-row uint32 views. Check the top-level status for invalid or incomplete inputs. */
      status: Required<
        Pick<GPUCompletenessStatusPort, 'complete'> &
          Pick<GPUApproximationStatusPort, 'approximation'> &
          Pick<GPUIterationStatusPort, 'iterationCount' | 'converged' | 'iterationLimitReached'>
      >;
    };
  };
  /** Every field is a distinct one-row uint32 view. */
  status: Required<
    Pick<GPUCompletenessStatusPort, 'complete'> &
      Pick<GPUApproximationStatusPort, 'approximation'> &
      Pick<GPUInvalidStatusPort, 'invalidCount'> &
      Pick<GPUIterationStatusPort, 'iterationCount' | 'converged' | 'iterationLimitReached'>
  > & {inputIncomplete: GraphDataView<'uint32'>};
};

export type GPUCapacitatedPMedianProps = {
  id?: string;
  selectCount: number;
  /** Demand-major costs in integer quanta per unit of demand. 0xffffffff is unreachable. */
  costs: GraphDataView<'uint32'>;
  /** One quantity in integer quanta per demand row. */
  demand: GraphDataView<'uint32'>;
  /** One capacity in the same quantity quanta per facility. */
  capacities: GraphDataView<'uint32'>;
  /** Optional one 0/1 flag per facility. Exactly selectCount flags must be set. */
  fixedFacilities?: GraphDataView<'uint32'>;
  /** Optional unsplit incumbent with one facility index per positive-demand row. */
  unsplitAssignments?: GraphDataView<'uint32'>;
  /** Opt-in reference search. Budget in search steps, default 4096, range 0–16384. */
  unsplitSearch?: {maximumIterations?: number};
  /** Optional prior cost completeness witness. Zero suppresses both incumbents and bounds. */
  costsComplete?: GraphDataView<'uint32'>;
  /** Optional travel horizon witness. A globally certified result requires +Infinity. */
  costLimit?: GraphDataView<'float32'>;
  /** Joint search rounds, default 12. Fixed facility sets need only one transportation solve. */
  maximumIterations?: number;
  /** Successive shortest paths per solve, default 64. Zero allows only the reachability check. */
  transport?: {maximumIterations?: number};
  output: GPUCapacitatedPMedianOutput;
};

/**
 * Reference-tier fractional capacitated p-median with an integer-certified lower bound.
 *
 * For any fixed open set, a minimum-cost flow solves the transportation LP with integer data.
 * For joint selection, the GPU checks candidate sets from a Lagrangian relaxation of demand
 * equalities. Its per-facility subproblems retain capacities and demand-specific arc limits.
 * Every dual value is a lower bound, including when the subgradient budget runs out. The best
 * feasible transportation plan, demand-balanced relaxed allocation or verified unsplit assignment
 * supplies the fractional upper bound. An optional verified unsplit assignment also reports its
 * own objective and gap against the same lower bound. Opt-in unsplitSearch uses the fractional
 * trial's preferred site set and lower bound to start a bounded depth-first search. Its witness
 * and status are published separately from the fractional result.
 *
 * Choose the quantity and cost quanta upstream. The certificate applies to the encoded model.
 * Compile-time controls are view shapes, selectCount, the iteration budgets and optional port presence.
 * All input view contents are per-frame. The graph owns scratch and rewrites all caller outputs.
 *
 * complete and converged certify a zero fractional gap or a fully solved fixed-set LP
 * (including proved infeasibility). Approximation marks a fractional incumbent without a proof.
 * iterationLimitReached means valid costs and a budget exit without a proof.
 * invalidCount is one for invalid problem contents. An infeasible supplied unsplit assignment
 * withholds only its own scalars. A supplied incomplete cost witness sets inputIncomplete and
 * withholds all results, including the lower bound.
 * Unsplit search complete and converged certify optimality with a witness, or infeasibility
 * without one. Infeasibility requires exhaustion of all facility sets and assignment branches.
 * An unsplit budget exit sets iterationLimitReached and publishes the best witness, if any.
 */
export class GPUCapacitatedPMedian implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: GPUCapacitatedPMedianProps;
  private readonly roundCount: number;
  private readonly transportIterationLimit: number;
  private readonly unsplitIterationLimit: number | undefined;

  constructor(originalProps: GPUCapacitatedPMedianProps) {
    const snapshot = captureConstructionFields(originalProps, [
      'id',
      'selectCount',
      'costs',
      'demand',
      'capacities',
      'fixedFacilities',
      'unsplitAssignments',
      'unsplitSearch',
      'costsComplete',
      'costLimit',
      'maximumIterations',
      'transport',
      'output'
    ]);
    const id = snapshot.id ?? 'capacitated-p-median';
    this.id = id;
    const {unsplitSearch} = snapshot;
    validateRequirement(
      id,
      unsplitSearch === undefined ||
        (typeof unsplitSearch === 'object' &&
          unsplitSearch !== null &&
          !Array.isArray(unsplitSearch)),
      'unsplitSearch must be an options object with optional maximumIterations'
    );
    validateRequirement(id, Boolean(snapshot.output), 'output must supply the result views');
    const output = captureConstructionFields(snapshot.output, [
      'selectedFacilities',
      'allocation',
      'objective',
      'lowerBound',
      'optimalityGap',
      'unsplit',
      'status'
    ]);
    validateRequirement(
      id,
      Boolean(output.status),
      'output.status must supply all seven scalar views'
    );
    const unsplit =
      output.unsplit &&
      captureConstructionFields(output.unsplit, ['objective', 'optimalityGap', 'search']);
    const search =
      unsplit?.search &&
      captureConstructionFields(unsplit.search, ['assignments', 'selectedFacilities', 'status']);
    if (search) {
      validateRequirement(
        id,
        Boolean(search.status),
        'output.unsplit.search.status must supply all five scalar views'
      );
    }
    const props = Object.freeze({
      ...snapshot,
      transport:
        snapshot.transport && captureConstructionFields(snapshot.transport, ['maximumIterations']),
      unsplitSearch:
        unsplitSearch && captureConstructionFields(unsplitSearch, ['maximumIterations']),
      output: Object.freeze({
        ...output,
        status: captureWritableStatusFields(id, output.status, STATUS_FIELDS),
        unsplit:
          unsplit &&
          Object.freeze({
            ...unsplit,
            search:
              search &&
              Object.freeze({
                ...search,
                status: captureWritableStatusFields(
                  id,
                  search.status,
                  UNSPLIT_SEARCH_STATUS_FIELDS,
                  'output.unsplit.search.status'
                )
              })
          })
      })
    });
    this.props = props;

    validateRequirement(
      id,
      Boolean(props.unsplitSearch) === Boolean(props.output.unsplit?.search),
      'unsplitSearch and output.unsplit.search must be supplied together'
    );
    validateRequirement(
      id,
      Boolean(props.unsplitAssignments || props.unsplitSearch) === Boolean(props.output.unsplit),
      'unsplitAssignments and output.unsplit must be supplied together unless unsplitSearch is enabled'
    );

    // Check formats and existence before deriving shape-dependent lengths.
    const identity = {id, contributor: 'GPUCapacitatedPMedian'};
    const {inputs, outputs} = getCallerViews(props);
    const requiredViews = {
      costs: props.costs,
      demand: props.demand,
      capacities: props.capacities,
      ...outputs
    };
    for (const [name, view] of Object.entries(requiredViews)) {
      validateSinglePackedView(view, ['uint32'], identity, name);
    }
    for (const [name, view] of [
      ['fixedFacilities', props.fixedFacilities],
      ['unsplitAssignments', props.unsplitAssignments]
    ] as const) {
      if (view !== undefined) validateSinglePackedView(view, ['uint32'], identity, name);
    }
    validateOptimizationCosts(id, props);

    const demandCount = props.demand.length;
    const facilityCount = props.capacities.length;
    const limits = GPU_CAPACITATED_P_MEDIAN_LIMITS;
    validateCapacity(id, 'demand rows', demandCount, 1, limits.maximumDemandCount);
    validateCapacity(id, 'capacities rows', facilityCount, 1, limits.maximumFacilityCount);
    validateCapacity(id, 'selectCount', props.selectCount, 1, facilityCount);
    const pairCount = demandCount * facilityCount;
    validateMaximumCount(
      id,
      'demand rows + capacities rows + costs rows (transport edges)',
      demandCount + facilityCount + pairCount,
      limits.maximumTransportEdgeCount
    );
    validateViewLength(id, 'costs', props.costs, pairCount);
    if (props.fixedFacilities) {
      validateViewLength(id, 'fixedFacilities', props.fixedFacilities, facilityCount);
    }
    if (props.unsplitAssignments) {
      validateViewLength(id, 'unsplitAssignments', props.unsplitAssignments, demandCount);
    }
    const outputLengths: Readonly<Record<string, number | undefined>> = {
      'output.selectedFacilities': facilityCount,
      'output.allocation': pairCount,
      'output.unsplit.search.assignments': demandCount,
      'output.unsplit.search.selectedFacilities': facilityCount
    };
    for (const [name, view] of Object.entries(outputs)) {
      const length = outputLengths[name] ?? 1;
      validateViewLength(id, name, view, length);
    }
    validateNetworkOptimizationStatus(id, Object.values(outputs));
    validateNetworkOptimizationInputOutputBuffers(
      id,
      Object.values(outputs),
      Object.values(inputs)
    );

    const maximumIterations = props.maximumIterations ?? DEFAULT_MAXIMUM_ITERATIONS;
    this.transportIterationLimit =
      props.transport?.maximumIterations ?? DEFAULT_MAXIMUM_TRANSPORT_ITERATIONS;
    validateCapacity(id, 'maximumIterations', maximumIterations, 1, limits.maximumIterations);
    validateCapacity(
      id,
      'transport.maximumIterations',
      this.transportIterationLimit,
      0,
      limits.maximumTransportIterations
    );
    if (props.unsplitSearch) {
      this.unsplitIterationLimit =
        props.unsplitSearch.maximumIterations ?? DEFAULT_MAXIMUM_UNSPLIT_ITERATIONS;
      validateCapacity(
        id,
        'unsplitSearch.maximumIterations',
        this.unsplitIterationLimit,
        0,
        MAXIMUM_UNSPLIT_ITERATIONS
      );
    }
    this.roundCount =
      props.fixedFacilities || props.selectCount === facilityCount ? 1 : maximumIterations;
    // Initialize the problem and dispatches, then publish the allocation and status.
    this.estimatedCommandNodeCount =
      4 +
      5 * this.roundCount +
      Number(Boolean(props.unsplitAssignments)) +
      (props.unsplitSearch ? 3 : Number(Boolean(props.output.unsplit)));
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {inputs, outputs} = getCallerViews(props);
    validateNetworkOptimizationBindings(graph, id, {...inputs, ...outputs});
    const lengths = getCapacitatedPMedianScratchLengths(
      props.demand.length,
      props.capacities.length,
      this.roundCount
    );
    for (const [name, wordCount] of Object.entries(lengths)) {
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        wordCount * Uint32Array.BYTES_PER_ELEMENT,
        'reduce demand or facility rows'
      );
    }
    if (this.unsplitIterationLimit !== undefined) {
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        'unsplit search scratch',
        getUnsplitSearchWordCount(props.demand.length) * Uint32Array.BYTES_PER_ELEMENT,
        'reduce demand rows'
      );
    }
    return createCapacitatedPMedianNodes(
      graph,
      id,
      props,
      this.roundCount,
      this.transportIterationLimit,
      this.unsplitIterationLimit,
      lengths
    );
  }
}

function getCallerViews(props: GPUCapacitatedPMedianProps) {
  const {output} = props;
  const search = output.unsplit?.search;
  return {
    inputs: {
      costs: props.costs,
      demand: props.demand,
      capacities: props.capacities,
      fixedFacilities: props.fixedFacilities,
      unsplitAssignments: props.unsplitAssignments,
      costsComplete: props.costsComplete,
      costLimit: props.costLimit
    },
    outputs: {
      'output.selectedFacilities': output.selectedFacilities,
      'output.allocation': output.allocation,
      'output.objective': output.objective,
      'output.lowerBound': output.lowerBound,
      'output.optimalityGap': output.optimalityGap,
      ...(output.unsplit && {
        'output.unsplit.objective': output.unsplit.objective,
        'output.unsplit.optimalityGap': output.unsplit.optimalityGap
      }),
      ...(search && {
        'output.unsplit.search.assignments': search.assignments,
        'output.unsplit.search.selectedFacilities': search.selectedFacilities,
        'output.unsplit.search.status.complete': search.status.complete,
        'output.unsplit.search.status.iterationCount': search.status.iterationCount,
        'output.unsplit.search.status.converged': search.status.converged,
        'output.unsplit.search.status.iterationLimitReached': search.status.iterationLimitReached,
        'output.unsplit.search.status.approximation': search.status.approximation
      }),
      'output.status.complete': output.status.complete,
      'output.status.invalidCount': output.status.invalidCount,
      'output.status.iterationCount': output.status.iterationCount,
      'output.status.converged': output.status.converged,
      'output.status.iterationLimitReached': output.status.iterationLimitReached,
      'output.status.approximation': output.status.approximation,
      'output.status.inputIncomplete': output.status.inputIncomplete
    }
  };
}
