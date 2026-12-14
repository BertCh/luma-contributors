// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUNetworkCostMatrixResult} from '../../analysis-core/contracts/network-cost-matrix-result';
import type {
  GPUApproximationStatusPort,
  GPUCompletenessStatusPort,
  GPUIterationStatusPort
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateNetworkViewBindings, validateNetworkWritableViews} from '../network-view-utils';
import {getStopTourNodes} from './stop-tour-nodes';
import {
  getStopTourReductionLevels,
  resolveGPUStopTourOptions,
  STOP_TOUR_DEFAULT_ID,
  STOP_TOUR_OPERATION,
  STOP_TOUR_RECORD_WORD_COUNT,
  STOP_TOUR_STATE_WORD_COUNT,
  type GPUNetworkStopTourMethod
} from './stop-tour-parameters';

// The status publication binds state, cost, validity and the five named status words.
const STOP_TOUR_PUBLICATION_BINDING_COUNT = 8;

/** Named, one-row status destinations for both execution methods. */
export type GPUNetworkStopTourStatus = Required<
  GPUApproximationStatusPort & GPUCompletenessStatusPort & GPUIterationStatusPort
>;

/** Caller-owned fixed-size destinations. */
export type GPUNetworkStopTourOutput = {
  /** Matrix stop row at each ordered position, or all 0xffffffff on failure. */
  stopRows: GraphDataView<'uint32'>;
  /** Caller stop ID at each position, falling back to the corresponding network node row. */
  sourceStopIds: GraphDataView<'uint32'>;
  /** CSR node row at each position. Consecutive rows are the endpoints of one directed leg. */
  stopNodes: GraphDataView<'uint32'>;
  /** One rounded tour cost, +Infinity for an absent tour or an overflowing float32 total. */
  cost: GraphDataView<'float32'>;
  /** One when a feasible tour was found. Zero means all three per-position outputs contain 0xffffffff. */
  validity: GraphDataView<'uint32'>;
  /**
   * complete certifies the exact matrix optimum or exact infeasibility, given any supplied
   * source certificates. converged means exact completion or a 2-opt pass found no
   * improving feasible reversal. iterationCount counts evaluated 2-opt passes, including
   * the last unsuccessful pass. iterationLimitReached marks an exhausted 2-opt budget.
   * approximation is one in two-opt mode.
   */
  status: GPUNetworkStopTourStatus;
};

/** Properties for {@link GPUNetworkStopTour}. */
export type GPUNetworkStopTourProps = {
  id?: string;
  /**
   * Square, compact cost-matrix result with one start per row, no startRows map, and matching
   * startNodes and targetNodes in stop-row order. Row zero is the fixed start and the last
   * row is the fixed end. Multiple stops can occupy the same CSR node. A matrix costLimit
   * restricts the available legs as represented in values. Either physical direction is supported.
   */
  matrix: GPUNetworkCostMatrixResult;
  /** Optional caller stop identities, one per matrix row. */
  stopIds?: GraphDataView<'uint32'>;
  /** Exact by default. Explicitly select 'two-opt' for a larger matrix. */
  method?: GPUNetworkStopTourMethod;
  /** Optional permutation of matrix rows with fixed endpoints. Defaults to stop-row order. */
  initialOrder?: GraphDataView<'uint32'>;
  /** 2-opt passes, including a possible final no-improvement pass. Defaults to eight. */
  maximumIterations?: number;
  output: GPUNetworkStopTourOutput;
};

export const STOP_TOUR_STATUS_FIELDS = [
  'complete',
  'converged',
  'iterationCount',
  'iterationLimitReached',
  'approximation'
] as const;

function snapshotStopTourProps(props: GPUNetworkStopTourProps) {
  const snapshot = captureConstructionFields(props, [
    'id',
    'matrix',
    'stopIds',
    'method',
    'initialOrder',
    'maximumIterations',
    'output'
  ]);
  const id = snapshot.id ?? STOP_TOUR_DEFAULT_ID;
  validateRequirement(
    id,
    snapshot.matrix != null,
    'matrix must supply a compact square cost matrix'
  );
  validateRequirement(
    id,
    snapshot.output != null,
    'output must supply the caller-owned destinations'
  );
  const matrix = captureConstructionFields(snapshot.matrix, [
    'values',
    'rowCount',
    'columnCount',
    'startNodes',
    'startRows',
    'startsPerRow',
    'targetNodes',
    'direction',
    'converged',
    'iterationLimitReached',
    'sourceComplete',
    'costLimit'
  ]);
  const output = captureConstructionFields(snapshot.output, [
    'stopRows',
    'sourceStopIds',
    'stopNodes',
    'cost',
    'validity',
    'status'
  ]);
  validateRequirement(
    id,
    output.status != null,
    'output.status must supply all five status destinations'
  );
  return Object.freeze({
    ...snapshot,
    matrix,
    output: Object.freeze({
      ...output,
      status: captureWritableStatusFields(id, output.status, STOP_TOUR_STATUS_FIELDS)
    })
  });
}

/**
 * Reference-tier fixed-end stop ordering over a resident directed cost matrix.
 *
 * Compile-time: matrix shape and direction, method, iteration budget and optional views.
 * Per-frame: matrix values, stop axes, search status, stop IDs and seed order. Supplied
 * matrix convergence and source certificates must be one and its iteration limit flag must
 * be zero. Mismatched axes, reserved node row 0xffffffff, or a malformed seed
 * suppress the result. Negative or nonfinite cost entries are impassable.
 *
 * Exact mode has at most ten interior stops and uses subset dynamic programming. Equal-cost
 * tours are ordered lexicographically by matrix row. 2-opt evaluates the whole directed route
 * for each interior reversal. A strict improvement wins, with ties resolved by increasing
 * (first position, last position). An infeasible seed can be repaired by one feasible reversal.
 * Both methods compare exact sums of the supplied float32 arc values.
 */
export class GPUNetworkStopTour implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: ReturnType<typeof snapshotStopTourProps>;
  readonly method: GPUNetworkStopTourMethod;
  readonly maximumIterations: number;
  readonly estimatedCommandNodeCount: number;

  constructor(originalProps: GPUNetworkStopTourProps) {
    const props = snapshotStopTourProps(originalProps);
    const id = props.id ?? STOP_TOUR_DEFAULT_ID;
    const identity = {id, contributor: STOP_TOUR_OPERATION};
    const {matrix, output} = props;
    const stopCount = matrix.rowCount;
    const {method, maximumIterations} = resolveGPUStopTourOptions(
      id,
      stopCount,
      props.method,
      props.maximumIterations,
      props.initialOrder !== undefined
    );
    validateRequirement(
      id,
      matrix.columnCount === stopCount,
      'matrix.columnCount must equal matrix.rowCount'
    );
    validateRequirement(
      id,
      matrix.startsPerRow === 1 && matrix.startRows === undefined,
      'matrix.startsPerRow must be 1 and matrix.startRows must be omitted'
    );
    validateRequirement(
      id,
      matrix.direction === 'start-to-target' || matrix.direction === 'target-to-start',
      "matrix.direction must be 'start-to-target' or 'target-to-start'"
    );
    for (const [name, view, length] of [
      ['matrix.values', matrix.values, stopCount * stopCount],
      ['output.cost', output.cost, 1]
    ] as const) {
      validateSinglePackedView(view, ['float32'], identity, name);
      validateViewLength(id, name, view, length);
    }
    if (matrix.costLimit !== undefined) {
      validateSinglePackedView(matrix.costLimit, ['float32'], identity, 'matrix.costLimit');
      validateViewLength(id, 'matrix.costLimit', matrix.costLimit, 1);
    }
    for (const [name, view, length, optional] of [
      ['matrix.startNodes', matrix.startNodes, stopCount, false],
      ['matrix.targetNodes', matrix.targetNodes, stopCount, false],
      ['matrix.converged', matrix.converged, 1, true],
      ['matrix.iterationLimitReached', matrix.iterationLimitReached, 1, true],
      ['matrix.sourceComplete', matrix.sourceComplete, 1, true],
      ['stopIds', props.stopIds, stopCount, true],
      ['initialOrder', props.initialOrder, stopCount, true],
      ['output.stopRows', output.stopRows, stopCount, false],
      ['output.sourceStopIds', output.sourceStopIds, stopCount, false],
      ['output.stopNodes', output.stopNodes, stopCount, false],
      ['output.validity', output.validity, 1, false],
      ...STOP_TOUR_STATUS_FIELDS.map(
        name => [`output.status.${name}`, output.status[name], 1, false] as const
      )
    ] as const) {
      if (optional && view === undefined) continue;
      validateRequirement(
        id,
        view !== undefined,
        `${name} must be a packed uint32 view of ${length} rows`
      );
      validateSinglePackedView(view, ['uint32'], identity, name);
      validateViewLength(id, name, view, length);
    }
    validateNetworkWritableViews(id, output, [
      {
        outputs: {
          stopRows: output.stopRows,
          sourceStopIds: output.sourceStopIds,
          stopNodes: output.stopNodes
        }
      },
      {outputs: {cost: output.cost, validity: output.validity, status: output.status}}
    ]);
    validateGraphOutputsDisjointFromInputs(
      id,
      {
        'output.stopRows': output.stopRows,
        'output.sourceStopIds': output.sourceStopIds,
        'output.stopNodes': output.stopNodes,
        'output.cost': output.cost,
        'output.validity': output.validity,
        ...Object.fromEntries(
          STOP_TOUR_STATUS_FIELDS.map(name => [`output.status.${name}`, output.status[name]])
        )
      },
      {
        'matrix.values': matrix.values,
        'matrix.startNodes': matrix.startNodes,
        'matrix.targetNodes': matrix.targetNodes,
        'matrix.converged': matrix.converged,
        'matrix.iterationLimitReached': matrix.iterationLimitReached,
        'matrix.sourceComplete': matrix.sourceComplete,
        'matrix.costLimit': matrix.costLimit,
        stopIds: props.stopIds,
        initialOrder: props.initialOrder
      }
    );
    this.id = id;
    this.props = props;
    this.method = method;
    this.maximumIterations = maximumIterations;
    this.estimatedCommandNodeCount =
      Number(matrix.iterationLimitReached !== undefined) +
      (method === 'exact'
        ? stopCount + 3
        : 3 + maximumIterations * (getStopTourReductionLevels(stopCount).length + 1));
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(graph: GPUCommandGraph<Parameters>): GPUCommandNode<Parameters>[] {
    validateMaximumCount(
      this.id,
      'status publication storage bindings',
      STOP_TOUR_PUBLICATION_BINDING_COUNT,
      graph.device.limits.maxStorageBuffersPerShaderStage,
      'maxStorageBuffersPerShaderStage'
    );
    const {matrix, output, stopIds, initialOrder} = this.props;
    const stopCount = matrix.rowCount;
    const levels =
      this.method === 'two-opt' && this.maximumIterations > 0
        ? getStopTourReductionLevels(stopCount)
        : [];
    const recordCount =
      this.method === 'exact'
        ? (1 << (stopCount - 2)) * (stopCount - 1)
        : levels.reduce((total, count) => total + count, 0);
    validateNetworkViewBindings(
      this.id,
      graph,
      [
        matrix.values,
        matrix.startNodes,
        matrix.targetNodes,
        matrix.converged,
        matrix.iterationLimitReached,
        matrix.sourceComplete,
        stopIds,
        initialOrder,
        output.stopRows,
        output.sourceStopIds,
        output.stopNodes,
        output.cost,
        output.validity,
        ...Object.values(output.status)
      ],
      {
        'tour state': (STOP_TOUR_STATE_WORD_COUNT + stopCount) * 4,
        'tour records': recordCount * STOP_TOUR_RECORD_WORD_COUNT * 4,
        ...(levels.length > 0 ? {'dispatch gate': 12 * levels.length} : {})
      }
    );
    return getStopTourNodes(graph, this, recordCount, levels);
  }
}
