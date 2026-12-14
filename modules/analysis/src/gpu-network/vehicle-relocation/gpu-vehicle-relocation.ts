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
  GPUCompletenessStatusPort,
  GPUStatusScalar
} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateNetworkViewBindings, validateNetworkWritableViews} from '../network-view-utils';
import {STOP_TOUR_RECORD_WORD_COUNT} from '../stop-tour/stop-tour-parameters';
import {getVehicleRelocationNodes} from './vehicle-relocation-nodes';
import {
  GPU_VEHICLE_RELOCATION_MAXIMUM_STOP_COUNT,
  GPU_VEHICLE_RELOCATION_MAXIMUM_VEHICLE_COUNT,
  RELOCATION_DEFAULT_ID,
  RELOCATION_OPERATION,
  RELOCATION_SCORING_BINDING_COUNT,
  RELOCATION_STATUS_FIELDS,
  getRelocationShape
} from './vehicle-relocation-parameters';

/** One-row status destinations. */
export type GPUVehicleRelocationStatus = Required<GPUCompletenessStatusPort> & {
  /** A value from GPUVehicleRelocationCode. */
  code: GPUStatusScalar;
};

/** Caller-owned, packed, fixed-size output destinations. */
export type GPUVehicleRelocationOutput = {
  /** Permutation of the customer matrix rows, grouped by vehicle. */
  customerRows: GraphDataView<'uint32'>;
  /** CSR offsets into customerRows, with one terminal offset. */
  routeOffsets: GraphDataView<'uint32'>;
  /** Exact unsigned load of each vehicle after the pass. */
  routeLoads: GraphDataView<'uint32'>;
  /** Total directed fleet cost, rounded to float32. Fleet totals can round to the same value after a move. */
  cost: GraphDataView<'float32'>;
  /** Winning candidate key, or 0xffffffff when no move is applied. */
  selectedMove: GraphDataView<'uint32'>;
  /** One when the pass returned a feasible fleet, with or without a move. */
  validity: GraphDataView<'uint32'>;
  /**
   * Rounded cost change per candidate (new cost minus old cost). The key is
   * sourcePosition * gapCount + routeOffsets[destinationVehicle] + destinationVehicle + localGap,
   * using the input offsets, with gapCount = customerCount + vehicleCount. The local gaps run
   * from before the first customer through after the last; an empty route has one gap.
   */
  candidateDelta: GraphDataView<'float32'>;
  /** One per candidate with different vehicles, sufficient capacity and passable new arcs. */
  candidateValidity: GraphDataView<'uint32'>;
  /** complete certifies one exhaustive, successful relocation pass. */
  status: GPUVehicleRelocationStatus;
};

/** Properties for a single pass of {@link GPUVehicleRelocation}. */
export type GPUVehicleRelocationProps = {
  id?: string;
  /**
   * Square compact cost matrix, with one start per row, no startRows and matching start and
   * target axes. Matrix row zero is the common depot. Either physical direction is supported.
   */
  matrix: GPUNetworkCostMatrixResult;
  /** All non-depot matrix rows, exactly once each, concatenated in vehicle order. */
  customerRows: GraphDataView<'uint32'>;
  /** Nondecreasing CSR offsets beginning at zero. Repeated offsets denote an empty vehicle. */
  routeOffsets: GraphDataView<'uint32'>;
  /** One unsigned capacity per vehicle, including any empty vehicles. */
  vehicleCapacities: GraphDataView<'uint32'>;
  /** One unsigned demand per non-depot matrix row, indexed by matrix row minus one. */
  customerDemands: GraphDataView<'uint32'>;
  output: GPUVehicleRelocationOutput;
};

function snapshotRelocationProps(props: GPUVehicleRelocationProps) {
  const captured = captureConstructionFields(props, [
    'id',
    'matrix',
    'customerRows',
    'routeOffsets',
    'vehicleCapacities',
    'customerDemands',
    'output'
  ]);
  const id = captured.id ?? RELOCATION_DEFAULT_ID;
  validateRequirement(
    id,
    captured.matrix != null,
    'matrix must supply a compact square cost matrix'
  );
  validateRequirement(id, captured.output != null, 'output must supply caller-owned destinations');
  const matrix = captureConstructionFields(captured.matrix, [
    'values',
    'rowCount',
    'columnCount',
    'startNodes',
    'startRows',
    'startsPerRow',
    'targetNodes',
    'direction',
    'converged',
    'sourceComplete',
    'costLimit'
  ]);
  const output = captureConstructionFields(captured.output, [
    'customerRows',
    'routeOffsets',
    'routeLoads',
    'cost',
    'selectedMove',
    'validity',
    'candidateDelta',
    'candidateValidity',
    'status'
  ]);
  validateRequirement(id, output.status != null, 'output.status must supply complete and code');
  validateStatusFields(
    id,
    output.status,
    RELOCATION_STATUS_FIELDS,
    key => `output.status.${String(key)} must be one of complete, code`
  );
  return Object.freeze({
    ...captured,
    matrix,
    output: Object.freeze({
      ...output,
      status: captureConstructionFields(output.status, RELOCATION_STATUS_FIELDS)
    })
  });
}

/**
 * Bounded reference-tier relocation pass for an existing fleet with one common depot.
 *
 * Compile-time: the stop and vehicle counts, matrix direction and the presence of optional
 * matrix views. Per-frame: matrix values, axes and certificates, tour membership and order,
 * vehicle capacities, and customer demands. Supplied matrix certificates must both be one;
 * matrix.values already incorporates any costLimit. Negative and nonfinite legs are impassable.
 *
 * Validates the bounded seed, then scores a fixed exhaustive grid in parallel. Applies at most
 * one strictly improving inter-vehicle move. Deltas are compared exactly on the supplied
 * binary32 arc values, with ties won by the smallest candidate key. Nonempty tours start and end
 * at row zero; an empty tour costs zero even if the depot diagonal is impassable.
 *
 * An unusable seed produces a nonzero status.code, validity and complete zero, missing keys and
 * integer route outputs, and positive infinite cost. Every unusable candidate has validity zero
 * and delta +Infinity. A valid candidate's delta, or a valid fleet's cost, can round to infinity.
 */
export class GPUVehicleRelocation implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: ReturnType<typeof snapshotRelocationProps>;
  readonly vehicleCount: number;
  readonly estimatedCommandNodeCount: number;
  private readonly shape: ReturnType<typeof getRelocationShape>;

  constructor(originalProps: GPUVehicleRelocationProps) {
    const props = snapshotRelocationProps(originalProps);
    const id = props.id ?? RELOCATION_DEFAULT_ID;
    const identity = {id, contributor: RELOCATION_OPERATION};
    const {matrix, output} = props;
    const stopCount = matrix.rowCount;
    validateCapacity(
      id,
      'matrix.rowCount',
      stopCount,
      2,
      GPU_VEHICLE_RELOCATION_MAXIMUM_STOP_COUNT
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
    validateRequirement(
      id,
      props.vehicleCapacities != null,
      'vehicleCapacities must supply a packed uint32 view'
    );
    const vehicleCount = props.vehicleCapacities.length;
    validateCapacity(
      id,
      'vehicleCapacities.length',
      vehicleCount,
      1,
      GPU_VEHICLE_RELOCATION_MAXIMUM_VEHICLE_COUNT
    );
    const shape = getRelocationShape(stopCount, vehicleCount);
    const {customerCount, levels} = shape;
    for (const [name, view, length] of [
      ['matrix.values', matrix.values, stopCount * stopCount],
      ['matrix.costLimit', matrix.costLimit, 1],
      ['output.cost', output.cost, 1],
      ['output.candidateDelta', output.candidateDelta, levels[0]]
    ] as const) {
      if (name === 'matrix.costLimit' && view === undefined) continue;
      validateRequirement(
        id,
        view != null,
        `${name} must be a packed float32 view of ${length} rows`
      );
      validateSinglePackedView(view, ['float32'], identity, name);
      validateViewLength(id, name, view, length);
    }
    for (const [name, view, length, optional] of [
      ['matrix.startNodes', matrix.startNodes, stopCount, false],
      ['matrix.targetNodes', matrix.targetNodes, stopCount, false],
      ['matrix.converged', matrix.converged, 1, true],
      ['matrix.sourceComplete', matrix.sourceComplete, 1, true],
      ['customerRows', props.customerRows, customerCount, false],
      ['routeOffsets', props.routeOffsets, vehicleCount + 1, false],
      ['vehicleCapacities', props.vehicleCapacities, vehicleCount, false],
      ['customerDemands', props.customerDemands, customerCount, false],
      ['output.customerRows', output.customerRows, customerCount, false],
      ['output.routeOffsets', output.routeOffsets, vehicleCount + 1, false],
      ['output.routeLoads', output.routeLoads, vehicleCount, false],
      ['output.selectedMove', output.selectedMove, 1, false],
      ['output.validity', output.validity, 1, false],
      ['output.candidateValidity', output.candidateValidity, levels[0], false],
      ['output.status.complete', output.status.complete, 1, false],
      ['output.status.code', output.status.code, 1, false]
    ] as const) {
      if (optional && view === undefined) continue;
      validateRequirement(
        id,
        view != null,
        `${name} must be a packed uint32 view of ${length} rows`
      );
      validateSinglePackedView(view, ['uint32'], identity, name);
      validateViewLength(id, name, view, length);
    }

    const {candidateDelta, candidateValidity, customerRows, routeOffsets, routeLoads, ...summary} =
      output;
    validateNetworkWritableViews(id, output, [
      {outputs: {candidateDelta, candidateValidity}},
      {outputs: {customerRows}},
      {outputs: {routeOffsets, routeLoads}},
      {outputs: summary}
    ]);
    validateGraphOutputsDisjointFromInputs(
      id,
      {
        'output.candidateDelta': candidateDelta,
        'output.candidateValidity': candidateValidity,
        'output.customerRows': customerRows,
        'output.routeOffsets': routeOffsets,
        'output.routeLoads': routeLoads,
        'output.cost': output.cost,
        'output.selectedMove': output.selectedMove,
        'output.validity': output.validity,
        'output.status.complete': output.status.complete,
        'output.status.code': output.status.code
      },
      {
        'matrix.values': matrix.values,
        'matrix.startNodes': matrix.startNodes,
        'matrix.targetNodes': matrix.targetNodes,
        'matrix.converged': matrix.converged,
        'matrix.sourceComplete': matrix.sourceComplete,
        'matrix.costLimit': matrix.costLimit,
        customerRows: props.customerRows,
        routeOffsets: props.routeOffsets,
        vehicleCapacities: props.vehicleCapacities,
        customerDemands: props.customerDemands
      }
    );
    validateCommandNodeBudget(id, shape.estimatedCommandNodeCount);
    this.id = id;
    this.props = props;
    this.vehicleCount = vehicleCount;
    this.shape = shape;
    this.estimatedCommandNodeCount = shape.estimatedCommandNodeCount;
  }

  getCommandNodes<Parameters>(graph: GPUCommandGraph<Parameters>): GPUCommandNode<Parameters>[] {
    validateMaximumCount(
      this.id,
      'candidate scoring storage bindings',
      RELOCATION_SCORING_BINDING_COUNT,
      graph.device.limits.maxStorageBuffersPerShaderStage,
      'maxStorageBuffersPerShaderStage'
    );
    const {matrix, output, customerRows, routeOffsets, vehicleCapacities, customerDemands} =
      this.props;
    validateNetworkViewBindings(
      this.id,
      graph,
      [
        matrix.values,
        matrix.startNodes,
        matrix.targetNodes,
        matrix.converged,
        matrix.sourceComplete,
        matrix.costLimit,
        customerRows,
        routeOffsets,
        vehicleCapacities,
        customerDemands,
        output.candidateDelta,
        output.candidateValidity,
        output.customerRows,
        output.routeOffsets,
        output.routeLoads,
        output.cost,
        output.selectedMove,
        output.validity,
        ...Object.values(output.status)
      ],
      {
        'relocation seed': this.shape.seedWordCount * 4,
        'relocation candidates': this.shape.recordCount * STOP_TOUR_RECORD_WORD_COUNT * 4
      }
    );
    return getVehicleRelocationNodes(graph, this, this.shape);
  }
}
