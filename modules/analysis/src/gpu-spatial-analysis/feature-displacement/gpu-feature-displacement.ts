// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {
  GPUApproximationStatusPort,
  GPUCandidateStatusPort,
  GPUInvalidStatusPort,
  GPUIterationStatusPort,
  GPUUncertaintyStatusPort
} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateSpatialOutputViews} from '../spatial-clustering/spatial-output-validation';
import {getFeatureDisplacementNodes} from './feature-displacement-nodes';
import {GPU_FEATURE_DISPLACEMENT_PARAMETER_LENGTH} from './feature-displacement-parameters';

/** Keeps row dispatches and indexed candidate scratch bounded. Device binding limits also apply. */
export const MAXIMUM_GPU_FEATURE_DISPLACEMENT_ROWS = 2 ** 20;
/** Bounds per-row candidate scratch and the serial neighborhood walk inside each GPU lane. */
const MAXIMUM_CANDIDATE_CAPACITY = 256;
/** Bounds allocation for the square grid. At least 3 cells per side keep wrapped neighbors unique. */
const MAXIMUM_GRID_SIDE = 512;
/** Bounds static graph unrolling, one row dispatch and one gate update per iteration. */
const MAXIMUM_ITERATIONS = 256;
// Shared keyed grid: up to seven radix digits, hierarchical scans, aggregation and finalization.
const GRID_NODE_ALLOWANCE = 96;
// Five scalar reductions with a hierarchy of 256-way reductions and one final writer each.
const REDUCTION_NODE_ALLOWANCE = 5 * 6;
const FIXED_NODE_ALLOWANCE = 12;

const STATUS_FIELDS = [
  'candidateOverflow',
  'unresolvedCount',
  'invalidCount',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'approximation'
] as const;

/** Every field is a caller-owned, one-row uint32 view. */
export type GPUFeatureDisplacementStatus = Required<
  GPUCandidateStatusPort &
    Pick<GPUUncertaintyStatusPort, 'unresolvedCount'> &
    GPUInvalidStatusPort &
    GPUIterationStatusPort &
    GPUApproximationStatusPort
>;

export type GPUFeatureDisplacementOutput = {
  /** One float32x2 row per input row, in the original order and coordinate frame. */
  positions: GraphDataView<'float32x2'>;
  /** Euclidean movement of each published position. NaN for invalid rows. */
  displacementMagnitude: GraphDataView<'float32'>;
  /** One for eligible rows. Invalid rows retain their original input positions. */
  validity: GraphDataView<'uint32'>;
  /**
   * unresolvedCount counts unique eligible pairs below minimumSeparation after publication.
   * It is a lower bound when candidateOverflow is one. invalidCount counts excluded rows.
   * iterationCount counts executed Jacobi sweeps, which stop at a fixed point or the budget.
   * converged reports last-step movement within tolerance for the published solve, or an
   * eligible input with no conflicts or a zero displacement cap. It is independent of unresolvedCount.
   * iterationLimitReached signals an attempted solve that used its full budget without
   * convergence, including a zero-budget solve. Candidate loss and invalid settings suppress
   * solving and clear both stopping flags. approximation is one for the linearized method.
   */
  status: GPUFeatureDisplacementStatus;
};

export type GPUFeatureDisplacementProps = {
  id?: string;
  /** Planar, native Euclidean distance. Defaults to the native planar context. */
  spatialContext?: GPUSpatialContext;
  positions: GraphDataView<'float32x2'>;
  /** Five float32 values packed by getGPUFeatureDisplacementParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Maximum number of other rows in the nine visited grid buckets, per row. Default 64. */
  candidateCapacity?: number;
  /** Square periodic bucket grid, from 3 to 512 cells per side. Default 64. */
  gridSide?: number;
  /** Static budget from 0 to 256. Default 64. */
  maximumIterations?: number;
  output: GPUFeatureDisplacementOutput;
};

/**
 * Relaxes positions of point symbols with a bounded, damped Jacobi solve of a linearized
 * separation least-squares system. A stable original-position grid supplies the neighborhoods.
 * A final distance check falls back to the input layout on candidate loss or if the represented
 * proposal increases any eligible pair's conflict severity or creates a new conflict.
 *
 * Compile-time: view shapes and identities, spatialContext, gridSide, candidateCapacity, and
 * maximumIterations. Per-frame: position and parameter view contents.
 */
export class GPUFeatureDisplacement implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly candidateCapacity: number;
  readonly gridSide: number;
  readonly maximumIterations: number;
  readonly estimatedCommandNodeCount: number;
  private readonly positions: GraphDataView<'float32x2'>;
  private readonly parameters: GraphDataView<'float32'>;
  private readonly output: Readonly<GPUFeatureDisplacementOutput>;

  constructor(props: GPUFeatureDisplacementProps) {
    const {
      id = 'feature-displacement',
      spatialContext,
      positions,
      parameters,
      candidateCapacity = 64,
      gridSide = 64,
      maximumIterations = 64,
      output
    } = captureConstructionFields(props, [
      'id',
      'spatialContext',
      'positions',
      'parameters',
      'candidateCapacity',
      'gridSide',
      'maximumIterations',
      'output'
    ]);
    this.id = id;
    const identity = {id, contributor: 'GPUFeatureDisplacement'};
    this.spatialContext = resolveGPUSpatialContext(`${id} spatialContext`, spatialContext, {
      ...GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
      measure: 'distance'
    });
    validateCapacity(id, 'candidateCapacity', candidateCapacity, 1, MAXIMUM_CANDIDATE_CAPACITY);
    validateCapacity(id, 'gridSide', gridSide, 3, MAXIMUM_GRID_SIDE);
    validateCapacity(id, 'maximumIterations', maximumIterations, 0, MAXIMUM_ITERATIONS);
    validateSinglePackedView(positions, ['float32x2'], identity, 'positions');
    validateCapacity(
      id,
      'positions rows',
      positions.length,
      0,
      MAXIMUM_GPU_FEATURE_DISPLACEMENT_ROWS
    );
    validateSinglePackedView(parameters, ['float32'], identity, 'parameters');
    validateViewLength(id, 'parameters', parameters, GPU_FEATURE_DISPLACEMENT_PARAMETER_LENGTH);

    validateRequirement(id, output && typeof output === 'object', 'output must be a port map');
    const capturedOutput = captureConstructionFields(output, [
      'positions',
      'displacementMagnitude',
      'validity',
      'status'
    ]);
    validateRequirement(
      id,
      capturedOutput.status && typeof capturedOutput.status === 'object',
      'output.status must contain the supported one-row uint32 ports'
    );
    validateStatusFields(
      id,
      capturedOutput.status,
      STATUS_FIELDS,
      field => `output.status.${String(field)} is unsupported`
    );
    const status = captureConstructionFields(capturedOutput.status, STATUS_FIELDS);
    const rowOutputs = {
      'output.positions': capturedOutput.positions,
      'output.displacementMagnitude': capturedOutput.displacementMagnitude,
      'output.validity': capturedOutput.validity
    };
    validateSinglePackedView(capturedOutput.positions, ['float32x2'], identity, 'output.positions');
    validateSinglePackedView(
      capturedOutput.displacementMagnitude,
      ['float32'],
      identity,
      'output.displacementMagnitude'
    );
    validateSinglePackedView(capturedOutput.validity, ['uint32'], identity, 'output.validity');
    for (const [name, view] of Object.entries(rowOutputs)) {
      validateViewLength(id, name, view, positions.length);
    }
    const outputs: Record<string, GraphDataView> = {...rowOutputs};
    for (const field of STATUS_FIELDS) {
      const name = `output.status.${field}`;
      validateSinglePackedView(status[field], ['uint32'], identity, name);
      validateViewLength(id, name, status[field], 1);
      outputs[name] = status[field];
    }
    validateGraphOutputsDisjointFromInputs(id, outputs, {positions, parameters});
    validateSpatialOutputViews(id, outputs, [
      ...(positions.length > 0 ? [Object.values(rowOutputs)] : []),
      {
        read: positions.length > 0 ? [status.candidateOverflow] : [],
        write: [
          status.iterationCount,
          status.converged,
          status.iterationLimitReached,
          status.approximation
        ]
      },
      // The zero-row route clears and publishes the other three statuses together.
      ...(positions.length === 0
        ? [[status.candidateOverflow, status.unresolvedCount, status.invalidCount]]
        : [])
    ]);

    this.positions = positions;
    this.parameters = parameters;
    this.output = Object.freeze({...capturedOutput, status});
    this.candidateCapacity = candidateCapacity;
    this.gridSide = gridSide;
    this.maximumIterations = maximumIterations;
    this.estimatedCommandNodeCount =
      positions.length === 0
        ? 2
        : FIXED_NODE_ALLOWANCE +
          GRID_NODE_ALLOWANCE +
          REDUCTION_NODE_ALLOWANCE +
          2 * maximumIterations;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, positions, parameters, output, candidateCapacity, gridSide, maximumIterations} =
      this;
    const rowViews = {
      positions,
      'output.positions': output.positions,
      'output.displacementMagnitude': output.displacementMagnitude,
      'output.validity': output.validity
    };
    if (positions.length === 0) {
      // The empty route does not bind row views, but they still belong to this graph.
      validateGraphViewsBelongToGraph(id, graph, Object.values(rowViews));
    }
    validateGraphChunkBindingRanges(graph, id, {
      parameters,
      ...(positions.length > 0 ? rowViews : {}),
      ...Object.fromEntries(
        STATUS_FIELDS.map(field => [`output.status.${field}`, output.status[field]])
      )
    });
    return getFeatureDisplacementNodes(graph, {
      id,
      positions,
      parameters,
      output,
      candidateCapacity,
      gridSide,
      maximumIterations
    });
  }
}
