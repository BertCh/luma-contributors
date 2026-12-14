// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUIterationStatusPort} from '../../analysis-core/contracts/status';
import {
  GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  captureConstructionFields,
  captureWritableStatusFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {getKrigingVarianceReductionNodes} from './variance-reduction-nodes';
import {
  GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_CANDIDATE_COUNT,
  GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_DENSE_MATRIX_SIZE,
  GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_ITERATIONS,
  GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_TARGET_COUNT,
  GPU_KRIGING_VARIANCE_REDUCTION_PARAMETER_LENGTH
} from './variance-reduction-parameters';

/** Selection rounds performed and the reason the greedy search stopped. Each view has one row. */
export type GPUKrigingVarianceReductionStatus = {
  [Field in keyof Required<GPUIterationStatusPort>]-?: GraphDataView<'uint32'>;
};

/** Caller-owned packed destinations for a fixed candidate list and selection budget. */
export type GPUKrigingVarianceReductionOutput = {
  /** Gain in summed latent predictive variance per candidate before any selection. */
  varianceReduction: GraphDataView<'float32'>;
  /** Candidate input row at each pick, with 0xffffffff in unused slots. */
  selectedCandidateRows: GraphDataView<'uint32'>;
  /** Marginal gain at each pick, with NaN in unused slots. */
  selectedVarianceReduction: GraphDataView<'float32'>;
  /** One row. Zero on malformed data, unusable observation covariance or numerical failure. */
  validity: GraphDataView<'uint32'>;
  status: GPUKrigingVarianceReductionStatus;
};

/** Locations alone determine simple-kriging predictive variance. */
export type GPUKrigingVarianceReductionProps = {
  id?: string;
  observationPositions: GraphDataView<'float32x2'>;
  candidatePositions: GraphDataView<'float32x2'>;
  targetPositions: GraphDataView<'float32x2'>;
  /** Packed covariance and independent measurement error. */
  parameters: GraphDataView<'float32'>;
  /** Maximum picks, including zero for the initial scores alone. */
  maximumIterations: number;
  spatialContext?: GPUSpatialContext;
  output: GPUKrigingVarianceReductionOutput;
};

const STATUS_FIELDS = ['iterationCount', 'converged', 'iterationLimitReached'] as const;

/** Resolves the same planar chart for the direct and operation forms. @internal */
export function resolveKrigingVarianceReductionSpatialContext(
  id: string,
  context?: GPUSpatialContext
): GPUSpatialContext {
  const snapshot = context && snapshotConstructionSpatialContext(context);
  validateRequirement(
    id,
    !snapshot || snapshot.coordinateSpace === 'planar',
    'spatialContext.coordinateSpace must be planar'
  );
  return resolveGPUSpatialContext(id, snapshot, {
    ...GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
    measure: 'distance'
  });
}

/**
 * Reference-tier planar simple-kriging design. Scores the gain in summed latent predictive
 * variance on a fixed target list and greedily picks up to maximumIterations candidate rows.
 * A single observation factorization initializes a conditional covariance rectangle. Each pick
 * applies a rank-one Schur update to that rectangle. Candidates tied in score and estimated
 * gain bounds prefer the lower row.
 *
 * Compile-time props are id, spatialContext, maximumIterations and all view layouts. View
 * contents (coordinates and covariance parameters) are per-frame inputs.
 *
 * A valid result converges when every remaining candidate has zero gain at float32 precision.
 * A candidate at an exactly known coordinate is redundant. An unresolved small conditional
 * variance at a different coordinate invalidates the round. Before each pick, estimated Schur
 * rounding bounds must also distinguish the winning gain from its competitors.
 * If gain remains after the pick budget, iterationLimitReached is one. Both flags are zero on
 * failure; initial scores or selections written before a failure are diagnostic only.
 */
export class GPUKrigingVarianceReduction implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: GPUKrigingVarianceReductionProps;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount: number;

  constructor(props: GPUKrigingVarianceReductionProps) {
    const snapshot = captureConstructionFields(props, [
      'id',
      'observationPositions',
      'candidatePositions',
      'targetPositions',
      'parameters',
      'maximumIterations',
      'spatialContext',
      'output'
    ]);
    this.id = snapshot.id ?? 'kriging-variance-reduction';
    const {id} = this;
    validateRequirement(id, Boolean(snapshot.output), 'output must supply the caller-owned views');
    const output = captureConstructionFields(snapshot.output, [
      'varianceReduction',
      'selectedCandidateRows',
      'selectedVarianceReduction',
      'validity',
      'status'
    ]);
    validateRequirement(
      id,
      Boolean(output.status),
      'output.status must supply the three iteration scalars'
    );
    this.spatialContext = resolveKrigingVarianceReductionSpatialContext(
      id,
      snapshot.spatialContext
    );
    this.props = Object.freeze({
      ...snapshot,
      spatialContext: this.spatialContext,
      output: Object.freeze({
        ...output,
        status: captureWritableStatusFields(id, output.status, STATUS_FIELDS)
      })
    });

    const inputs = {
      observationPositions: snapshot.observationPositions,
      candidatePositions: snapshot.candidatePositions,
      targetPositions: snapshot.targetPositions
    };
    const destinations = {
      'output.varianceReduction': output.varianceReduction,
      'output.selectedVarianceReduction': output.selectedVarianceReduction
    };
    const identity = {id, contributor: 'GPUKrigingVarianceReduction'};
    for (const [name, view] of Object.entries(inputs)) {
      validateSinglePackedView(view, ['float32x2'], identity, name);
    }
    for (const [name, view] of Object.entries({...destinations, parameters: snapshot.parameters})) {
      validateSinglePackedView(view, ['float32'], identity, name);
    }
    const integers = {
      'output.selectedCandidateRows': output.selectedCandidateRows,
      'output.validity': output.validity,
      ...Object.fromEntries(
        STATUS_FIELDS.map(field => [`output.status.${field}`, this.props.output.status[field]])
      )
    };
    for (const [name, view] of Object.entries(integers)) {
      validateSinglePackedView(view, ['uint32'], identity, name);
      if (name !== 'output.selectedCandidateRows') validateViewLength(id, name, view, 1);
    }
    validateViewLength(
      id,
      'parameters',
      snapshot.parameters,
      GPU_KRIGING_VARIANCE_REDUCTION_PARAMETER_LENGTH
    );
    validateCapacity(
      id,
      'observationPositions.length',
      inputs.observationPositions.length,
      0,
      GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_DENSE_MATRIX_SIZE
    );
    validateCapacity(
      id,
      'candidatePositions.length',
      inputs.candidatePositions.length,
      1,
      GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_CANDIDATE_COUNT
    );
    validateCapacity(
      id,
      'targetPositions.length',
      inputs.targetPositions.length,
      1,
      GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_TARGET_COUNT
    );
    const candidateCount = inputs.candidatePositions.length;
    const {maximumIterations} = snapshot;
    validateCapacity(
      id,
      'maximumIterations',
      maximumIterations,
      0,
      Math.min(candidateCount, GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_ITERATIONS)
    );
    for (const [name, view, length] of [
      ['output.varianceReduction', output.varianceReduction, candidateCount],
      ['output.selectedCandidateRows', output.selectedCandidateRows, maximumIterations],
      ['output.selectedVarianceReduction', output.selectedVarianceReduction, maximumIterations]
    ] as const) {
      validateRequirement(id, view.length >= length, `${name}.length must be at least ${length}`);
    }
    const outputs = {
      ...destinations,
      ...integers,
      'output.selectedCandidateRows': maximumIterations ? output.selectedCandidateRows : undefined,
      'output.selectedVarianceReduction': maximumIterations
        ? output.selectedVarianceReduction
        : undefined
    };
    validateDisjointWritableViews(id, outputs, {strictAlignedBindings: true});
    validateGraphOutputsDisjointFromInputs(id, outputs, {
      ...inputs,
      parameters: snapshot.parameters
    });
    this.estimatedCommandNodeCount = 5 + 3 * maximumIterations;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {output} = props;
    validateGraphViewsBelongToGraph(id, graph, [
      props.observationPositions,
      props.candidatePositions,
      props.targetPositions,
      props.parameters,
      output.varianceReduction,
      output.selectedCandidateRows,
      output.selectedVarianceReduction,
      output.validity,
      ...Object.values(output.status)
    ]);
    return getKrigingVarianceReductionNodes(graph, this);
  }
}
