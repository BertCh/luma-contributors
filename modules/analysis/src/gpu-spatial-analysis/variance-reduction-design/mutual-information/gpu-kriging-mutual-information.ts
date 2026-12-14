// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUIterationStatusPort} from '../../../analysis-core/contracts/status';
import type {GPUSpatialContext} from '../../../analysis-core/contracts/spatial-context';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {validateDisjointWritableViews} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {getKrigingMutualInformationNodes} from './mutual-information-nodes';
import {resolveKrigingVarianceReductionSpatialContext} from '../gpu-kriging-variance-reduction';
import {
  GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_CANDIDATE_COUNT,
  GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_DENSE_MATRIX_SIZE,
  GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_ITERATIONS,
  GPU_KRIGING_VARIANCE_REDUCTION_MAXIMUM_TARGET_COUNT,
  GPU_KRIGING_VARIANCE_REDUCTION_PARAMETER_LENGTH
} from '../variance-reduction-parameters';

/** Selection rounds performed and the reason the greedy search stopped. Each view has one row. */
export type GPUKrigingMutualInformationStatus = {
  [Field in keyof Required<GPUIterationStatusPort>]-?: GraphDataView<'uint32'>;
};

/** Caller-owned packed destinations for a fixed candidate list and selection budget. */
export type GPUKrigingMutualInformationOutput = {
  /** Initial gain in nats per candidate. May be positive infinity for exact revelation. */
  mutualInformation: GraphDataView<'float32'>;
  /** Candidate input row at each pick, with 0xffffffff in unused slots. */
  selectedCandidateRows: GraphDataView<'uint32'>;
  /** Marginal gain in nats at each pick, with NaN in unused slots. */
  selectedMutualInformation: GraphDataView<'float32'>;
  /** One row. Zero on malformed data or an uncertifiable pivot. Earlier outputs are diagnostic. */
  validity: GraphDataView<'uint32'>;
  status: GPUKrigingMutualInformationStatus;
};

/** Locations alone determine simple-kriging predictive variance. */
export type GPUKrigingMutualInformationProps = {
  id?: string;
  observationPositions: GraphDataView<'float32x2'>;
  candidatePositions: GraphDataView<'float32x2'>;
  targetPositions: GraphDataView<'float32x2'>;
  /** Packed covariance and independent measurement error. */
  parameters: GraphDataView<'float32'>;
  /** Maximum picks, including zero for the initial scores alone. */
  maximumIterations: number;
  spatialContext?: GPUSpatialContext;
  output: GPUKrigingMutualInformationOutput;
};

const STATUS_FIELDS = ['iterationCount', 'converged', 'iterationLimitReached'] as const;

/**
 * Reference-tier greedy Gaussian design on planar positions. A conditional covariance
 * gives the predictive measurement variance. Factoring the unknown targets gives the
 * variance explained by those targets directly from the conditional cross-covariances.
 * The marginal gain is a conditional Gaussian information score in nats.
 *
 * Compile-time: id, spatialContext, maximumIterations and all view layouts.
 * Per-frame: coordinate and parameter view contents.
 *
 * Exact coordinate repeats already known without noise have zero gain. Exact
 * target revelation by a noiseless candidate has infinite gain. Other unresolved
 * pivots invalidate the result. Equal computed gains prefer the lower candidate row.
 * Prefer computeKrigingMutualInformationOnCPU for data already on the host.
 */
export class GPUKrigingMutualInformation implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: GPUKrigingMutualInformationProps;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount: number;

  constructor(props: GPUKrigingMutualInformationProps) {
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
    this.id = snapshot.id ?? 'kriging-mutual-information';
    const {id} = this;
    validateRequirement(id, Boolean(snapshot.output), 'output must supply the caller-owned views');
    const output = captureConstructionFields(snapshot.output, [
      'mutualInformation',
      'selectedCandidateRows',
      'selectedMutualInformation',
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
      'output.mutualInformation': output.mutualInformation,
      'output.selectedMutualInformation': output.selectedMutualInformation
    };
    const identity = {id, contributor: 'GPUKrigingMutualInformation'};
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
      ['output.mutualInformation', output.mutualInformation, candidateCount],
      ['output.selectedCandidateRows', output.selectedCandidateRows, maximumIterations],
      ['output.selectedMutualInformation', output.selectedMutualInformation, maximumIterations]
    ] as const) {
      validateRequirement(id, view.length >= length, `${name}.length must be at least ${length}`);
    }
    const outputs = {
      ...destinations,
      ...integers,
      'output.selectedCandidateRows': maximumIterations ? output.selectedCandidateRows : undefined,
      'output.selectedMutualInformation': maximumIterations
        ? output.selectedMutualInformation
        : undefined
    };
    validateDisjointWritableViews(id, outputs, {strictAlignedBindings: true});
    validateGraphOutputsDisjointFromInputs(id, outputs, {
      ...inputs,
      parameters: snapshot.parameters
    });
    this.estimatedCommandNodeCount =
      7 + 2 * inputs.observationPositions.length + 4 * maximumIterations;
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
      output.mutualInformation,
      output.selectedCandidateRows,
      output.selectedMutualInformation,
      output.validity,
      ...Object.values(output.status)
    ]);
    return getKrigingMutualInformationNodes(graph, this);
  }
}
