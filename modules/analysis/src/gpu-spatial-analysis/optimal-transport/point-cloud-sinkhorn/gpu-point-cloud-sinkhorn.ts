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
  type GPUInvalidStatusPort,
  type GPUIterationStatusPort,
  type GPUSpatialContext
} from '../../../analysis-core/contracts/index';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {validateDisjointWritableViews} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  GPU_POINT_CLOUD_SINKHORN_DEFAULT_MAXIMUM_ITERATIONS,
  GPU_POINT_CLOUD_SINKHORN_MAXIMUM_ITERATIONS,
  GPU_POINT_CLOUD_SINKHORN_MAXIMUM_POINT_COUNT,
  GPU_POINT_CLOUD_SINKHORN_PARAMETER_LENGTH,
  POINT_CLOUD_SINKHORN_ID,
  POINT_CLOUD_SINKHORN_OPERATION
} from './point-cloud-sinkhorn-parameters';
import {
  getPointCloudSinkhornNodes,
  POINT_CLOUD_SINKHORN_FIXED_NODE_BOUND,
  POINT_CLOUD_SINKHORN_ITERATION_NODE_COUNT
} from './point-cloud-sinkhorn-nodes';

const SOURCE_OUTPUT_FIELDS = ['sourceLogMass', 'sourcePotential', 'sourceMarginal'] as const;
const TARGET_OUTPUT_FIELDS = ['targetLogMass', 'targetPotential', 'targetMarginal'] as const;
const STATUS_FIELDS = [
  'converged',
  'iterationCount',
  'iterationLimitReached',
  'invalidCount'
] as const;

/** Caller-owned destinations for a factorized coupling and its diagnostics. */
export type GPUPointCloudSinkhornOutput = {
  /** Normalized log masses, with the exported masked log mass on zero-weight rows. */
  sourceLogMass: GraphDataView<'float32'>;
  targetLogMass: GraphDataView<'float32'>;
  /** Dimensionless dual potentials (the usual cost-unit potentials divided by epsilon). */
  sourcePotential: GraphDataView<'float32'>;
  targetPotential: GraphDataView<'float32'>;
  /** Row and column sums of the returned coupling, in cloud order. */
  sourceMarginal: GraphDataView<'float32'>;
  targetMarginal: GraphDataView<'float32'>;
  /** One float32 row. Expected squared transport distance, with subnormal totals published as zero. */
  transportCost: GraphDataView<'float32'>;
  /** One float32 row. The larger L1 error of the two returned marginals. */
  marginalError: GraphDataView<'float32'>;
  /** One uint32 row. One for a usable coupling, including a valid iteration-budget exit. */
  validity: GraphDataView<'uint32'>;
  /** One uint32 row per field. `invalidCount` counts malformed mass/position rows. */
  status: Required<GPUIterationStatusPort & GPUInvalidStatusPort>;
};

export type GPUPointCloudSinkhornProps = {
  id?: string;
  /** Both clouds use the same planar Euclidean coordinates. Defaults to native planar units. */
  spatialContext?: GPUSpatialContext;
  /** Packed planar coordinates, one float32x2 row per source point. */
  sourcePositions: GraphDataView<'float32x2'>;
  /** Packed planar coordinates, one float32x2 row per target point. */
  targetPositions: GraphDataView<'float32x2'>;
  /** Nonnegative float32 masses, normalized to total one within each cloud. */
  sourceMass: GraphDataView<'float32'>;
  targetMass: GraphDataView<'float32'>;
  /** Packed float32 view with at least four rows, written by the point-cloud parameter packer. */
  parameters: GraphDataView<'float32'>;
  /** Complete row/column sweeps. Defaults to 100, with an accepted range of 1–1000. */
  maximumIterations?: number;
  output: GPUPointCloudSinkhornOutput;
};

/**
 * Balanced, entropically regularized transport between two independent planar point clouds.
 * Each cloud has 1–16,384 points, nonnegative masses, and positive total mass. Zero-weight
 * coordinates are ignored. Positive-weight coordinates must be zero or normal float32 with
 * magnitude at most 2^48 per component. Nonzero cross-cloud coordinate differences must be
 * at least 2^-63 in magnitude. Epsilon is limited to [2^-126, 2^126] and the scaled cost to
 * 16,384. For tight residual tolerances, keep scaled costs near or below 10^3.
 *
 * Reconstruct an entry as zero if either log mass equals the exported masked log mass.
 * Otherwise form the squared Euclidean cost by rounding each coordinate subtraction, square,
 * and final sum to float32. Multiply that cost by the packed float32 reciprocal of epsilon,
 * round to float32, and set subnormal scaled costs to zero. To form the exponent, order the
 * potentials as `high >= low`. For `-low > scaledCost`, round `high + low` then subtract
 * `scaledCost`. Otherwise round `high - scaledCost` then add `low`. Round the result, add
 * the separately rounded sum of both log masses, and take the exponential of the rounded sum.
 * The ground cost sums entries times the rounded squared distances in native units. It is
 * accumulated on a separate log scale through the full reduction. Zero and subnormal totals
 * are published as zero.
 *
 * The final column update enforces the target marginal to float32 precision. The stopping test
 * evaluates both marginals of those same factors. A valid budget exit exposes these factors
 * and the residual with `iterationLimitReached = 1`. Malformed rows, zero total mass, unusable
 * parameters or numerical range failure set `validity = 0` and write NaN to every float output.
 * The cost range is checked on the accumulated total.
 * Only malformed mass/position rows contribute to `invalidCount`.
 *
 * Per-frame: contents of the point, mass and parameter views. Compile-time: view identities and
 * shapes, `spatialContext`, `maximumIterations`, `id` and destination bindings.
 */
export class GPUPointCloudSinkhorn implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: Readonly<GPUPointCloudSinkhornProps>;
  readonly output: GPUPointCloudSinkhornOutput;
  readonly spatialContext: GPUSpatialContext;
  readonly maximumIterations: number;
  readonly estimatedCommandNodeCount: number;

  constructor(props: GPUPointCloudSinkhornProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'spatialContext',
      'sourcePositions',
      'targetPositions',
      'sourceMass',
      'targetMass',
      'parameters',
      'maximumIterations',
      'output'
    ]);
    const id = fields.id ?? POINT_CLOUD_SINKHORN_ID;
    const identity = {id, contributor: POINT_CLOUD_SINKHORN_OPERATION};
    validateRequirement(
      id,
      typeof fields.output === 'object' && fields.output !== null,
      'output must provide caller-owned coupling and diagnostic views'
    );
    const outputFields = captureConstructionFields(fields.output, [
      ...SOURCE_OUTPUT_FIELDS,
      ...TARGET_OUTPUT_FIELDS,
      'transportCost',
      'marginalError',
      'validity',
      'status'
    ]);
    validateRequirement(
      id,
      typeof outputFields.status === 'object' && outputFields.status !== null,
      'output.status must provide the four named uint32 destinations'
    );
    const status = captureWritableStatusFields(id, outputFields.status, STATUS_FIELDS);
    for (const name of STATUS_FIELDS) {
      const path = `output.status.${name}`;
      const view = status[name];
      validateRequirement(id, view !== undefined, `${path} must provide one packed uint32 row`);
      validateSinglePackedView(view, ['uint32'], identity, path);
      validateViewLength(id, path, view, 1);
    }
    this.id = id;
    this.output = Object.freeze({...outputFields, status});
    this.spatialContext = resolveGPUSpatialContext(
      `${id} spatialContext (native planar distance)`,
      fields.spatialContext,
      {...GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT, metrics: ['native'], measure: 'distance'}
    );
    this.props = Object.freeze({
      ...fields,
      spatialContext: this.spatialContext,
      output: this.output
    });
    this.maximumIterations =
      fields.maximumIterations ?? GPU_POINT_CLOUD_SINKHORN_DEFAULT_MAXIMUM_ITERATIONS;
    validateCapacity(
      id,
      'maximumIterations',
      this.maximumIterations,
      1,
      GPU_POINT_CLOUD_SINKHORN_MAXIMUM_ITERATIONS
    );

    const inputs = {
      sourcePositions: fields.sourcePositions,
      targetPositions: fields.targetPositions,
      sourceMass: fields.sourceMass,
      targetMass: fields.targetMass,
      parameters: fields.parameters
    };
    for (const side of ['source', 'target'] as const) {
      const name = `${side}Positions` as const;
      const positions = inputs[name];
      validateSinglePackedView(positions, ['float32x2'], identity, name);
      validateCapacity(
        id,
        `${name}.length`,
        positions.length,
        1,
        GPU_POINT_CLOUD_SINKHORN_MAXIMUM_POINT_COUNT
      );
      const massName = `${side}Mass` as const;
      validateSinglePackedView(inputs[massName], ['float32'], identity, massName);
      validateViewLength(id, massName, inputs[massName], positions.length);
      const outputNames = side === 'source' ? SOURCE_OUTPUT_FIELDS : TARGET_OUTPUT_FIELDS;
      for (const outputName of outputNames) {
        const path = `output.${outputName}`;
        validateSinglePackedView(this.output[outputName], ['float32'], identity, path);
        validateViewLength(id, path, this.output[outputName], positions.length);
      }
    }
    validateSinglePackedView(inputs.parameters, ['float32'], identity, 'parameters');
    validateRequirement(
      id,
      inputs.parameters.length >= GPU_POINT_CLOUD_SINKHORN_PARAMETER_LENGTH,
      `parameters must hold at least ${GPU_POINT_CLOUD_SINKHORN_PARAMETER_LENGTH} float32 rows`
    );
    for (const name of ['transportCost', 'marginalError'] as const) {
      validateSinglePackedView(this.output[name], ['float32'], identity, `output.${name}`);
      validateViewLength(id, `output.${name}`, this.output[name], 1);
    }
    validateSinglePackedView(this.output.validity, ['uint32'], identity, 'output.validity');
    validateViewLength(id, 'output.validity', this.output.validity, 1);

    const outputs = {
      'output.sourceLogMass': this.output.sourceLogMass,
      'output.sourcePotential': this.output.sourcePotential,
      'output.sourceMarginal': this.output.sourceMarginal,
      'output.targetLogMass': this.output.targetLogMass,
      'output.targetPotential': this.output.targetPotential,
      'output.targetMarginal': this.output.targetMarginal,
      'output.transportCost': this.output.transportCost,
      'output.marginalError': this.output.marginalError,
      'output.validity': this.output.validity,
      'output.status.converged': status.converged,
      'output.status.iterationCount': status.iterationCount,
      'output.status.iterationLimitReached': status.iterationLimitReached,
      'output.status.invalidCount': status.invalidCount
    };
    validateDisjointWritableViews(id, outputs, {strictAlignedBindings: true});
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    this.estimatedCommandNodeCount =
      POINT_CLOUD_SINKHORN_FIXED_NODE_BOUND +
      POINT_CLOUD_SINKHORN_ITERATION_NODE_COUNT * this.maximumIterations;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    return getPointCloudSinkhornNodes(graph, this.id, this.props, this.maximumIterations);
  }
}
