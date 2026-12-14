// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUSolverStatusPort} from '../../../analysis-core/contracts/inference';
import {
  GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../../analysis-core/contracts/spatial-context';
import type {
  GPUCandidateStatusPort,
  GPUCompletenessStatusPort
} from '../../../analysis-core/contracts/status';
import {captureWritableStatusFields} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGPUStorageBindingByteLength,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateViewLength,
  type GPUGraphPortDescriptor
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {snapshotInterpolationConstructionProps} from '../interpolation-construction-snapshot';
import {
  validateInterpolationOutputPasses,
  validateInterpolationOutputsDisjointFromInputs,
  validateInterpolationPorts
} from '../interpolation-view-validation';
import {
  getGPUGlobalKrigingParameterValues,
  GPU_GLOBAL_KRIGING_PARAMETER_LENGTH,
  type GPUGlobalKrigingCovariance
} from './global-kriging-parameters';
import {createGlobalKrigingNodes} from './global-kriging-nodes';

export {GPU_GLOBAL_KRIGING_STATUS} from './global-kriging-kernels';

/** Bounds the degree of the sparse system and the cost of degenerate, dense support bands. */
export const GPU_GLOBAL_KRIGING_MAXIMUM_SAMPLE_COUNT = 2048;
/** Bounds the cross-relation search and the prediction scratch. */
export const GPU_GLOBAL_KRIGING_MAXIMUM_QUERY_COUNT = 4096;
/** Bounds each indexed relation's column/value scratch to 512 KiB per array. */
export const GPU_GLOBAL_KRIGING_MAXIMUM_PAIR_CAPACITY = 131072;
/** Each budgeted PCG step declares several GPU-gated passes. */
export const GPU_GLOBAL_KRIGING_MAXIMUM_ITERATIONS = 128;

// Allow for two neighbor searches (grid, count/scan/emit, and weights), PCG setup, and publication.
const FIXED_NODE_ALLOWANCE = 512;
// Bounds the second PCG setup, signed-sum check, centering, constrained audit and writes.
const ORDINARY_FIXED_NODE_ALLOWANCE = 192;
// Single packed CSR, one packed vector of at most 2048 rows, and the published SpMV strategies.
const NODES_PER_ITERATION = 64;
const STATUS_FIELDS = [
  'code',
  'complete',
  'converged',
  'iterationLimitReached',
  'candidateOverflow'
] as const;

// GPUScalarLiteral emits `f32(${value})`. A decimal integer at or above this boundary
// requires an exponent or decimal point to avoid parsing it as a WGSL AbstractInt.
const UNSAFE_WGSL_INTEGER_LITERAL_MINIMUM = 2 ** 63;

export type GPUGlobalKrigingOutput = {
  /** One predicted latent value per query. Failed fits and invalid queries write NaN. */
  values: GraphDataView<'float32'>;
  /** One for a finite, usable prediction, including the last iterate on a residual-budget exit. */
  validity: GraphDataView<'uint32'>;
  /**
   * One float32 row with the independently recomputed squared residual, or NaN on failure.
   * Ordinary mode reports the maximum across both solve audits and the constrained fit audit.
   */
  residualSquared: GraphDataView<'float32'>;
  /** Optional one-row float32 estimate in ordinary mode, including usable last iterates. NaN on failure. */
  mean?: GraphDataView<'float32'>;
  /** One uint32 row per status field. */
  status: Required<
    Pick<
      GPUSolverStatusPort & GPUCompletenessStatusPort & GPUCandidateStatusPort,
      (typeof STATUS_FIELDS)[number]
    >
  >;
};

type GlobalKrigingCovarianceSource =
  | {covariance: GPUGlobalKrigingCovariance; mean?: number; parameters?: never}
  | {parameters: GraphDataView<'float32'>; covariance?: never; mean?: never};

export type GPUGlobalKrigingProps = GlobalKrigingCovarianceSource & {
  id?: string;
  /** Default 'known'. 'ordinary' estimates a constant mean and requires that mean be omitted. */
  meanMode?: 'known' | 'ordinary';
  /** Native planar coordinates with the Euclidean metric. */
  spatialContext?: GPUSpatialContext;
  positions: GraphDataView<'float32x2'>;
  /** Packed [observed value, independent nonnegative observation-error variance]. */
  observations: GraphDataView<'float32x2'>;
  /** Nonzero includes the row. Nonfinite coordinates, values, or errors and negative errors are excluded. */
  mask?: GraphDataView<'uint32'>;
  queries: GraphDataView<'float32x2'>;
  /** Maximum candidate directed sample pairs, excluding the diagonal. */
  samplePairCapacity: number;
  /** Maximum candidate query-to-sample pairs. */
  queryPairCapacity: number;
  /** PCG round budget in [1, 128]. Default 64. */
  maximumIterations?: number;
  /**
   * Absolute squared residual budget, applied separately to each right-hand side. Default 1e-12.
   * Float32 budgets in [2^63, 1e21) would produce an out-of-range WGSL integer literal
   * with the installed PCG encoder and are rejected at construction.
   */
  toleranceSquared?: number;
  output: GPUGlobalKrigingOutput;
};

/**
 * Univariate global kriging with one training system and indexed point predictions.
 * Both relations are exact radius searches with a conservative float32 margin. The spherical
 * covariance is zero at and beyond its unpadded range, so omitted pairs contribute exactly zero
 * in the model. The nugget is process covariance at coincident sites; independent observation
 * error enters only the training diagonal. Masked or missing samples have independent identity
 * equations with zero right-hand sides. Finite included sample coordinates must lie in
 * [-2^60, 2^60] per axis. Duplicate sites can require observation error for positive definiteness.
 * Known-mean centering fails if it absorbs a nonzero observation or the detected rounding error
 * exceeds 2^-20 times its magnitude (code 6). Either mode fails if a positive observation-error
 * variance makes no change to its float32 training diagonal (code 7).
 *
 * Compile-time: meanMode, port shapes/presence, spatialContext, both capacities, maximumIterations and
 * toleranceSquared (a host scalar in published GPUJacobiPCG). The convenience covariance and
 * mean initialize a graph-owned parameter view. Per-frame: all input view contents, including
 * covariance and (in known mode) mean when a caller-supplied parameters view is used.
 *
 * In known mode, complete and converged certify that both the recursive PCG residual and the independently
 * recomputed float32 system residual satisfy the budget. iterationLimitReached reports exhaustion
 * without recursive convergence. Both an iteration-limited solve (code 0) and a recursive pass
 * that fails residual verification (code 5) publish the last iterate. Codes 1–4, 6 and 7 suppress output.
 * candidateOverflow reports loss in either relation, including candidates in the rounding margin.
 * A finite query outside all support returns the known mean. Per-query validity is separate from
 * convergence. This contributor predicts the latent mean only.
 *
 * Ordinary mode solves against observations centered on the smallest-magnitude admitted value and
 * a unit indicator of the same samples. It ignores the mean word of a packed parameters view.
 * It restores the reference in the fitted mean and adds the query covariance product of the
 * adjusted coefficients. A finite query outside all support returns the fitted mean. Both solves
 * and the assembled training equation must meet the residual budget for complete and converged.
 * A usable last iterate is published with incompleteOrdinarySolve (code 9), and
 * iterationLimitReached reports either recursive budget exit. A nonpositive or nonfinite
 * mean denominator (code 8) suppresses predictions and the mean, including when the constant
 * solve stops at its zero initial vector.
 * Code 10 suppresses results on detected centering loss, cancellation that may make the float32
 * mean numerator unreliable at the requested tolerance, or failure of the assembled residual
 * budget when both solve audits had zero residual and both solves reported convergence. A
 * GPU-gated signed reduction can certify a zero numerator when the float32 sum is suspect.
 */
export class GPUGlobalKriging implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly maximumIterations: number;
  readonly toleranceSquared: number;
  readonly estimatedCommandNodeCount: number;
  private readonly props: GPUGlobalKrigingProps;
  private readonly parameterSource: GraphDataView<'float32'> | Float32Array;
  private readonly sampleCapacity: number;
  private readonly queryCapacity: number;

  constructor(input: GPUGlobalKrigingProps) {
    const captured = snapshotInterpolationConstructionProps(
      input,
      [
        'id',
        'meanMode',
        'spatialContext',
        'positions',
        'observations',
        'mask',
        'queries',
        'samplePairCapacity',
        'queryPairCapacity',
        'covariance',
        'mean',
        'parameters',
        'maximumIterations',
        'toleranceSquared',
        'output'
      ],
      ['values', 'validity', 'residualSquared', 'mean', 'status']
    );
    const id = captured.id ?? 'global-kriging';
    this.id = id;
    validateRequirement(
      id,
      captured.meanMode === undefined ||
        captured.meanMode === 'known' ||
        captured.meanMode === 'ordinary',
      "meanMode must be 'known' or 'ordinary'"
    );
    const ordinary = captured.meanMode === 'ordinary';
    validateRequirement(
      id,
      !ordinary || captured.mean === undefined,
      "mean must be omitted when meanMode is 'ordinary'"
    );
    validateRequirement(
      id,
      Boolean(captured.output?.status) && typeof captured.output.status === 'object',
      'output.status must supply scalar solver views'
    );
    const status = captureWritableStatusFields(id, captured.output.status, STATUS_FIELDS);
    const props = Object.freeze({...captured, output: Object.freeze({...captured.output, status})});
    this.props = props;
    validateRequirement(
      id,
      ordinary || props.output.mean === undefined,
      "output.mean requires meanMode 'ordinary'"
    );
    const scalarStatusPort = {required: true, viewType: 'data', formats: ['uint32']} as const;
    const statusPorts = Object.fromEntries(
      STATUS_FIELDS.map(name => [`output.status.${name}`, scalarStatusPort])
    );
    const descriptors: Record<string, GPUGraphPortDescriptor> = {
      positions: {required: true, viewType: 'data', formats: ['float32x2']},
      observations: {required: true, viewType: 'data', formats: ['float32x2']},
      mask: {required: false, viewType: 'data', formats: ['uint32']},
      queries: {required: true, viewType: 'data', formats: ['float32x2']},
      parameters: {required: false, viewType: 'data', formats: ['float32']},
      'output.values': {required: true, viewType: 'data', formats: ['float32']},
      'output.validity': scalarStatusPort,
      'output.residualSquared': {required: true, viewType: 'data', formats: ['float32']},
      'output.mean': {required: false, viewType: 'data', formats: ['float32']},
      ...statusPorts
    };
    validateInterpolationPorts({id, contributor: 'GPUGlobalKriging'}, props, descriptors);
    this.spatialContext = resolveGPUSpatialContext(id, props.spatialContext, {
      ...GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
      measure: 'distance'
    });
    const parameterRequirement =
      'parameters must be supplied alone, or supply a spherical covariance and optional mean';
    if (props.parameters) {
      validateRequirement(
        id,
        props.covariance === undefined && props.mean === undefined,
        parameterRequirement
      );
      validateViewLength(id, 'parameters', props.parameters, GPU_GLOBAL_KRIGING_PARAMETER_LENGTH);
      this.parameterSource = props.parameters;
    } else {
      validateRequirement(id, props.covariance != null, parameterRequirement);
      this.parameterSource = getGPUGlobalKrigingParameterValues(
        {covariance: props.covariance, mean: props.mean},
        id
      );
    }
    const {positions, observations, mask, queries, output} = props;
    validateCapacity(
      id,
      'positions.length',
      positions.length,
      1,
      GPU_GLOBAL_KRIGING_MAXIMUM_SAMPLE_COUNT
    );
    validateMaximumCount(
      id,
      'queries.length',
      queries.length,
      GPU_GLOBAL_KRIGING_MAXIMUM_QUERY_COUNT
    );
    validateViewLength(id, 'observations', observations, positions.length);
    if (mask) validateViewLength(id, 'mask', mask, positions.length);
    validateCapacity(
      id,
      'samplePairCapacity',
      props.samplePairCapacity,
      1,
      GPU_GLOBAL_KRIGING_MAXIMUM_PAIR_CAPACITY
    );
    validateCapacity(
      id,
      'queryPairCapacity',
      props.queryPairCapacity,
      1,
      GPU_GLOBAL_KRIGING_MAXIMUM_PAIR_CAPACITY
    );
    this.sampleCapacity = Math.min(
      props.samplePairCapacity,
      Math.max(1, positions.length * (positions.length - 1))
    );
    this.queryCapacity = Math.min(
      props.queryPairCapacity,
      Math.max(1, positions.length * queries.length)
    );
    this.maximumIterations = props.maximumIterations ?? 64;
    validateCapacity(
      id,
      'maximumIterations',
      this.maximumIterations,
      1,
      GPU_GLOBAL_KRIGING_MAXIMUM_ITERATIONS
    );
    const toleranceSquared = props.toleranceSquared ?? 1e-12;
    validateFiniteNumber(id, 'toleranceSquared', toleranceSquared, 0);
    this.toleranceSquared = Math.fround(toleranceSquared);
    validateRequirement(
      id,
      this.toleranceSquared < UNSAFE_WGSL_INTEGER_LITERAL_MINIMUM ||
        !/^\d+$/.test(String(this.toleranceSquared)),
      'toleranceSquared must encode outside [2^63, 1e21) in float32 for the installed PCG shader literal encoder'
    );
    validateRequirement(
      id,
      output.values.length >= queries.length,
      `output.values must cover queries.length (${queries.length})`
    );
    validateRequirement(
      id,
      output.validity.length >= queries.length,
      `output.validity must cover queries.length (${queries.length})`
    );
    validateViewLength(id, 'output.residualSquared', output.residualSquared, 1);
    if (output.mean) validateViewLength(id, 'output.mean', output.mean, 1);
    for (const name of STATUS_FIELDS)
      validateViewLength(id, `output.status.${name}`, status[name], 1);
    const predictionWrites = {
      'output.values': output.values,
      'output.validity': output.validity
    };
    const statusWrites = {
      'output.residualSquared': output.residualSquared,
      ...Object.fromEntries(STATUS_FIELDS.map(name => [`output.status.${name}`, status[name]]))
    };
    const meanWrites = output.mean ? {'output.mean': output.mean} : {};
    const writes = {...predictionWrites, ...statusWrites, ...meanWrites};
    validateInterpolationOutputPasses(id, writes, [
      {write: statusWrites},
      ...(output.mean ? [{write: meanWrites}] : []),
      ...(queries.length > 0 ? [{write: predictionWrites}] : [])
    ]);
    validateInterpolationOutputsDisjointFromInputs(id, Object.values(writes), [
      positions,
      observations,
      mask,
      queries,
      props.parameters
    ]);
    this.estimatedCommandNodeCount =
      FIXED_NODE_ALLOWANCE +
      (ordinary ? ORDINARY_FIXED_NODE_ALLOWANCE : 0) +
      NODES_PER_ITERATION * this.maximumIterations * (ordinary ? 2 : 1);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {positions, observations, mask, queries, output} = props;
    const trainingAndStatusViews = {
      positions,
      observations,
      mask,
      parameters: props.parameters,
      'output.residualSquared': output.residualSquared,
      'output.mean': output.mean,
      ...output.status
    };
    const queryViews = {
      queries,
      'output.values': output.values,
      'output.validity': output.validity
    };
    const views = {...trainingAndStatusViews, ...queryViews};
    validateGraphViewsBelongToGraph(id, graph, Object.values(views));
    // A zero-query submission never binds these views, which may end at the buffer boundary.
    validateGraphChunkBindingRanges(graph, id, queries.length > 0 ? views : trainingAndStatusViews);
    validateMaximumCount(
      id,
      'storage bindings',
      8,
      graph.device.limits.maxStorageBuffersPerShaderStage
    );
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'samplePairCapacity CSR columns or values',
      (positions.length + this.sampleCapacity) * Uint32Array.BYTES_PER_ELEMENT,
      'reduce samplePairCapacity or positions.length'
    );
    if (queries.length > 0) {
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        'queryPairCapacity CSR columns or values',
        this.queryCapacity * Uint32Array.BYTES_PER_ELEMENT,
        'reduce queryPairCapacity or queries.length'
      );
    }
    // Neighbor search packs up to three words per row; SpMV may use four partials per row.
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'positions.length or queries.length row scratch',
      Math.max(positions.length, queries.length) * 4 * Uint32Array.BYTES_PER_ELEMENT,
      'reduce positions.length or queries.length'
    );
    return createGlobalKrigingNodes(graph, {
      id,
      props,
      spatialContext: this.spatialContext,
      parameterSource: this.parameterSource,
      sampleCapacity: this.sampleCapacity,
      queryCapacity: this.queryCapacity,
      maximumIterations: this.maximumIterations,
      toleranceSquared: this.toleranceSquared
    });
  }
}
