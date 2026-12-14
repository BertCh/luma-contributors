// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUBoundedResultStatusPort} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import type {GPUViewFactorHitsOutput} from './gpu-view-factor-hits';
import {
  getRadiositySolveNodes,
  getRadiosityReductionShapes,
  getRadiositySpMVNodeAllowance
} from './radiosity-solve-nodes';
import {
  GPU_RADIOSITY_MAXIMUM_ITERATIONS,
  GPU_RADIOSITY_SOLVE_PARAMETER_LENGTH,
  GPU_VIEW_FACTOR_MAXIMUM_ELEMENT_COUNT,
  GPU_VIEW_FACTOR_MAXIMUM_RAY_COUNT,
  RADIOSITY_SOLVE_ID
} from './view-factor-radiosity-parameters';
import {captureRadiosityStatus, validateRadiosityView} from './view-factor-radiosity-views';

const STATUS_FIELDS = [
  'invalidCount',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'complete',
  'approximation',
  'inputIncomplete'
] as const;

/** Valid sparse view factors in element order, with a mandatory producer completeness certificate. */
export type GPURadiosityHits = Pick<
  GPUViewFactorHitsOutput,
  'offsets' | 'targets' | 'weights' | 'validity'
> & {
  status: Pick<GPUViewFactorHitsOutput['status'], 'complete'>;
};

/** Caller-owned scalar statuses, each one uint32 row. */
export type GPURadiositySolveStatus = Required<
  Pick<GPUBoundedResultStatusPort, Exclude<(typeof STATUS_FIELDS)[number], 'inputIncomplete'>>
> & {
  /** One if the supplied hit certificate is not 1. This suppresses the solve. */
  inputIncomplete: GraphDataView<'uint32'>;
};

/** Caller-owned outputs. */
export type GPURadiositySolveOutput = {
  /** Radiosity per element. Inactive rows and globally failed solves contain NaN. */
  radiosity: GraphDataView<'float32'>;
  /** Per-element result usability. A finite iterate at the budget limit is usable. */
  validity: GraphDataView<'uint32'>;
  /** One float32: absolute infinity norm of E + reflectance * F B - B at the returned iterate. */
  residual: GraphDataView<'float32'>;
  status: GPURadiositySolveStatus;
};

/** Sparse matrix, per-element materials, live tolerance and output bindings. */
export type GPURadiositySolveProps = {
  id?: string;
  hits: GPURadiosityHits;
  /** Nonnegative finite float32 emitted radiosity per active element. */
  emission: GraphDataView<'float32'>;
  /** Finite diffuse hemispherical reflectance in [0, 1) per active element. */
  reflectance: GraphDataView<'float32'>;
  parameters: GraphDataView<'float32'>;
  /** Maximum number of Jacobi updates from zero. Defaults to 64. */
  maximumIterations?: number;
  output: GPURadiositySolveOutput;
};

/**
 * Computes B = E + reflectance * F B using GPU-gated Jacobi sweeps from zero. E can include any
 * externally modelled source term. Directions escaping the sparse matrix contribute zero
 * incoming radiosity independently of that source term. Uses the measured directional factors
 * as supplied and leaves reciprocity errors unchanged.
 *
 * Per-frame: contents of all views, including the CSR and the absolute residual tolerance.
 * Compile-time: ID, view bindings and shape, maximumIterations. Each row must contain at most
 * GPU_VIEW_FACTOR_MAXIMUM_SAMPLES_PER_ELEMENT strictly ascending, unique, in-range targets
 * with finite nonnegative weights and no reference to an inactive element. Inactive rows must
 * be empty. A 2^-30 fixed-point upper bound on each row sum must be at most 1.0005, and its
 * product with the upper bound on reflectance must be strictly below one. The conservative
 * rounding can refuse inputs arbitrarily close to the contraction boundary.
 * CSR offsets start at zero and stay within capacity. The sparse product uses float32.
 * The residual subtracts the stored iterate from the larger of emission and reflected
 * exchange first, preserving small terms when the larger term cancels.
 *
 * A certified solve with valid materials publishes its last finite iterate even at a budget
 * exit. A malformed row, invalid tolerance, incomplete input or nonfinite iteration suppresses
 * all results. Complete and converged are both one only when the residual meets tolerance.
 * approximation flags a published budget-limited iterate. invalidCount counts malformed CSR
 * or material rows of certified inputs. Incomplete inputs skip row validation and report zero
 * invalidCount. Invalid runs have NaN residual and clear both stop flags. Replays start
 * from zero and rewrite every output.
 */
export class GPURadiositySolve implements GPUCommandNodeProducer {
  readonly id: string;
  readonly elementCount: number;
  readonly estimatedCommandNodeCount: number;

  private readonly plan: Required<Omit<GPURadiositySolveProps, 'id'>>;

  constructor(props: GPURadiositySolveProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'hits',
      'emission',
      'reflectance',
      'parameters',
      'maximumIterations',
      'output'
    ]);
    const id = captured.id ?? RADIOSITY_SOLVE_ID;
    this.id = id;
    const maximumIterations = captured.maximumIterations ?? 64;
    validateCapacity(
      id,
      'maximumIterations',
      maximumIterations,
      0,
      GPU_RADIOSITY_MAXIMUM_ITERATIONS,
      'GPU_RADIOSITY_MAXIMUM_ITERATIONS'
    );
    validateRequirement(
      id,
      captured.hits != null,
      'hits must supply packed CSR views and status.complete'
    );
    const hitPorts = captureConstructionFields(captured.hits, [
      'offsets',
      'targets',
      'weights',
      'validity',
      'status'
    ]);
    validateRequirement(id, hitPorts.status != null, 'hits.status.complete must be supplied');
    const hits = {...hitPorts, status: captureConstructionFields(hitPorts.status, ['complete'])};
    const {emission, reflectance, parameters} = captured;
    validateRadiosityView(id, 'hits.offsets', hits.offsets, 'uint32');
    const elementCount = hits.offsets.length - 1;
    this.elementCount = elementCount;
    validateCapacity(
      id,
      'hits.offsets elementCount',
      elementCount,
      1,
      GPU_VIEW_FACTOR_MAXIMUM_ELEMENT_COUNT,
      'GPU_VIEW_FACTOR_MAXIMUM_ELEMENT_COUNT'
    );
    validateRadiosityView(id, 'hits.targets', hits.targets, 'uint32');
    validateMaximumCount(
      id,
      'hits.targets capacity',
      hits.targets.length,
      GPU_VIEW_FACTOR_MAXIMUM_RAY_COUNT,
      'GPU_VIEW_FACTOR_MAXIMUM_RAY_COUNT'
    );
    validateRadiosityView(id, 'hits.weights', hits.weights, 'float32', hits.targets.length);
    validateRadiosityView(id, 'hits.validity', hits.validity, 'uint32', elementCount);
    validateRadiosityView(id, 'hits.status.complete', hits.status.complete, 'uint32', 1);
    validateRadiosityView(id, 'emission', emission, 'float32', elementCount);
    validateRadiosityView(id, 'reflectance', reflectance, 'float32', elementCount);
    validateRadiosityView(
      id,
      'parameters',
      parameters,
      'float32',
      GPU_RADIOSITY_SOLVE_PARAMETER_LENGTH
    );

    validateRequirement(id, captured.output != null, 'output must be supplied');
    const ports = captureConstructionFields(captured.output, [
      'radiosity',
      'validity',
      'residual',
      'status'
    ]);
    const status = captureRadiosityStatus(id, ports.status, STATUS_FIELDS);
    const output = {...ports, status};
    validateRadiosityView(id, 'output.radiosity', output.radiosity, 'float32', elementCount);
    validateRadiosityView(id, 'output.validity', output.validity, 'uint32', elementCount);
    validateRadiosityView(id, 'output.residual', output.residual, 'float32', 1);
    const {status: outputStatus, ...outputViews} = output;
    const {status: hitStatus, ...hitViews} = hits;
    const writable = {...outputViews, ...outputStatus};
    validateDisjointWritableViews(id, writable, {strictAlignedBindings: true});
    validateGraphOutputsDisjointFromInputs(id, writable, {
      ...Object.fromEntries(Object.entries(hitViews).map(([key, view]) => [`hits.${key}`, view])),
      'hits.status.complete': hitStatus.complete,
      emission,
      reflectance,
      parameters
    });
    const reductionCount = getRadiosityReductionShapes(elementCount).length;
    const multiplyCount = hits.targets.length > 0 ? getRadiositySpMVNodeAllowance(elementCount) : 0;
    this.estimatedCommandNodeCount =
      6 + reductionCount + (maximumIterations + 1) * (2 + reductionCount + multiplyCount);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.plan = {hits, emission, reflectance, parameters, maximumIterations, output};
  }

  /** Declares CSR validation, GPU-gated Jacobi sweeps and result/status publication. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {hits, emission, reflectance, parameters, output} = this.plan;
    const {status: hitStatus, ...hitViews} = hits;
    const {status, ...outputViews} = output;
    const views = [
      ...Object.values(hitViews),
      hitStatus.complete,
      emission,
      reflectance,
      parameters,
      ...Object.values(outputViews),
      ...Object.values(status)
    ];
    validateGraphViewsBelongToGraph(this.id, graph, views);
    validateRasterStorageBindings(
      graph,
      this.id,
      views.filter(view => view.length !== 0),
      {
        'material rows': 8 * this.elementCount,
        'residual rows': 4 * this.elementCount
      }
    );
    return getRadiositySolveNodes(graph, this.id, this.plan, this.elementCount);
  }
}
