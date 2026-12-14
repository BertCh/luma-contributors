// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {
  GPUIterationStatusPort,
  GPUInvalidStatusPort
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {SEGMENT_WORKGROUP_SIZE} from '../../analysis-core/kernels/sorted-segment-sums';
import {getEmbeddingMixtureNodes} from './embedding-mixture-nodes';
import {
  EMBEDDING_MIXTURE_PARAMETER_COUNT,
  GPU_EMBEDDING_MIXTURE_MAXIMUM_COMPONENT_COUNT,
  GPU_EMBEDDING_MIXTURE_MAXIMUM_DIMENSIONS,
  GPU_EMBEDDING_MIXTURE_MAXIMUM_ITERATIONS,
  GPU_EMBEDDING_MIXTURE_MAXIMUM_ROW_COUNT,
  GPU_EMBEDDING_MIXTURE_MAXIMUM_SWEEP_TERMS
} from './embedding-mixture-parameters';

/** Each field is a caller-owned scalar uint32 view. */
export type GPUEmbeddingMixtureStatus = Required<GPUIterationStatusPort & GPUInvalidStatusPort> & {
  /** Components with final effective mass at or below 2^-24. Zero for an invalid fit. */
  emptyComponentCount: GraphDataView<'uint32'>;
};

const STATUS_FIELDS = [
  'invalidCount',
  'emptyComponentCount',
  'iterationCount',
  'converged',
  'iterationLimitReached'
] as const satisfies readonly (keyof GPUEmbeddingMixtureStatus)[];

/** Caller-owned packed outputs. The component ordering is inherited from initialization. */
export type GPUEmbeddingMixtureOutput = {
  /** One component index per source row, with lowest-index ties and 0xffffffff for missing rows. */
  labels: GraphDataView<'uint32'>;
  /** One probability per row/component, row-major. Missing rows contain all zeros. */
  responsibilities: GraphDataView<'float32'>;
  /** Fitted weight per component. */
  weights: GraphDataView<'float32'>;
  /** Fitted means, component-major with dimension as the inner index. */
  means: GraphDataView<'float32'>;
  /** Diagonal variance in the same layout as means. Updated components include regularization. */
  variance: GraphDataView<'float32'>;
  /** Sum of natural-log densities of the usable rows under the returned model. */
  logLikelihood: GraphDataView<'float32'>;
  /** One for a valid model with at least one usable row, including a budget-limited fit. */
  validity: GraphDataView<'uint32'>;
  status: GPUEmbeddingMixtureStatus;
};

export type GPUEmbeddingMixtureProps = {
  id?: string;
  rowCount: number;
  dimensions: number;
  componentCount: number;
  /** Maximum number of EM updates. Defaults to 16. Zero evaluates only the initial model. */
  maximumIterations?: number;
  /** Flattened row-major float32 embeddings. Absolute values must be at most 2^30. */
  vectors: GraphDataView<'float32'>;
  /** One uint32 per source row. Zero excludes the row before numeric validation. */
  mask?: GraphDataView<'uint32'>;
  /** One float per component in [0, 1]; positive weights must be at least 2^-120. */
  initialWeights: GraphDataView<'float32'>;
  /** Component-major means, with absolute values at most 2^30. */
  initialMeans: GraphDataView<'float32'>;
  /** Component-major diagonal variances in [2^-32, 2^63]. */
  initialVariance: GraphDataView<'float32'>;
  /** Two float32 words packed by getGPUEmbeddingMixtureParameterValues. */
  parameters: GraphDataView<'float32'>;
  output: GPUEmbeddingMixtureOutput;
};

/**
 * Diagonal Gaussian mixture fit by deterministic, float32 expectation–maximization.
 *
 * Compile-time: id, rowCount, dimensions, componentCount, maximumIterations and view layouts
 * (including mask presence). Per-frame: all view contents, including settings and initialization.
 * Each execution starts from the supplied model and normalizes its positive weights.
 *
 * One iteration comprises a population-moment update followed by evaluation of that model.
 * Convergence uses the absolute mean of per-row log-likelihood changes, strictly below tolerance.
 * Both models use a common per-row density reference for this comparison. The reported total
 * log likelihood is rounded independently. Centered mean offsets are retained through the
 * variance pass before the fitted means are rounded for publication and the next update.
 * A component with effective mass at or below 2^-24 retains its mean and variance and receives
 * zero weight on update. No component is reseeded. The status measures mass in the final
 * evaluation, including when the budget is zero. A valid budget exit keeps the fit and scores.
 *
 * Unmasked nonfinite/out-of-range rows are excluded and counted in status.invalidCount.
 * No usable rows or bad initial values/settings publish NaN parameters and likelihood, missing
 * labels, zero responsibilities and validity zero. All status words are rewritten on replay.
 * This is a local fit from one initialization. Values close to a tie, empty-mass threshold or
 * convergence threshold can depend on float32 rounding.
 */
export class GPUEmbeddingMixture implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: Readonly<GPUEmbeddingMixtureProps>;
  readonly maximumIterations: number;
  readonly estimatedCommandNodeCount: number;
  private readonly commandNodes = new WeakMap<object, readonly GPUCommandNode[]>();

  constructor(props: GPUEmbeddingMixtureProps) {
    const snapshot = captureConstructionFields(props, [
      'id',
      'rowCount',
      'dimensions',
      'componentCount',
      'maximumIterations',
      'vectors',
      'mask',
      'initialWeights',
      'initialMeans',
      'initialVariance',
      'parameters',
      'output'
    ]);
    const id = snapshot.id ?? 'embedding-mixture';
    validateRequirement(
      id,
      snapshot.output !== null && typeof snapshot.output === 'object',
      'output must be a map of caller-owned graph views'
    );
    const output = captureConstructionFields(snapshot.output, [
      'labels',
      'responsibilities',
      'weights',
      'means',
      'variance',
      'logLikelihood',
      'validity',
      'status'
    ]);
    validateRequirement(
      id,
      output.status !== null && typeof output.status === 'object',
      'output.status must contain all five caller-owned uint32 views'
    );
    const status = captureWritableStatusFields(id, output.status, STATUS_FIELDS);
    this.props = Object.freeze({...snapshot, output: Object.freeze({...output, status})});
    this.id = id;
    this.maximumIterations = snapshot.maximumIterations ?? 16;
    const {rowCount, dimensions, componentCount} = snapshot;
    validateCapacity(id, 'rowCount', rowCount, 1, GPU_EMBEDDING_MIXTURE_MAXIMUM_ROW_COUNT);
    validateCapacity(id, 'dimensions', dimensions, 1, GPU_EMBEDDING_MIXTURE_MAXIMUM_DIMENSIONS);
    validateCapacity(
      id,
      'componentCount',
      componentCount,
      1,
      GPU_EMBEDDING_MIXTURE_MAXIMUM_COMPONENT_COUNT
    );
    validateCapacity(
      id,
      'maximumIterations',
      this.maximumIterations,
      0,
      GPU_EMBEDDING_MIXTURE_MAXIMUM_ITERATIONS
    );
    validateCapacity(
      id,
      'rowCount * dimensions * componentCount',
      rowCount * dimensions * componentCount,
      1,
      GPU_EMBEDDING_MIXTURE_MAXIMUM_SWEEP_TERMS
    );

    const coefficientCount = componentCount * dimensions;
    const layouts = [
      ['vectors', snapshot.vectors, 'float32', rowCount * dimensions],
      ['initialWeights', snapshot.initialWeights, 'float32', componentCount],
      ['initialMeans', snapshot.initialMeans, 'float32', coefficientCount],
      ['initialVariance', snapshot.initialVariance, 'float32', coefficientCount],
      ['parameters', snapshot.parameters, 'float32', EMBEDDING_MIXTURE_PARAMETER_COUNT],
      ['output.labels', output.labels, 'uint32', rowCount],
      ['output.responsibilities', output.responsibilities, 'float32', rowCount * componentCount],
      ['output.weights', output.weights, 'float32', componentCount],
      ['output.means', output.means, 'float32', coefficientCount],
      ['output.variance', output.variance, 'float32', coefficientCount],
      ['output.logLikelihood', output.logLikelihood, 'float32', 1],
      ['output.validity', output.validity, 'uint32', 1]
    ] as const;
    const identity = {id, contributor: 'GPUEmbeddingMixture'};
    for (const [name, view, format, length] of layouts) {
      validateSinglePackedView(view, [format], identity, name);
      validateViewLength(id, name, view, length);
    }
    if (snapshot.mask !== undefined) {
      validateSinglePackedView(snapshot.mask, ['uint32'], identity, 'mask');
      validateViewLength(id, 'mask', snapshot.mask, rowCount);
    }
    for (const field of STATUS_FIELDS) {
      const name = `output.status.${field}`;
      validateSinglePackedView(status[field], ['uint32'], identity, name);
      validateViewLength(id, name, status[field], 1);
    }
    const destinations = {
      'output.labels': output.labels,
      'output.responsibilities': output.responsibilities,
      'output.weights': output.weights,
      'output.means': output.means,
      'output.variance': output.variance,
      'output.logLikelihood': output.logLikelihood,
      'output.validity': output.validity,
      ...Object.fromEntries(STATUS_FIELDS.map(field => [`output.status.${field}`, status[field]]))
    };
    validateDisjointWritableViews(id, destinations, {strictAlignedBindings: true});
    validateGraphOutputsDisjointFromInputs(id, destinations, {
      vectors: snapshot.vectors,
      mask: snapshot.mask,
      initialWeights: snapshot.initialWeights,
      initialMeans: snapshot.initialMeans,
      initialVariance: snapshot.initialVariance,
      parameters: snapshot.parameters
    });
    const reductionPasses = rowCount <= SEGMENT_WORKGROUP_SIZE ? 1 : 2;
    this.estimatedCommandNodeCount =
      6 + reductionPasses + this.maximumIterations * (4 + 3 * reductionPasses);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const cached = this.commandNodes.get(graph);
    if (cached) return cached as readonly GPUCommandNode<Parameters>[];
    const nodes = Object.freeze(getEmbeddingMixtureNodes(graph, this));
    this.commandNodes.set(graph, nodes as readonly GPUCommandNode[]);
    return nodes;
  }
}
