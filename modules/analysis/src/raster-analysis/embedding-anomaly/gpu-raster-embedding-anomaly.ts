// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUGraphDataView as GraphDataView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
import {GPUSimilaritySearch} from '@luma.gl/graph/gpu-vector-search';
import {fp64arithmetic} from '@luma.gl/shaders';
import type {GPUStatusScalar} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  captureGraphCommandNodes,
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphViewsBelongToGraph,
  validateGPUStorageBindingByteLength,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {rasterBinding} from '../remote-sensing/raster-kernel-utils';
import {
  createRasterEmbeddingKernelNodes,
  getRasterEmbeddingChunkProps,
  planRasterEmbeddingChunks,
  validateRasterEmbeddingBindings,
  validateRasterEmbeddingViews,
  type RasterEmbeddingChunk,
  type RasterEmbeddingScalarView,
  type RasterEmbeddingView
} from '../raster-embeddings/raster-embedding-chunks';
import {
  createRasterEmbeddingMatrix,
  MAXIMUM_RASTER_EMBEDDING_DIMENSIONS,
  MAXIMUM_REFERENCE_RASTER_EMBEDDING_DIMENSIONS,
  validateRasterEmbeddingShape
} from '../raster-embeddings/raster-embedding-common';
import {
  getEmbeddingAnomalyFactorElementCount,
  getEmbeddingAnomalyFactorKernelSource,
  getEmbeddingAnomalyMahalanobisKernelSource
} from './embedding-anomaly-kernels';
import {getEmbeddingAnomalyNearestKernelSource} from './embedding-anomaly-nearest-kernels';
import {GPU_RASTER_EMBEDDING_ANOMALY_PARAMETER_LENGTH} from './embedding-anomaly-parameters';

/** Bounds the published search and range-safe refinement; no pixel-by-label matrix is allocated. */
export const MAXIMUM_RASTER_EMBEDDING_ANOMALY_LABEL_COUNT = 256;

// Whole embedding chunks fit their bindings. The published search also reserves alignment
// headroom in its uint32 tile limits, which can split each side into at most two tiles. Allow
// two initialization passes, two label preparation passes, four searches and one publication.
const MAXIMUM_NEAREST_LABEL_NODES_PER_CHUNK = 9;
const MINIMUM_NEAREST_LABEL_STORAGE_BINDING_BYTE_LENGTH = 512;

/** Per-submission diagnostics for the shared Mahalanobis model. Each view is one uint32. */
export type GPURasterEmbeddingAnomalyStatus = {
  /** 1 if the mean, covariance and regularization yielded a usable factor, 0 otherwise. */
  validity: GPUStatusScalar;
  /** 1 when the model has a detected nonpositive principal minor or Schur pivot, 0 otherwise. */
  notPositiveDefinite: GPUStatusScalar;
};

type MahalanobisModel = {
  method: 'mahalanobis';
  /** Packed mean with dimensions entries, e.g. from GPURasterEmbeddingCovariance. */
  mean: GraphDataView<'float32'>;
  /** Packed symmetric, row-major covariance with dimensions squared entries. */
  covariance: GraphDataView<'float32'>;
  /** Packed ridge parameter from getGPURasterEmbeddingAnomalyParameterValues; omit for zero. */
  parameters?: GraphDataView<'float32'>;
};

type NearestLabelModel = {
  method: 'nearest-label';
  /** Packed example matrix, label-major with dimensions components per example. */
  labelVectors: GraphDataView<'float32'>;
  /** Number of labelled examples, in [1, 256]. Indices are positions in labelVectors. */
  labelCount: number;
  /** Euclidean (default), or cosine distance 1 minus cosine similarity. */
  metric?: 'euclidean' | 'cosine';
};

/** Reference model for the per-pixel distance. */
export type GPURasterEmbeddingAnomalyModel = MahalanobisModel | NearestLabelModel;

/** Caller-owned outputs. Pixel views preserve the input pixel order and chunk boundaries. */
export type GPURasterEmbeddingAnomalyOutput = {
  /** One unsquared distance per pixel; NaN when invalid. */
  distance: RasterEmbeddingView<'float32'>;
  /** One uint32 per pixel; 1 means distance is usable and 0 means missing. */
  validity: RasterEmbeddingView<'uint32'>;
  /** Required for nearest-label only. Lowest index on ties; 0xffffffff when invalid. */
  nearestLabelIndex?: RasterEmbeddingView<'uint32'>;
  /**
   * Optional Mahalanobis-only chi-square upper tail at distance squared with dimensions degrees
   * of freedom. Calibrated for a Gaussian population with known mean and covariance; using
   * estimated statistics or ridge regularization generally changes the null distribution.
   */
  pValue?: RasterEmbeddingView<'float32'>;
  /** Required for Mahalanobis only. Describes the model, independent of the per-pixel mask. */
  status?: GPURasterEmbeddingAnomalyStatus;
};

/** Properties of {@link GPURasterEmbeddingAnomaly}. */
export type GPURasterEmbeddingAnomalyProps = {
  id?: string;
  pixelCount: number;
  /** 1–128 for Mahalanobis or 1–1024 for nearest-label. */
  dimensions: number;
  /** Decoded float32 vectors, packed pixel-major. Non-finite components invalidate the pixel. */
  vectors: RasterEmbeddingView<'float32'>;
  /** Nonzero keeps a pixel; zero excludes it. Matches the complete-pixel chunk boundaries. */
  mask?: RasterEmbeddingView<'uint32'>;
  model: GPURasterEmbeddingAnomalyModel;
  output: GPURasterEmbeddingAnomalyOutput;
};

/**
 * Reference-tier per-pixel anomaly distances in embedding space, preserving raster order.
 * Mahalanobis factors the regularized covariance once per submission and forward-solves per
 * pixel. Covariance must be exactly symmetric and finite in float32; no model is fit here.
 * Roundoff in ill-conditioned models can affect pivots or distances. Nearest-label seeds a bounded
 * refinement with the published top-1 search. Refinement ranks exponent-carrying Euclidean or
 * unit-vector chord distances before rounding the output. Nonfinite rows are excluded. Two zero
 * vectors have cosine distance zero, and exactly one zero vector gives distance one. Ties refer to
 * equal computed refined scores. Distance overflow after conversion makes a pixel invalid.
 *
 * Per-frame: the contents of all views, including reference vectors and ridge parameters.
 * Compile-time: pixelCount, dimensions, all view layouts and chunk boundaries, labelCount,
 * method, metric and which optional views exist. No affine is read because the distances are
 * in embedding space. Keep the input affine when interpreting the output raster.
 */
export class GPURasterEmbeddingAnomaly implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly props: GPURasterEmbeddingAnomalyProps;
  private readonly chunks: readonly RasterEmbeddingChunk[];
  private readonly inputs: readonly RasterEmbeddingScalarView[];
  private readonly outputs: readonly RasterEmbeddingScalarView[];
  private readonly commandNodes = new WeakMap<object, readonly GPUCommandNode[]>();

  constructor(props: GPURasterEmbeddingAnomalyProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'pixelCount',
      'dimensions',
      'vectors',
      'mask',
      'model',
      'output'
    ]);
    const id = captured.id ?? 'raster-embedding-anomaly';
    this.id = id;
    const sourceModel = captured.model;
    const method = sourceModel?.method;
    validateRequirement(
      id,
      method === 'mahalanobis' || method === 'nearest-label',
      'model.method must be mahalanobis or nearest-label'
    );
    const model: GPURasterEmbeddingAnomalyModel =
      method === 'mahalanobis'
        ? {method, ...captureConstructionFields(sourceModel, ['mean', 'covariance', 'parameters'])}
        : {
            method,
            ...captureConstructionFields(sourceModel, ['labelVectors', 'labelCount', 'metric'])
          };
    validateRequirement(
      id,
      captured.output != null,
      'output must supply distance and validity views'
    );
    const destinations = captureConstructionFields(captured.output, [
      'distance',
      'validity',
      'nearestLabelIndex',
      'pValue',
      'status'
    ]);
    const status =
      destinations.status &&
      captureWritableStatusFields(id, destinations.status, ['validity', 'notPositiveDefinite']);
    const output = {...destinations, status};
    this.props = {...captured, model, output};
    const {pixelCount, dimensions, vectors, mask} = captured;
    validateRasterEmbeddingShape(
      id,
      pixelCount,
      dimensions,
      model.method === 'mahalanobis'
        ? MAXIMUM_REFERENCE_RASTER_EMBEDDING_DIMENSIONS
        : MAXIMUM_RASTER_EMBEDDING_DIMENSIONS,
      false
    );
    validateViewLength(id, 'output.distance', output.distance, pixelCount);
    validateViewLength(id, 'output.validity', output.validity, pixelCount);
    this.chunks = planRasterEmbeddingChunks(
      id,
      pixelCount,
      {
        vectors: {view: vectors, format: 'float32', components: dimensions},
        mask: {view: mask, format: 'uint32', components: 1},
        'output.distance': {view: output.distance, format: 'float32', components: 1},
        'output.validity': {view: output.validity, format: 'uint32', components: 1},
        'output.nearestLabelIndex': {
          view: output.nearestLabelIndex,
          format: 'uint32',
          components: 1
        },
        'output.pValue': {view: output.pValue, format: 'float32', components: 1}
      },
      'vectors',
      1
    );
    const pixelInputs = mask ? [vectors, mask] : [vectors];
    const pixelOutputs = [output.distance, output.validity];
    if (model.method === 'mahalanobis') {
      validateRequirement(
        id,
        output.nearestLabelIndex === undefined,
        'output.nearestLabelIndex requires nearest-label'
      );
      validateRequirement(id, status !== undefined, 'output.status is required for mahalanobis');
      if (output.pValue) pixelOutputs.push(output.pValue);
      validateSinglePackedView(model.mean, ['float32'], `${id} model.mean`, id);
      validateSinglePackedView(model.covariance, ['float32'], `${id} model.covariance`, id);
      validateViewLength(id, 'model.mean', model.mean, dimensions);
      validateViewLength(id, 'model.covariance', model.covariance, dimensions * dimensions);
      const modelInputs = [model.mean, model.covariance];
      if (model.parameters) {
        validateSinglePackedView(model.parameters, ['float32'], `${id} model.parameters`, id);
        validateViewLength(
          id,
          'model.parameters',
          model.parameters,
          GPU_RASTER_EMBEDDING_ANOMALY_PARAMETER_LENGTH
        );
        modelInputs.push(model.parameters);
      }
      for (const [name, view] of [
        ['validity', status.validity],
        ['notPositiveDefinite', status.notPositiveDefinite]
      ] as const) {
        validateSinglePackedView(view, ['uint32'], `${id} output.status.${name}`, id);
        validateViewLength(id, `output.status.${name}`, view, 1);
      }
      const statusOutputs = [status.validity, status.notPositiveDefinite];
      this.inputs = [...pixelInputs, ...modelInputs];
      this.outputs = [...pixelOutputs, ...statusOutputs];
      validateRasterEmbeddingViews(id, this.inputs, this.outputs, [
        {inputs: modelInputs, outputs: statusOutputs},
        {inputs: [...pixelInputs, model.mean, status.validity], outputs: pixelOutputs}
      ]);
    } else {
      validateRequirement(
        id,
        output.pValue === undefined && status === undefined,
        'output.pValue and output.status require mahalanobis'
      );
      validateRequirement(
        id,
        output.nearestLabelIndex !== undefined,
        'output.nearestLabelIndex is required for nearest-label'
      );
      validateViewLength(id, 'output.nearestLabelIndex', output.nearestLabelIndex, pixelCount);
      validateRequirement(
        id,
        model.metric === undefined || model.metric === 'euclidean' || model.metric === 'cosine',
        'model.metric must be euclidean or cosine'
      );
      validateCapacity(
        id,
        'model.labelCount',
        model.labelCount,
        1,
        MAXIMUM_RASTER_EMBEDDING_ANOMALY_LABEL_COUNT
      );
      validateSinglePackedView(model.labelVectors, ['float32'], `${id} model.labelVectors`, id);
      validateViewLength(
        id,
        'model.labelVectors',
        model.labelVectors,
        model.labelCount * dimensions
      );
      this.inputs = [...pixelInputs, model.labelVectors];
      this.outputs = [...pixelOutputs, output.nearestLabelIndex];
      validateRasterEmbeddingViews(id, this.inputs, this.outputs, [
        {inputs: this.inputs, outputs: this.outputs}
      ]);
    }
    const chunkCount = this.chunks.filter(chunk => chunk.pixelCount > 0).length;
    this.estimatedCommandNodeCount =
      model.method === 'mahalanobis'
        ? 2 + chunkCount
        : 1 + MAXIMUM_NEAREST_LABEL_NODES_PER_CHUNK * chunkCount;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const cached = this.commandNodes.get(graph);
    if (cached) return cached as readonly GPUCommandNode<Parameters>[];
    const {id, props, chunks} = this;
    const {model, output} = props;
    const activeChunks = chunks.filter(chunk => chunk.pixelCount > 0);
    const {status} = output;
    validateGraphViewsBelongToGraph(id, graph, [...this.inputs, ...this.outputs]);
    validateGraphChunkBindingRanges(
      graph,
      id,
      model.method === 'mahalanobis'
        ? {
            'model.mean': model.mean,
            'model.covariance': model.covariance,
            'model.parameters': model.parameters,
            'output.status.validity': status?.validity,
            'output.status.notPositiveDefinite': status?.notPositiveDefinite
          }
        : {'model.labelVectors': model.labelVectors}
    );
    for (const [chunkIndex, chunk] of chunks.entries()) {
      if (chunk.pixelCount > 0) {
        validateGraphChunkBindingRanges(
          graph,
          id,
          Object.fromEntries(
            Object.entries(chunk.views).map(([name, view]) => [
              `${name} pixel chunk ${chunkIndex}`,
              view
            ])
          )
        );
      }
    }
    // Raster view extents above omit empty chunks. Reuse the family dispatch/metadata preflight.
    validateRasterEmbeddingBindings(
      graph,
      id,
      [],
      [],
      activeChunks.length,
      {output: {}},
      model.method === 'mahalanobis'
        ? Math.max(
            5 + Number(Boolean(model.parameters)),
            6 + Number(Boolean(props.mask)) + Number(Boolean(output.pValue))
          )
        : 7,
      chunks
    );
    const workgroupLimit = Math.min(
      graph.device.limits.maxComputeInvocationsPerWorkgroup,
      graph.device.limits.maxComputeWorkgroupSizeX
    );
    validateCapacity(id, 'kernel workgroup size', 64, 1, workgroupLimit);
    const nodes =
      model.method === 'mahalanobis'
        ? this.getMahalanobisNodes(graph, model, status!, activeChunks)
        : this.getNearestLabelNodes(graph, model, activeChunks);
    this.commandNodes.set(graph, nodes as readonly GPUCommandNode[]);
    return nodes;
  }

  private getMahalanobisNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    model: MahalanobisModel,
    status: GPURasterEmbeddingAnomalyStatus,
    chunks: readonly RasterEmbeddingChunk[]
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {dimensions} = props;
    const elementCount = getEmbeddingAnomalyFactorElementCount(dimensions);
    const byteLength = elementCount * Float32Array.BYTES_PER_ELEMENT;
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'Cholesky factor scratch',
      byteLength,
      'reduce dimensions'
    );
    validateCapacity(
      id,
      'Cholesky factor scratch byteLength',
      byteLength,
      1,
      graph.device.limits.maxBufferSize
    );
    const factorValues = createTransientView(graph, `${id}-factor-values`, 'float32', elementCount);
    const factor = createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-factor`,
      operation: 'GPURasterEmbeddingAnomaly',
      variant: 'factor',
      // contract-allow: single-invocation square-root-free Cholesky factors at most 128 dimensions.
      invocationCount: 1,
      // The bounded dispatcher requires at least two lanes and guards invocationCount.
      workgroupSize: 2,
      modules: [fp64arithmetic],
      bindings: [
        rasterBinding('meanValues', model.mean),
        rasterBinding('covariance', model.covariance),
        ...(model.parameters ? [rasterBinding('parameters', model.parameters)] : []),
        rasterBinding('factorValues', factorValues, true),
        rasterBinding('modelValidity', status.validity, true),
        rasterBinding('notPositiveDefinite', status.notPositiveDefinite, true)
      ],
      ...getEmbeddingAnomalyFactorKernelSource(dimensions, Boolean(model.parameters))
    });
    const scoreNodes = createRasterEmbeddingKernelNodes(
      graph,
      id,
      chunks.map((chunk, chunkIndex) => {
        const {vectors, mask, output, pixelCount} = getRasterEmbeddingChunkProps(props, chunk);
        return {
          id: `${id}-score-${chunkIndex}`,
          operation: 'GPURasterEmbeddingAnomaly',
          variant: 'mahalanobis',
          invocationCount: pixelCount,
          pixelCount,
          bindings: [
            rasterBinding('vectors', vectors),
            ...(mask ? [rasterBinding('mask', mask)] : []),
            rasterBinding('meanValues', model.mean),
            rasterBinding('factorValues', factorValues),
            rasterBinding('modelValidity', status.validity),
            rasterBinding('distance', output.distance, true),
            rasterBinding('validity', output.validity, true),
            ...(output.pValue ? [rasterBinding('pValue', output.pValue, true)] : [])
          ],
          ...getEmbeddingAnomalyMahalanobisKernelSource(
            dimensions,
            Boolean(mask),
            Boolean(output.pValue)
          )
        };
      })
    );
    return [factor, ...scoreNodes];
  }

  private getNearestLabelNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    model: NearestLabelModel,
    chunks: readonly RasterEmbeddingChunk[]
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    validateCapacity(
      id,
      'device maxStorageBufferBindingSize',
      graph.device.limits.maxStorageBufferBindingSize,
      MINIMUM_NEAREST_LABEL_STORAGE_BINDING_BYTE_LENGTH,
      Number.MAX_SAFE_INTEGER
    );
    const metric = model.metric ?? 'euclidean';
    const dataset = createRasterEmbeddingMatrix(
      model.labelVectors,
      model.labelCount,
      props.dimensions
    );
    const chunkProps = chunks.map(chunk => getRasterEmbeddingChunkProps(props, chunk));
    const searches = chunkProps.map(
      ({vectors, mask, pixelCount, dimensions, output}, chunkIndex) =>
        new GPUSimilaritySearch({
          id: `${id}-search-${chunkIndex}`,
          dataset,
          queries: createRasterEmbeddingMatrix(vectors, pixelCount, dimensions, mask),
          k: 1,
          metric: metric === 'cosine' ? 'cosine' : 'squared-euclidean',
          outputIds: output.nearestLabelIndex!,
          outputScores: output.distance,
          resultCounts: output.validity
        })
    );
    const searchNodes = captureGraphCommandNodes(graph, () => {
      for (const search of searches) search.addToGraph(graph);
    });
    const publishNodes = createRasterEmbeddingKernelNodes(
      graph,
      id,
      chunkProps.map(({vectors, mask, dimensions, output, pixelCount}, chunkIndex) => ({
        id: `${id}-score-${chunkIndex}`,
        operation: 'GPURasterEmbeddingAnomaly',
        variant: metric,
        invocationCount: pixelCount,
        pixelCount,
        bindings: [
          rasterBinding('vectors', vectors),
          rasterBinding('labelVectors', model.labelVectors),
          ...(mask ? [rasterBinding('mask', mask)] : []),
          rasterBinding('distance', output.distance, true),
          rasterBinding('validity', output.validity, true),
          rasterBinding('nearestLabelIndex', output.nearestLabelIndex!, true)
        ],
        ...getEmbeddingAnomalyNearestKernelSource(
          dimensions,
          model.labelCount,
          metric,
          Boolean(mask)
        )
      }))
    );
    return [...searchNodes, ...publishNodes];
  }
}
