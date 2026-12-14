// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUGraphDataView as GraphDataView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {Buffer} from '@luma.gl/core/api';
import {GPUKMeans} from '@luma.gl/graph/gpu-vector-search';
import {
  captureGraphCommandNodes,
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createRasterEmbeddingMatrix,
  validateRasterEmbeddingShape,
  validateRasterEmbeddingVectors
} from './raster-embedding-common';

/** Largest `maximumIterations`: every Lloyd iteration adds assignment and reduction passes to the graph. */
export const MAXIMUM_RASTER_EMBEDDING_KMEANS_ITERATIONS = 64;

/** Caller-owned outputs of {@link GPURasterEmbeddingKMeans}. */
export type GPURasterEmbeddingKMeansOutput = {
  /** Cluster of each pixel in `[0, clusterCount)`; `0xffffffff` for invalid pixels. */
  labels: GraphDataView<'uint32'>;
  /** Cluster centres, `cluster * dimensions + band`. An empty cluster keeps its previous centre. */
  centroids: GraphDataView<'float32'>;
  /** Pixels in each cluster, `clusterCount` entries. */
  counts: GraphDataView<'uint32'>;
  /** Optional `[iterationCount, changedLabels, converged]`. */
  status?: GraphDataView<'uint32'>;
};

/** Named stopping evidence for the last completed Lloyd assignment. */
export type GPURasterEmbeddingKMeansStatus = {
  iterationCount: number;
  changedLabels: number;
  converged: boolean;
};

/** Decodes `[iterationCount, changedLabels, converged]`; convergence means no changed labels. */
export function decodeGPURasterEmbeddingKMeansStatus(
  data: Uint32Array | Uint8Array | ArrayBuffer
): GPURasterEmbeddingKMeansStatus {
  const id = 'decodeGPURasterEmbeddingKMeansStatus';
  const byteLength = data.byteLength;
  validateRequirement(
    id,
    byteLength % 4 === 0 && byteLength >= 12,
    `status must contain at least three whole uint32 elements; received ${byteLength} bytes`
  );
  // DataView also handles byte reads starting at an unaligned byte offset.
  const bytes =
    data instanceof ArrayBuffer
      ? new DataView(data)
      : new DataView(data.buffer, data.byteOffset, byteLength);
  return {
    iterationCount: bytes.getUint32(0, true),
    changedLabels: bytes.getUint32(4, true),
    converged: bytes.getUint32(8, true) !== 0
  };
}

/** Outputs with stopping evidence, including graph-owned status when the caller omits it. */
export type GPURasterEmbeddingKMeansResult = GPURasterEmbeddingKMeansOutput & {
  status: GraphDataView<'uint32'>;
};

/** Properties of {@link GPURasterEmbeddingKMeans}. */
export type GPURasterEmbeddingKMeansProps = {
  id?: string;
  pixelCount: number;
  /** Vector length, in `[1, 128]`. */
  dimensions: number;
  vectors: GraphDataView<'float32'>;
  /** Per-pixel QA; zero excludes the pixel. A pixel with a non-finite component is excluded too. */
  mask?: GraphDataView<'uint32'>;
  /** Number of clusters, at least 1. */
  clusterCount: number;
  /** Lloyd iterations encoded in the graph, in `[1, 64]`; later ones do nothing once labels stop changing. Defaults to 10. */
  maximumIterations?: number;
  output: GPURasterEmbeddingKMeansOutput;
};

/**
 * Unsupervised clustering of an embedding raster: k-means (Lloyd) on the vectors, as Google
 * suggests for AlphaEarth. It runs the published `GPUKMeans` of `@luma.gl/graph/gpu-vector-search`
 * on the raster's vectors, so seeding is that class's deterministic evenly spaced valid rows
 * (not k-means++) and the centres are Euclidean means. Normalize the vectors first
 * (`GPURasterEmbeddingDequantize` with `normalize`) for a clustering by direction. The 2-D
 * `GPUSpatialKMeans` of `gpu-spatial-analysis` is a different contract for planar points.
 *
 * Per-frame: the contents of the views. Compile-time: `pixelCount`, `dimensions`, `clusterCount`,
 * `maximumIterations` and which optional views exist.
 * Packed vectors accept 1–128 dimensions; maximumIterations is at most 64 for the whole raster.
 */
export class GPURasterEmbeddingKMeans implements GPUCommandNodeProducer {
  readonly id: string;
  private readonly clustering: GPUKMeans;
  private readonly results = new WeakMap<object, GPURasterEmbeddingKMeansResult>();
  private readonly commandNodes = new WeakMap<object, readonly GPUCommandNode[]>();

  constructor(readonly props: GPURasterEmbeddingKMeansProps) {
    props = {...props, output: {...props.output}};
    this.props = props;
    const id = props.id ?? 'raster-embedding-kmeans';
    this.id = id;
    const {pixelCount, dimensions, output} = props;
    validateRasterEmbeddingShape(id, pixelCount, dimensions);
    validateRasterEmbeddingVectors(
      id,
      'vectors',
      props.vectors,
      pixelCount,
      dimensions,
      props.mask
    );
    validateCapacity(id, 'clusterCount', props.clusterCount);
    validateCapacity(
      id,
      'maximumIterations',
      props.maximumIterations ?? 10,
      1,
      MAXIMUM_RASTER_EMBEDDING_KMEANS_ITERATIONS
    );
    this.clustering = new GPUKMeans({
      id,
      dataset: createRasterEmbeddingMatrix(props.vectors, pixelCount, dimensions, props.mask),
      clusterCount: props.clusterCount,
      centroids: output.centroids,
      labels: output.labels,
      counts: output.counts,
      status: output.status,
      maxIterations: props.maximumIterations
    });
  }

  /** Materializes unscheduled passes and exposes their output views for this graph. */
  getResult<Parameters>(graph: GPUCommandGraph<Parameters>): GPURasterEmbeddingKMeansResult {
    this.getCommandNodes(graph);
    return this.results.get(graph)!;
  }

  /** Returns the published k-means passes without scheduling them. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const cached = this.commandNodes.get(graph);
    if (cached) return cached as readonly GPUCommandNode<Parameters>[];
    const {props} = this;
    const status =
      props.output.status ??
      createTransientView(
        graph,
        `${this.id}-status`,
        'uint32',
        3,
        Buffer.STORAGE | Buffer.COPY_SRC
      );
    const clustering = props.output.status
      ? this.clustering
      : new GPUKMeans({
          id: this.id,
          dataset: createRasterEmbeddingMatrix(
            props.vectors,
            props.pixelCount,
            props.dimensions,
            props.mask
          ),
          clusterCount: props.clusterCount,
          centroids: props.output.centroids,
          labels: props.output.labels,
          counts: props.output.counts,
          status,
          maxIterations: props.maximumIterations
        });
    const nodes = Object.freeze(
      captureGraphCommandNodes(graph, () => clustering.addToGraph(graph))
    );
    this.results.set(graph, Object.freeze({...props.output, status}));
    this.commandNodes.set(graph, nodes as readonly GPUCommandNode[]);
    return nodes;
  }
}
