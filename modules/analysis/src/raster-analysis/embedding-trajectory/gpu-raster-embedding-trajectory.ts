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
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateGPUStorageBindingByteLength,
  validateGraphPorts,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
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
  MAXIMUM_RASTER_EMBEDDING_DIMENSIONS,
  MAXIMUM_RASTER_EMBEDDING_ELEMENT_COUNT,
  validateRasterEmbeddingShape
} from '../raster-embeddings/raster-embedding-common';
import {
  getAnnualEmbeddingPackKernel,
  getRasterEmbeddingTrajectoryKernels
} from './embedding-trajectory-kernels';
import {
  GPU_RASTER_EMBEDDING_TRAJECTORY_PARAMETER_LENGTH,
  MAXIMUM_RASTER_EMBEDDING_TRAJECTORY_YEAR_COUNT
} from './embedding-trajectory-parameters';

const OUTPUT_FIELDS = [
  'similarity',
  'similarityValidity',
  'netAngle',
  'largestStepYearIndex',
  'largestStepAngle',
  'cumulativeAngle',
  'validity'
] as const;
const TRAJECTORY_KERNELS_PER_CHUNK = 2;

/** Caller-owned trajectory destinations. Invalid floats are NaN and invalid flags are zero. */
export type GPURasterEmbeddingTrajectoryOutput = {
  /** Cosine to the base year, one per pixel and year, in pixel-major order. */
  similarity: RasterEmbeddingView<'float32'>;
  /** One where both the base and compared year are usable, with the same layout as similarity. */
  similarityValidity: RasterEmbeddingView<'uint32'>;
  /** Angle in radians from the base year to the last year, one per pixel. Uses the last year's similarityValidity. */
  netAngle: RasterEmbeddingView<'float32'>;
  /** End year of the largest consecutive step, zero-based. Equal angular distances choose the lowest index.
   * One per pixel; 0xffffffff if any year is unusable or the stack contains a single year.
   */
  largestStepYearIndex: RasterEmbeddingView<'uint32'>;
  /** Largest consecutive step angle in radians, one per pixel. NaN if any year is unusable or there is no step. */
  largestStepAngle: RasterEmbeddingView<'float32'>;
  /** Sum of all consecutive step angles in radians, one per pixel. Zero for a usable single year. */
  cumulativeAngle: RasterEmbeddingView<'float32'>;
  /** One per pixel, one if every year is usable, independent of the base year parameter. */
  validity: RasterEmbeddingView<'uint32'>;
};

type TrajectoryFields = {
  id?: string;
  pixelCount: number;
  /** Years in chronological order, from 1 through 64. */
  yearCount: number;
  /** Components per embedding, from 1 through 1,024. */
  dimensions: number;
  /** One packed uint32 base year index, written with getGPURasterEmbeddingTrajectoryParameterValues. */
  parameters: GraphDataView<'uint32'>;
  output: GPURasterEmbeddingTrajectoryOutput;
};

export type GPURasterEmbeddingTrajectoryProps = TrajectoryFields &
  (
    | {
        /** Decoded float32 vectors, indexed by (pixel * yearCount + yearIndex) * dimensions + band. */
        vectors: RasterEmbeddingView<'float32'>;
        /** Optional uint32 QA, indexed by pixel * yearCount + yearIndex. Nonzero keeps the vector. */
        mask?: RasterEmbeddingView<'uint32'>;
        annual?: never;
      }
    | {
        /** One view per year in chronological order. Vectors use pixel * dimensions + band.
         * Each optional mask has one uint32 per pixel. Nonzero keeps the vector.
         * All annual views and outputs share the same complete-pixel chunk boundaries.
         */
        annual: readonly {
          vectors: RasterEmbeddingView<'float32'>;
          mask?: RasterEmbeddingView<'uint32'>;
        }[];
        vectors?: never;
        mask?: never;
      }
  );

/**
 * Measures each pixel's angular path through a stack of aligned embedding rasters.
 * Usable vectors pass the optional mask, contain finite components and have nonzero norm.
 * This includes vectors whose nonzero components are all subnormal.
 * Base-year comparisons use pairwise validity. The full path requires every year and never
 * bridges gaps. An out-of-range base year in the parameter view invalidates only base comparisons.
 * Inputs and outputs preserve the caller's raster pixel order and complete-pixel chunk boundaries.
 * Annual views are interleaved into graph-owned scratch on each submission.
 *
 * Compile-time: pixelCount, yearCount, dimensions, all view layouts, and mask presence.
 * Per-frame: the contents of the embedding, mask, and parameter views.
 */
export class GPURasterEmbeddingTrajectory implements GPUCommandNodeProducer {
  readonly id: string;
  /** One metadata upload, two trajectory kernels per nonempty chunk, and one pack kernel per annual view and chunk. */
  readonly estimatedCommandNodeCount: number;
  private readonly props: TrajectoryFields & {
    vectors?: RasterEmbeddingView<'float32'>;
    mask?: RasterEmbeddingView<'uint32'>;
  };
  private readonly chunks: readonly RasterEmbeddingChunk[];
  private readonly inputs: readonly RasterEmbeddingScalarView[];
  private readonly usesAnnualViews: boolean;
  private readonly hasMask: boolean;

  constructor(props: GPURasterEmbeddingTrajectoryProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'pixelCount',
      'yearCount',
      'dimensions',
      'vectors',
      'mask',
      'annual',
      'parameters',
      'output'
    ]);
    const {pixelCount, yearCount, dimensions, vectors, mask, annual, parameters} = captured;
    const id = captured.id ?? 'raster-embedding-trajectory';
    this.id = id;
    validateRequirement(
      id,
      captured.output !== null && typeof captured.output === 'object',
      'output must be a map of caller-owned graph views'
    );
    const output = captureConstructionFields(captured.output, OUTPUT_FIELDS);
    this.props = {pixelCount, yearCount, dimensions, vectors, mask, parameters, output};
    validateRasterEmbeddingShape(
      id,
      pixelCount,
      dimensions,
      MAXIMUM_RASTER_EMBEDDING_DIMENSIONS,
      false
    );
    validateCapacity(id, 'yearCount', yearCount, 1, MAXIMUM_RASTER_EMBEDDING_TRAJECTORY_YEAR_COUNT);
    this.usesAnnualViews = annual !== undefined;
    if (this.usesAnnualViews) {
      validateRequirement(
        id,
        vectors === undefined && mask === undefined,
        'annual requires vectors and mask to be omitted'
      );
      validateRequirement(
        id,
        Array.isArray(annual) && annual.length === yearCount,
        'annual must contain exactly yearCount entries'
      );
    }
    const annualInputs = Array.from(annual ?? [], (year, yearIndex) => {
      validateRequirement(
        id,
        year !== null && typeof year === 'object',
        `annual.${yearIndex} must be a map of graph views`
      );
      return captureConstructionFields(year, ['vectors', 'mask']);
    });
    this.hasMask = Boolean(mask) || annualInputs.some(year => Boolean(year.mask));
    const inputFields: Parameters<typeof planRasterEmbeddingChunks>[2] = {};
    if (this.usesAnnualViews) {
      for (const [yearIndex, year] of annualInputs.entries()) {
        inputFields[`annual.${yearIndex}.vectors`] = {
          view: year.vectors,
          format: 'float32',
          components: dimensions
        };
        inputFields[`annual.${yearIndex}.mask`] = {
          view: year.mask,
          format: 'uint32',
          components: 1
        };
      }
    } else {
      inputFields['vectors'] = {
        view: vectors,
        format: 'float32',
        components: yearCount * dimensions
      };
      inputFields['mask'] = {view: mask, format: 'uint32', components: yearCount};
    }
    const fields = {
      ...inputFields,
      'output.similarity': {view: output.similarity, format: 'float32', components: yearCount},
      'output.similarityValidity': {
        view: output.similarityValidity,
        format: 'uint32',
        components: yearCount
      },
      'output.netAngle': {view: output.netAngle, format: 'float32', components: 1},
      'output.largestStepYearIndex': {
        view: output.largestStepYearIndex,
        format: 'uint32',
        components: 1
      },
      'output.largestStepAngle': {view: output.largestStepAngle, format: 'float32', components: 1},
      'output.cumulativeAngle': {view: output.cumulativeAngle, format: 'float32', components: 1},
      'output.validity': {view: output.validity, format: 'uint32', components: 1}
    } as const;
    validateGraphPorts(
      id,
      {
        ...Object.fromEntries(Object.entries(fields).map(([name, field]) => [name, field.view])),
        parameters
      },
      {
        ...Object.fromEntries(
          Object.entries(fields).map(([name, field]) => [
            name,
            {
              required: name !== 'mask' && !name.endsWith('.mask'),
              viewType: 'either',
              formats: [field.format]
            }
          ])
        ),
        parameters: {required: true, viewType: 'data', formats: ['uint32']}
      }
    );
    validateSinglePackedView(
      parameters,
      ['uint32'],
      {id, contributor: 'GPURasterEmbeddingTrajectory'},
      'parameters'
    );
    validateRequirement(
      id,
      parameters.length === GPU_RASTER_EMBEDDING_TRAJECTORY_PARAMETER_LENGTH,
      'parameters must hold exactly one uint32 base year index'
    );
    if (!this.usesAnnualViews) {
      validateRequirement(
        id,
        vectors?.length === pixelCount * yearCount * dimensions,
        'vectors must hold pixelCount times yearCount times dimensions entries'
      );
    }
    const kernelsPerChunk = TRAJECTORY_KERNELS_PER_CHUNK + annualInputs.length;
    this.chunks = planRasterEmbeddingChunks(
      id,
      pixelCount,
      fields,
      this.usesAnnualViews ? 'annual.0.vectors' : 'vectors',
      kernelsPerChunk
    );
    if (this.usesAnnualViews) {
      for (const [chunkIndex, chunk] of this.chunks.entries()) {
        validateCapacity(
          id,
          `annual chunk ${chunkIndex} interleaved element count`,
          chunk.pixelCount * yearCount * dimensions,
          0,
          MAXIMUM_RASTER_EMBEDDING_ELEMENT_COUNT
        );
      }
    }
    const rasterInputs = Object.values(inputFields).flatMap(field =>
      field.view ? [field.view] : []
    );
    this.inputs = [...rasterInputs, parameters];
    validateRasterEmbeddingViews(id, this.inputs, Object.values(output), [
      {
        inputs: this.usesAnnualViews ? [parameters] : this.inputs,
        outputs: [output.similarity, output.similarityValidity, output.netAngle]
      },
      {
        inputs: this.usesAnnualViews ? [] : rasterInputs,
        outputs: [
          output.largestStepYearIndex,
          output.largestStepAngle,
          output.cumulativeAngle,
          output.validity
        ]
      }
    ]);
    this.estimatedCommandNodeCount =
      1 + kernelsPerChunk * this.chunks.filter(chunk => chunk.pixelCount > 0).length;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {yearCount, dimensions, parameters, output} = this.props;
    // Empty chunks retain their ownership check but are never bound.
    validateGraphViewsBelongToGraph(this.id, graph, [...this.inputs, ...Object.values(output)]);
    const dispatchedViews = this.chunks.flatMap((chunk, chunkIndex) =>
      chunk.pixelCount === 0
        ? []
        : Object.entries(chunk.views).map(
            ([name, view]) => [`${name} dispatch chunk ${chunkIndex}`, view] as const
          )
    );
    validateGraphChunkBindingRanges(graph, this.id, Object.fromEntries(dispatchedViews));
    const sharedBindings = {parameters, output: {}};
    validateRasterEmbeddingBindings(
      graph,
      this.id,
      [parameters],
      [],
      this.estimatedCommandNodeCount - 1,
      sharedBindings,
      // Trajectory stages bind five storage views plus the optional mask; packing uses at most four.
      5 + Number(this.hasMask),
      this.chunks
    );
    if (this.usesAnnualViews) {
      for (const [chunkIndex, chunk] of this.chunks.entries()) {
        if (chunk.pixelCount === 0) continue;
        const name = `annual chunk ${chunkIndex} interleaved vectors`;
        const byteLength =
          chunk.pixelCount * yearCount * dimensions * Float32Array.BYTES_PER_ELEMENT;
        validateCapacity(
          this.id,
          `${name} byteLength`,
          byteLength,
          1,
          graph.device.limits.maxBufferSize
        );
        validateGPUStorageBindingByteLength(
          graph.device,
          this.id,
          name,
          byteLength,
          'reduce the chunk pixel count'
        );
      }
    }
    const kernels = this.chunks.flatMap((chunk, chunkIndex) => {
      if (chunk.pixelCount === 0) return [];
      const id = `${this.id}-chunk-${chunkIndex}`;
      const packed = getRasterEmbeddingChunkProps(this.props, chunk);
      const pixelYearCount = chunk.pixelCount * yearCount;
      const vectors = this.usesAnnualViews
        ? createTransientView(graph, `${id}-annual-vectors`, 'float32', pixelYearCount * dimensions)
        : packed.vectors!;
      const mask =
        this.usesAnnualViews && this.hasMask
          ? createTransientView(graph, `${id}-annual-mask`, 'uint32', pixelYearCount)
          : packed.mask;
      const trajectory = {...packed, vectors, mask};
      const packKernels = this.usesAnnualViews
        ? Array.from({length: yearCount}, (_, yearIndex) =>
            getAnnualEmbeddingPackKernel(
              id,
              trajectory,
              yearIndex,
              chunk.views[`annual.${yearIndex}.vectors`],
              chunk.views[`annual.${yearIndex}.mask`]
            )
          )
        : [];
      return [...packKernels, ...getRasterEmbeddingTrajectoryKernels(id, trajectory)];
    });
    return createRasterEmbeddingKernelNodes(graph, this.id, kernels);
  }
}
