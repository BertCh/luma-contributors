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
import {
  GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {SEGMENT_TABLE_STRIDE} from '../segment-intersection/segment-intersection-wgsl';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GEOMETRY_QUANTIZATION_EXTENT_WORDS,
  GEOMETRY_QUANTIZATION_STAGING_WORDS_PER_VERTEX,
  GPU_GEOMETRY_QUANTIZATION_MAXIMUM_COVERAGE_VERTICES,
  GPU_GEOMETRY_QUANTIZATION_MAXIMUM_BITS,
  GPU_GEOMETRY_QUANTIZATION_MAXIMUM_LEVELS,
  GPU_GEOMETRY_QUANTIZATION_MAXIMUM_VERTICES,
  GPU_GEOMETRY_QUANTIZATION_WORDS_PER_VERTEX
} from './geometry-quantization-parameters';
import {
  GEOMETRY_COVERAGE_SETUP_NODE_COUNT,
  GEOMETRY_COVERAGE_LEVEL_NODE_ALLOWANCE
} from './geometry-quantization-coverage-nodes';
import {
  captureGeometryQuantizationDecode,
  GEOMETRY_QUANTIZATION_DECODE_NODE_COUNT,
  getGeometryQuantizationDecodeNodes,
  validateCodecDestinations,
  type GPUGeometryQuantizationDecodeProps
} from './geometry-quantization-decode';
import {getGeometryQuantizationNodes} from './geometry-quantization-nodes';

const STATUS_FIELDS = [
  'invalidCount',
  'complete',
  'approximation',
  'iterationCount',
  'converged',
  'iterationLimitReached'
] as const;

const LEVEL_VIEW_FIELDS = [
  'words',
  'wordOffsets',
  'byteCounts',
  'positions',
  'partOffsets',
  'errors'
] as const;

// Covers the fixed setup, the bounded Douglas–Peucker round and its publication.
const SETUP_NODE_ALLOWANCE = 16;
// Covers the six level passes and the packed GPUScan hierarchy at the position cap.
const LEVEL_NODE_ALLOWANCE = 22;

export type GPUGeometryQuantizationLevelOutput = {
  /** Compile-time grid bits per axis, from 1 through 16. */
  bits: number;
  /** Little-endian packed payload, capacity at least twice the input vertex count. */
  words: GraphDataView<'uint32'>;
  /** One word offset per input feature, plus a terminal word offset. */
  wordOffsets: GraphDataView<'uint32'>;
  /** Bytes including the coverage version tag and excluding word padding. Zero means no payload. */
  byteCounts: GraphDataView<'uint32'>;
  /** Decoded float32 positions in input feature and part order. Capacity at least positions.length. */
  positions: GraphDataView<'float32x2'>;
  /** One decoded vertex offset per input part, plus a terminal offset. Invalid parts are empty. */
  partOffsets: GraphDataView<'uint32'>;
  /**
   * One row per input feature: [continuous symmetric boundary Hausdorff, reserved zero,
   * area change, length change]. Distances and changes use float32 arithmetic. Subnormal
   * results may flush to zero. Changes are decoded minus source in native square and linear
   * units. An invalid feature has four NaNs.
   */
  errors: GraphDataView<'float32x4'>;
};

export type GPUGeometryQuantizationStatus = Required<
  Pick<GPUBoundedResultStatusPort, (typeof STATUS_FIELDS)[number]>
>;

export type GPUGeometryQuantizationOutput = {
  levels: readonly GPUGeometryQuantizationLevelOutput[];
  /** One row per input feature, nonzero if all levels contain a report and a payload. */
  validity: GraphDataView<'uint32'>;
  /** Identity feature map, including rows with validity zero. */
  sourceFeatureRows: GraphDataView<'uint32'>;
  /**
   * invalidCount counts input features rejected for any reason. complete certifies all features
   * were processed and the simplifier converged. In coverage mode it also certifies that every
   * level passed the topology checks and its measured error stayed within its tolerance.
   * approximation is always one for the lossy grid and simplification. In coverage mode
   * iterationCount counts level proposals on a usable tile, and iterationLimitReached records
   * exhausted line or topology repair budgets. In coverage mode converged refers to those
   * budgets and complete also accounts for topology and distance.
   */
  status: GPUGeometryQuantizationStatus;
};

export type GPUGeometryQuantizationProps = {
  mode?: 'round-trip';
  /**
   * Opt in to coverage-aware levels. Each input feature is one polygon, with a shell followed
   * by its holes. Supply a valid, edge-matched planar coverage in one tile. Shared boundary
   * coordinates must agree exactly. Coordinates must be normal float32 values or zero.
   * One unsafe level can be withheld across the tile.
   */
  simplification?: 'coverage';
  id?: string;
  spatialContext?: GPUSpatialContext;
  /** Tile-local planar float32 positions ordered by feature, part and vertex. */
  positions: GraphDataView<'float32x2'>;
  /** Strict CSR partition of parts by feature, from zero to partKinds.length. */
  featureOffsets: GraphDataView<'uint32'>;
  /** Strict CSR partition of vertices by part, from zero to positions.length. */
  partOffsets: GraphDataView<'uint32'>;
  /** Point, line, shell or hole codes. Rings include a repeated closing vertex. */
  partKinds: GraphDataView<'uint32'>;
  /** Exact packed float32 extent and tolerances from getGPUGeometryQuantizationParameterValues. */
  parameters: GraphDataView<'float32'>;
  output: GPUGeometryQuantizationOutput;
};

/**
 * Reference-tier planar geometry codec with bounded exhaustive boundary measurements.
 *
 * In the default mode one Douglas–Peucker importance pass serves all levels. Source vertices that
 * survive simplification snap to the grid. Rings always retain the two strongest interior rows,
 * with ties by source row, together with the original endpoints. Quantization may create
 * coincident vertices or alter
 * topology. The GPU writes and decodes a ZigZag unsigned-varint stream for each feature.
 * Each stream starts at a word boundary with a zero delta predictor, which carries across parts.
 *
 * Coverage simplification proposes a keep mask per level and tests it alongside the original
 * vertices on the same grid. It selects a route per component of features joined at source
 * vertices, then checks the combined tile and the two uniform routes for new contacts or changed
 * containment. If no tested route certifies topology the level has empty intervals and NaN errors.
 * A topology-safe level over tolerance remains
 * available with complete = 0. Coverage mode accepts up to 96 source vertices per tile.
 * Coverage streams carry an in-band version 2 tag. Certification and version 2 decoding use
 * exact lattice interpolation rounded once to float32, with midpoint ties rounded to even.
 * Untagged streams use the original float32 interpolation.
 *
 * Compile-time: spatial context, simplification mode, view identities and lengths, level count,
 * and bits per level.
 * Per-frame: positions, partitions, part kinds, extent and tolerances. An invalid partition
 * invalidates the whole batch. Invalid feature rows leave empty payload and decoded intervals.
 * In decode mode the saved extent, offsets and payload are per-frame inputs. Bits and view
 * layouts are compile-time. Decode validates every saved stream before writing its vertices.
 */
export class GPUGeometryQuantization implements GPUCommandNodeProducer {
  readonly id: string;
  readonly spatialContext: GPUSpatialContext;
  readonly estimatedCommandNodeCount: number;
  private readonly props: Readonly<
    GPUGeometryQuantizationProps | GPUGeometryQuantizationDecodeProps
  >;
  private readonly views: Readonly<Record<string, GraphDataView>>;

  constructor(input: GPUGeometryQuantizationProps | GPUGeometryQuantizationDecodeProps) {
    const mode = input.mode;
    if (mode === 'decode') {
      const {props, views} = captureGeometryQuantizationDecode(input);
      this.id = props.id;
      this.spatialContext = resolveGPUSpatialContext(
        `${this.id} spatialContext`,
        props.spatialContext
      );
      this.props = props;
      this.views = views;
      this.estimatedCommandNodeCount = GEOMETRY_QUANTIZATION_DECODE_NODE_COUNT;
      return;
    }
    const {
      id = 'geometry-quantization',
      simplification,
      spatialContext,
      positions,
      featureOffsets,
      partOffsets,
      partKinds,
      parameters,
      output
    } = captureConstructionFields(input, [
      'id',
      'simplification',
      'spatialContext',
      'positions',
      'featureOffsets',
      'partOffsets',
      'partKinds',
      'parameters',
      'output'
    ]);
    this.id = id;
    validateRequirement(
      id,
      mode === undefined || mode === 'round-trip',
      'mode must be round-trip or decode'
    );
    validateRequirement(
      id,
      simplification === undefined || simplification === 'coverage',
      'simplification must be coverage when supplied'
    );
    this.spatialContext = resolveGPUSpatialContext(`${id} spatialContext`, spatialContext, {
      ...GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
      measure: 'distance'
    });
    validateRequirement(
      id,
      output !== null && typeof output === 'object',
      'output must be a destination record'
    );
    const copiedOutput = captureConstructionFields(output, [
      'levels',
      'validity',
      'sourceFeatureRows',
      'status'
    ]);
    const levelEntries = copiedOutput.levels;
    validateRequirement(
      id,
      Array.isArray(levelEntries),
      'output.levels must be an array of level descriptors'
    );
    const levelCount = levelEntries.length;
    validateCapacity(
      id,
      'output.levels length',
      levelCount,
      1,
      GPU_GEOMETRY_QUANTIZATION_MAXIMUM_LEVELS
    );
    const levels = Object.freeze(
      Array.from({length: levelCount}, (_, index) => {
        const path = `output.levels[${index}]`;
        validateRequirement(
          id,
          Object.hasOwn(levelEntries, index),
          `${path} must be a level descriptor`
        );
        const level: GPUGeometryQuantizationLevelOutput = levelEntries[index];
        validateRequirement(
          id,
          level !== null && typeof level === 'object' && !Array.isArray(level),
          `${path} must be a level descriptor`
        );
        return captureConstructionFields(level, ['bits', ...LEVEL_VIEW_FIELDS]);
      })
    );
    validateRequirement(
      id,
      copiedOutput.status !== null && typeof copiedOutput.status === 'object',
      'output.status must be a destination record'
    );
    const status = captureWritableStatusFields(id, copiedOutput.status, STATUS_FIELDS);
    this.props = Object.freeze({
      id,
      simplification,
      spatialContext: this.spatialContext,
      positions,
      featureOffsets,
      partOffsets,
      partKinds,
      parameters,
      output: Object.freeze({...copiedOutput, levels, status})
    });
    validateSinglePackedView(positions, ['float32x2'], `${id} positions`);
    validateSinglePackedView(featureOffsets, ['uint32'], `${id} featureOffsets`);
    validateSinglePackedView(partOffsets, ['uint32'], `${id} partOffsets`);
    validateSinglePackedView(partKinds, ['uint32'], `${id} partKinds`);
    validateSinglePackedView(parameters, ['float32'], `${id} parameters`);
    const vertexCount = positions.length;
    const partCount = partKinds.length;
    const featureCount = featureOffsets.length - 1;
    validateCapacity(
      id,
      'positions rows',
      vertexCount,
      1,
      GPU_GEOMETRY_QUANTIZATION_MAXIMUM_VERTICES
    );
    validateCapacity(id, 'partKinds rows', partCount, 1, vertexCount);
    if (simplification === 'coverage') {
      validateCapacity(
        id,
        'positions rows for coverage simplification',
        vertexCount,
        4 * partCount,
        GPU_GEOMETRY_QUANTIZATION_MAXIMUM_COVERAGE_VERTICES
      );
    }
    validateCapacity(id, 'featureOffsets rows', featureOffsets.length, 2, partCount + 1);
    validateViewLength(id, 'partOffsets', partOffsets, partCount + 1);
    validateViewLength(
      id,
      'parameters',
      parameters,
      GEOMETRY_QUANTIZATION_EXTENT_WORDS + levels.length
    );

    const inputs = {positions, featureOffsets, partOffsets, partKinds, parameters};
    const outputs: Record<string, GraphDataView> = {
      'output.validity': copiedOutput.validity,
      'output.sourceFeatureRows': copiedOutput.sourceFeatureRows
    };
    for (const [name, view] of Object.entries(outputs)) {
      validateSinglePackedView(view, ['uint32'], `${id} ${name}`);
      validateViewLength(id, name, view, featureCount);
    }
    for (const name of STATUS_FIELDS) {
      const path = `output.status.${name}`;
      const view = status[name];
      validateSinglePackedView(view, ['uint32'], `${id} ${path}`);
      validateViewLength(id, path, view, 1);
      outputs[path] = view;
    }
    for (const [index, level] of levels.entries()) {
      const path = `output.levels[${index}]`;
      validateCapacity(id, `${path}.bits`, level.bits, 1, GPU_GEOMETRY_QUANTIZATION_MAXIMUM_BITS);
      const layouts = [
        ['words', 'uint32', vertexCount * GPU_GEOMETRY_QUANTIZATION_WORDS_PER_VERTEX, true],
        ['wordOffsets', 'uint32', featureCount + 1, false],
        ['byteCounts', 'uint32', featureCount, false],
        ['positions', 'float32x2', vertexCount, true],
        ['partOffsets', 'uint32', partCount + 1, false],
        ['errors', 'float32x4', featureCount, false]
      ] as const;
      for (const [name, format, length, isCapacity] of layouts) {
        const field = `${path}.${name}`;
        const view = level[name];
        validateSinglePackedView(view, [format], `${id} ${field}`);
        if (isCapacity) {
          validateRequirement(
            id,
            view.length >= length,
            `${field} must hold at least ${length} rows`
          );
        } else {
          validateViewLength(id, field, view, length);
        }
        outputs[field] = view;
      }
    }
    validateCodecDestinations(id, outputs, inputs);
    this.views = Object.freeze({...inputs, ...outputs});
    this.estimatedCommandNodeCount =
      SETUP_NODE_ALLOWANCE +
      LEVEL_NODE_ALLOWANCE * levels.length +
      (simplification === 'coverage'
        ? GEOMETRY_COVERAGE_SETUP_NODE_COUNT +
          GEOMETRY_COVERAGE_LEVEL_NODE_ALLOWANCE * levels.length
        : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateGraphChunkBindingRanges(graph, this.id, this.views);
    if (this.props.mode === 'decode') {
      validateGPUStorageBindingByteLength(
        graph.device,
        this.id,
        'featureOffsets-derived state',
        (this.props.featureOffsets.length + 1) * Uint32Array.BYTES_PER_ELEMENT,
        'reduce featureOffsets.length'
      );
      return getGeometryQuantizationDecodeNodes(graph, this.id, this.props);
    }
    validateGPUStorageBindingByteLength(
      graph.device,
      this.id,
      'positions-derived staging words',
      GEOMETRY_QUANTIZATION_STAGING_WORDS_PER_VERTEX *
        this.props.positions.length *
        Uint32Array.BYTES_PER_ELEMENT,
      'reduce positions.length'
    );
    if (this.props.simplification === 'coverage') {
      const implicitVertexCount = this.props.positions.length - this.props.partKinds.length;
      validateGPUStorageBindingByteLength(
        graph.device,
        this.id,
        'positions-derived coverage segment table',
        implicitVertexCount * SEGMENT_TABLE_STRIDE * Uint32Array.BYTES_PER_ELEMENT,
        'reduce positions.length'
      );
      validateGPUStorageBindingByteLength(
        graph.device,
        this.id,
        'positions-derived coverage topology pair columns',
        implicitVertexCount ** 2 * Uint32Array.BYTES_PER_ELEMENT,
        'reduce positions.length'
      );
    }
    return getGeometryQuantizationNodes(graph, this.id, this.props);
  }
}
