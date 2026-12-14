// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureContributorProps,
  captureWritableStatusFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUScan} from '@luma.gl/graph/gpu-primitives';
import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  validateGraphOutputsDisjointFromInputs,
  validateGPUStorageBindingByteLength,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUGreatCircleRadius,
  GPU_PLANAR_OR_GREAT_CIRCLE_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  warnGPUShortLongitudeLatitudeDistance,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {createLinePrefixNode} from './line-segmentize-kernels';
import {createSaturatedScanTotalNodes} from '../../analysis-core/kernels/scan-total';
import {
  createPieceCountNode,
  createPieceEmitNode,
  createPiecePublishNode,
  createPieceRangeNode,
  createPieceSourceLineIndicesNode,
  LINE_PIECE_STRIDE,
  type LinePieceMode
} from './line-chunk-kernels';
import {type GPULineCoordinateSystem, type GPULineGeometryOutput} from './line-segmentize-types';
import {
  createLineGeometryCountNode,
  getLineGeometryOutputViews,
  validateLineGeometryOutput
} from './line-geometry-output';

import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {validateGeometryScratchByteLengths} from '../../analysis-core/graph-support/geometry-storage-validation';

const OPERATION = 'GPULineChunk';

// Chunk boundaries and substring ranges use cumulative line lengths.
const SPATIAL_CONTEXT_SUPPORT = Object.freeze({
  ...GPU_PLANAR_OR_GREAT_CIRCLE_SPATIAL_CONTEXT_SUPPORT,
  measure: 'distance'
});

/** Number of float32 elements in a `GPULineChunk` parameter buffer. */
export const GPU_LINE_CHUNK_PARAMETER_LENGTH = 4;

/** CPU description of the per-frame parameters of `GPULineChunk`. */
export type GPULineChunkSettings = {
  /** Context of the lengths; a lon/lat context warns when the length is below float32 resolution. */
  spatialContext?: GPUSpatialContext;
  /** `'chunk'` mode: piece length in position (or sphere-radius) units. */
  chunkLength?: number;
  /** `'substring'` mode: start distance from each line's first vertex, clamped to the line. */
  startMeasure?: number;
  /** `'substring'` mode: end distance, clamped to the line. A start past the end gives an empty line. */
  endMeasure?: number;
};

/**
 * Packs `GPULineChunk` parameters into the 4-element float32 layout
 * `[chunkLength, startMeasure, endMeasure, 0]`.
 *
 * @param settings Settings to encode. Missing values are 0 (`endMeasure` defaults to the
 * largest f32, the whole line).
 * @param target Optional destination of at least 4 elements.
 * @throws If a value is NaN, the chunk length is negative, or `target` is too short.
 */
export function getGPULineChunkParameterValues(
  settings: GPULineChunkSettings = {},
  target: Float32Array = new Float32Array(GPU_LINE_CHUNK_PARAMETER_LENGTH)
): Float32Array {
  if (target.length < GPU_LINE_CHUNK_PARAMETER_LENGTH) {
    throw new Error(`Line chunk target must hold ${GPU_LINE_CHUNK_PARAMETER_LENGTH} elements`);
  }
  const chunkLength = settings.chunkLength ?? 0;
  const startMeasure = settings.startMeasure ?? 0;
  const endMeasure = Math.min(settings.endMeasure ?? 3.4e38, 3.4e38);
  if ([chunkLength, startMeasure, endMeasure].some(Number.isNaN) || chunkLength < 0) {
    throw new Error('Line chunk settings must be numbers and chunkLength non-negative');
  }
  target.set([chunkLength, Math.max(startMeasure, -3.4e38), endMeasure, 0]);
  warnGPUShortLongitudeLatitudeDistance(
    'GPULineChunk',
    settings.spatialContext,
    settings.chunkLength
  );
  return target;
}

/**
 * Properties for {@link GPULineChunk}.
 *
 * Per-frame (no recompile): the contents of `parameters` and of every input buffer. Compile-time:
 * view lengths, the line count, `mode`, `spatialContext`, the vertex and line
 * capacities, and which optional outputs are present.
 */
export type GPULineChunkProps = {
  /** Prefix for generated node and transient IDs. Defaults to `'line-chunk'`. */
  id?: string;
  /** Packed positions sorted by line (longitude/latitude degrees for a great-circle `spatialContext`). */
  positions: GraphDataView<'float32x2'>;
  /** `lineCount + 1` monotonic row offsets. */
  lineOffsets: GraphDataView<'uint32'>;
  /**
   * `'chunk'` splits every line into pieces of `chunkLength` (turf `lineChunk`); `'substring'`
   * extracts the `[startMeasure, endMeasure]` part of every line (turf `lineSliceAlong`, PostGIS
   * `ST_LineSubstring` by distance).
   */
  mode: LinePieceMode;
  /**
   * Planar (default), or `{coordinateSpace: 'longitude-latitude', metric: 'great-circle'}` for
   * great-circle measures and interpolation in the context unit (meters by default). Replaces the
   * former `coordinateSystem` and `radius` props.
   */
  spatialContext?: GPUSpatialContext;
  /**
   * Per-frame packed float32 view of at least {@link GPU_LINE_CHUNK_PARAMETER_LENGTH} elements
   * written with `getGPULineChunkParameterValues`.
   */
  parameters: GraphDataView<'float32'>;
  /**
   * Output pieces. `output.status.count` counts the pieces written (output lines) and
   * `requiredCount` the unclamped piece count; `vertexCount` and `requiredVertexCount` count
   * vertices. In `'chunk'` mode the line capacity is `output.lineOffsets.length - 1` and the piece
   * count is data dependent (`sourceLineIndices` gives each piece's input line), counted
   * independently of the output capacity. `requiredCount` saturates at `0xffffffff` if the
   * requirement reaches the uint32 limit. Per-line counts check the float32 division estimate
   * against rounded chunk boundaries within the exact float32 integer index range. In
   * `'substring'` mode there is exactly one output line per input line.
   */
  output: GPULineGeometryOutput;
};

/**
 * Splits lines into fixed-length chunks, or extracts a measure range from every line, on the GPU.
 *
 * Measures are cumulative line lengths (planar, or great-circle times the sphere radius, meters by default) from a per-line
 * Neumaier-compensated prefix. Chunk `i` of a line of length `L` covers
 * `[i * chunkLength, min((i + 1) * chunkLength, L)]`. The piece count is the first rounded
 * float32 chunk boundary that reaches `L` within the exact integer index range (up to 2²⁴).
 * Beyond that range the count uses `ceil(L / chunkLength)` in float32.
 * Output layout counts are capped at the line capacity plus one to prevent wrapping offsets;
 * a separate count scan reports the full requirement, saturated at the uint32 maximum.
 * Each cut at a published float32 vertex measure selects the first row with that measure.
 * A cut at the line's total measure selects the last row. Other cuts interpolate their position.
 * Each piece retains all input rows between its cuts in row order, including coincident vertices
 * and distinct vertices whose published measures coincide. Consecutive chunks share their boundary
 * point. Zero-length lines (including single vertices) are copied as one piece; empty lines produce
 * none. A substring whose clamped start is past its clamped end is an empty line; equal measures
 * give two equal vertices on positive-length lines.
 *
 * Composition: piece counts per line, exclusive `GPUScan`, one range kernel per piece slot (binary
 * searches over measures), vertex counts scan, one emit kernel per piece, and a publish kernel that
 * clamps line offsets and reports overflow of either capacity. Deterministic.
 */
export class GPULineChunk implements GPUCommandNodeProducer {
  /** Prefix for every node and transient ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: GPULineChunkProps;
  /** Resolved spatial context (planar unless given). */
  readonly spatialContext: GPUSpatialContext;
  /** Kernel model derived from `spatialContext`. */
  readonly coordinateSystem: GPULineCoordinateSystem;
  /** Resolved sphere radius in the context's length unit (1 for planar). */
  readonly radius: number;
  /** Number of output line slots. */
  readonly lineCapacity: number;

  constructor(inputProps: GPULineChunkProps) {
    const {id, props} = captureContributorProps(inputProps, 'line-chunk', {
      positions: true,
      lineOffsets: true,
      mode: true,
      spatialContext: snapshotConstructionSpatialContext,
      parameters: true,
      output: {
        positions: true,
        lineOffsets: true,
        status: (status, contributorId) =>
          captureWritableStatusFields(contributorId, status, [
            'count',
            'requiredCount',
            'overflow',
            'approximation',
            'vertexCount',
            'requiredVertexCount'
          ]),
        sourceLineIndices: true,
        sourceRows: true,
        measures: true
      }
    });
    this.id = id;
    this.props = props;
    this.spatialContext = resolveGPUSpatialContext(
      this.id,
      props.spatialContext,
      SPATIAL_CONTEXT_SUPPORT
    );
    this.coordinateSystem =
      this.spatialContext.coordinateSpace === 'longitude-latitude' ? 'spherical' : 'planar';
    this.radius = getGPUGreatCircleRadius(this.spatialContext) ?? 1;
    if (props.mode !== 'chunk' && props.mode !== 'substring') {
      throw new Error(`${id} mode must be 'chunk' or 'substring'`);
    }
    validateSinglePackedView(props.positions, ['float32x2'], `${id} positions`);
    const rowCount = props.positions.length;
    if (rowCount < 1) {
      throw new Error(`${id} needs at least one position`);
    }
    validateSinglePackedView(props.lineOffsets, ['uint32'], `${id} lineOffsets`);
    if (props.lineOffsets.length < 2) {
      throw new Error(`${id} lineOffsets needs two rows`);
    }
    const lineCount = props.lineOffsets.length - 1;
    validateSinglePackedView(props.parameters, ['float32'], `${id} parameters`);
    if (props.parameters.length < GPU_LINE_CHUNK_PARAMETER_LENGTH) {
      throw new Error(
        `${id} parameters must hold ${GPU_LINE_CHUNK_PARAMETER_LENGTH} float32 values`
      );
    }
    this.lineCapacity =
      props.mode === 'chunk' ? Math.max(props.output.lineOffsets.length - 1, 1) : lineCount;
    validateLineGeometryOutput(id, props.output, this.lineCapacity);
    if (
      lineCount * (this.lineCapacity + 1) > 0xffffffff ||
      2 * this.lineCapacity + rowCount > 0xffffffff
    ) {
      throw new Error(`${id} line count times line capacity must fit in 32 bits`);
    }
    validateGraphOutputsDisjointFromInputs(id, getLineGeometryOutputViews(props.output), [
      props.positions,
      props.lineOffsets,
      props.parameters
    ]);
  }

  /**
   * Returns the prefix node, piece count and scan nodes, the range node, the vertex scan nodes,
   * the emit node, the publish node, the line-count node and an optional source-line-index node.
   */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {props, id, coordinateSystem, lineCapacity} = this;
    const {output} = props;
    validateGraphChunkBindingRanges(
      graph,
      id,
      Object.fromEntries(
        [
          props.positions,
          props.lineOffsets,
          props.parameters,
          ...getLineGeometryOutputViews(output)
        ].map((view, index) => [String(index), view])
      )
    );
    validateGeometryScratchByteLengths(graph, id, {
      rowMeasures: props.positions.length * 4,
      lineCountsAndScan: (props.lineOffsets.length - 1) * 4,
      pieceRecords: lineCapacity * LINE_PIECE_STRIDE * 4
    });
    const rowCount = props.positions.length;
    const lineCount = props.lineOffsets.length - 1;
    if (props.mode === 'chunk' && output.status.requiredCount) {
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        'required piece counts and offsets',
        lineCount * Uint32Array.BYTES_PER_ELEMENT,
        'reduce the input line count'
      );
    }
    const rowMeasures = createTransientView(graph, `${id}-row-measures`, 'float32', rowCount);
    const rowShifts =
      coordinateSystem === 'spherical'
        ? createTransientView(graph, `${id}-row-shifts`, 'float32', rowCount)
        : undefined;
    const pieceCounts = createTransientView(graph, `${id}-piece-counts`, 'uint32', lineCount);
    const requiredPieceCounts =
      props.mode === 'chunk' && output.status.requiredCount
        ? createTransientView(graph, `${id}-required-piece-counts`, 'uint32', lineCount)
        : undefined;
    const pieceStarts = createTransientView(graph, `${id}-piece-starts`, 'uint32', lineCount);
    const pieces = createTransientView(
      graph,
      `${id}-pieces`,
      'uint32',
      lineCapacity * LINE_PIECE_STRIDE
    );
    const vertexCounts = createTransientView(graph, `${id}-vertex-counts`, 'uint32', lineCapacity);
    const vertexStarts = createTransientView(graph, `${id}-vertex-starts`, 'uint32', lineCapacity);
    const pieceTotal = createTransientView(graph, `${id}-piece-total`, 'uint32', 1);
    const nodes: GPUCommandNode<Parameters>[] = [
      createLinePrefixNode<Parameters>(graph, {
        id: `${id}-prefix`,
        operation: OPERATION,
        positions: props.positions,
        lineOffsets: props.lineOffsets,
        coordinateSystem,
        radius: this.radius,
        rowMeasures,
        rowShifts
      }),
      createPieceCountNode<Parameters>(graph, {
        id: `${id}-piece-count`,
        operation: OPERATION,
        mode: props.mode,
        lineOffsets: props.lineOffsets,
        rowMeasures,
        parameters: props.parameters,
        rowCount,
        maximumPieces: lineCapacity + 1,
        pieceCounts,
        requiredPieceCounts
      }),
      ...new GPUScan({
        id: `${id}-piece-scan`,
        input: pieceCounts,
        output: pieceStarts
      }).getCommandNodes(graph),
      createPieceRangeNode<Parameters>(graph, {
        id: `${id}-piece-range`,
        operation: OPERATION,
        mode: props.mode,
        lineOffsets: props.lineOffsets,
        rowMeasures,
        parameters: props.parameters,
        pieceCounts,
        pieceStarts,
        rowCount,
        pieces,
        vertexCounts,
        pieceTotal
      }),
      ...new GPUScan({
        id: `${id}-vertex-scan`,
        input: vertexCounts,
        output: vertexStarts
      }).getCommandNodes(graph),
      createPieceEmitNode<Parameters>(graph, {
        id: `${id}-emit`,
        operation: OPERATION,
        coordinateSystem,
        positions: props.positions,
        rowMeasures,
        rowShifts,
        pieces,
        vertexStarts,
        outputPositions: output.positions,
        outputMeasures: output.measures,
        outputSourceRows: output.sourceRows
      }),
      createPiecePublishNode<Parameters>(graph, {
        id: `${id}-publish`,
        operation: OPERATION,
        pieceTotal,
        pieces,
        vertexStarts,
        capacity: output.positions.length,
        outputLineOffsets: output.lineOffsets,
        overflow: output.status.overflow,
        vertexCount: output.status.vertexCount,
        requiredVertexCount: output.status.requiredVertexCount
      }),
      createLineGeometryCountNode<Parameters>(graph, {
        id,
        operation: OPERATION,
        output,
        lineCapacity,
        lineTotal: pieceTotal
      })
    ];
    if (requiredPieceCounts && output.status.requiredCount) {
      const requiredPieceStarts = createTransientView(
        graph,
        `${id}-required-piece-starts`,
        'uint32',
        lineCount
      );
      nodes.push(
        ...new GPUScan({
          id: `${id}-required-piece-scan`,
          input: requiredPieceCounts,
          output: requiredPieceStarts
        }).getCommandNodes(graph),
        ...createSaturatedScanTotalNodes(graph, {
          id: `${id}-required-pieces`,
          operation: OPERATION,
          counts: requiredPieceCounts,
          offsets: requiredPieceStarts,
          rowCount: lineCount,
          total: output.status.requiredCount
        })
      );
    }
    if (output.sourceLineIndices) {
      nodes.push(
        createPieceSourceLineIndicesNode<Parameters>(graph, {
          id: `${id}-source-line-indexs`,
          operation: OPERATION,
          pieces,
          sourceLineIndices: output.sourceLineIndices
        })
      );
    }
    return nodes;
  }
}
