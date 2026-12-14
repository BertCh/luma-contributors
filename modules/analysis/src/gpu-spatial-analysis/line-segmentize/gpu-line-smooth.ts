// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateGeometryReadWriteViews} from '../../analysis-core/graph-support/geometry-storage-validation';

import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUScan} from '@luma.gl/graph/gpu-primitives';
import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateSinglePackedView,
  validateGPUStorageBindingByteLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateGraphChunkBindingRanges} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {validateOutlineOutputPasses} from '../outline-geometry/validate-outline-output-passes';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  createSmoothMetadataPrepareNode,
  createSmoothMetadataPublishNode
} from './line-smooth-metadata';
import {createLinePrefixNode} from './line-segmentize-kernels';
import {createIdentitySourceLineIndicesNode} from './line-segmentize-kernels';
import {
  createSmoothLevelNode,
  createSmoothLevelStateNode,
  createSmoothPrepareNode,
  createSmoothPublishNode
} from './line-smooth-kernels';
import type {GPULineGeometryOutput} from './line-segmentize-types';
import {
  captureLineGeometryOutput,
  createLineGeometryCountNode,
  getLineGeometryOutputViews,
  validateLineGeometryOutput
} from './line-geometry-output';

const OPERATION = 'GPULineSmooth';
/** Position bindings index two scalar coordinates per row with uint32. */
const MAXIMUM_POSITION_COUNT = 0x7fffffff;
/** Four words per metadata row must have addressable uint32 scalar indices. */
const MAXIMUM_METADATA_ROW_COUNT = 0x3fffffff;
/** Scan totals and all level offsets must remain representable by uint32. */
const MAXIMUM_REQUIRED_VERTEX_COUNT = 0xffffffff;

/** Largest accepted number of Chaikin iterations. */
export const GPU_LINE_SMOOTH_MAXIMUM_ITERATIONS = 10;

/** Number of float32 elements in a `GPULineSmooth` parameter buffer. */
export const GPU_LINE_SMOOTH_PARAMETER_LENGTH = 4;

/** CPU description of the per-frame parameters of `GPULineSmooth`. */
export type GPULineSmoothSettings = {
  /**
   * Chaikin cut ratio in `(0, 0.5]`. Each edge `(a, b)` is replaced by `mix(a, b, ratio)` and
   * `mix(a, b, 1 - ratio)`. Default 0.25 (classic Chaikin).
   */
  ratio?: number;
};

/**
 * Packs `GPULineSmooth` parameters into the 4-element float32 layout `[ratio, 0, 0, 0]`.
 *
 * @param settings Settings to encode.
 * @param target Optional destination of at least 4 elements.
 * @throws If the ratio is outside `(0, 0.5]` or `target` is too short.
 */
export function getGPULineSmoothParameterValues(
  settings: GPULineSmoothSettings = {},
  target: Float32Array = new Float32Array(GPU_LINE_SMOOTH_PARAMETER_LENGTH)
): Float32Array {
  if (target.length < GPU_LINE_SMOOTH_PARAMETER_LENGTH) {
    throw new Error(`Line smooth target must hold ${GPU_LINE_SMOOTH_PARAMETER_LENGTH} elements`);
  }
  const ratio = settings.ratio ?? 0.25;
  if (!(ratio > 0 && ratio <= 0.5)) {
    throw new Error('Line smooth ratio must be in (0, 0.5]');
  }
  target.set([ratio, 0, 0, 0]);
  return target;
}

/**
 * Properties for {@link GPULineSmooth}.
 *
 * Per-frame (no recompile): the contents of `parameters` (cut ratio) and of every input buffer.
 * Compile-time: view lengths, the line count, `iterationCount`, `closed`, the output capacity, and
 * which optional outputs are present.
 */
export type GPULineSmoothProps = {
  /** Prefix for generated node and transient IDs. Defaults to `'line-smooth'`. */
  id?: string;
  /** Packed planar positions sorted by line. */
  positions: GraphDataView<'float32x2'>;
  /** `lineCount + 1` monotonic row offsets. */
  lineOffsets: GraphDataView<'uint32'>;
  /** Planar only; a longitude/latitude context throws (project positions first). */
  spatialContext?: GPUSpatialContext;
  /** Compile-time number of Chaikin passes in `[1, 10]`. Each one doubles the vertex count. */
  iterationCount: number;
  /**
   * Treat every line as a closed ring (polygon outlines). A repeated closing vertex in the input is
   * ignored, and every smoothed ring repeats its first vertex at the end. Default false.
   */
  closed?: boolean;
  /**
   * Per-frame packed float32 view of at least {@link GPU_LINE_SMOOTH_PARAMETER_LENGTH} elements
   * written with `getGPULineSmoothParameterValues`.
   */
  parameters: GraphDataView<'float32'>;
  /**
   * Smoothed lines, one per input line. `output.status.count` and `requiredCount` count lines (the input line count); `vertexCount` and `requiredVertexCount` count vertices. `sourceRows` identifies the original segment containing the interpolated source parameter;
   * `measures` interpolates chainage along the original geometry with the same Chaikin weights.
   * Closed-ring chainage unwraps across the seam, so the closing vertex has one perimeter more
   * than the first. This parameterization does not assert that a smoothed point lies on its source segment.
   */
  output: GPULineGeometryOutput;
};

/**
 * Chaikin corner-cutting smoothing of many lines or rings at once (turf `polygonSmooth`, QGIS
 * Smooth, the usual way to soften generalized boundaries or GPS tracks).
 *
 * One iteration replaces every edge `(a, b)` with `mix(a, b, r)` and `mix(a, b, 1 - r)`. Open lines
 * keep their two endpoints, so `n` vertices become `2n`; closed rings of `n` distinct vertices
 * become `2n` (plus the repeated first vertex in the output). Lines too short to smooth (fewer than
 * two vertices, or rings with fewer than three) are copied unchanged. After `k` iterations a line
 * has `n * 2^k` vertices.
 *
 * Output sizes depend only on the input layout, so two exclusive scans of per-line counts give
 * every level's line offsets in closed form; each level is one kernel over the capacity whose
 * slots find their line by binary search and blend two vertices of the previous level. Levels
 * ping-pong through two graph transients. Closed multi-iteration prefixes retain one extra
 * look-ahead row for interpolation, including a one-row output capacity. Deterministic.
 *
 * Planar only: a longitude/latitude `spatialContext` throws at construction.
 */
export class GPULineSmooth implements GPUCommandNodeProducer {
  /** Prefix for every node and transient ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: GPULineSmoothProps;
  /** Resolved spatial context (planar). */
  readonly spatialContext: GPUSpatialContext;
  /** Whether lines are closed rings. */
  readonly closed: boolean;

  constructor(props: GPULineSmoothProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'positions',
      'lineOffsets',
      'spatialContext',
      'iterationCount',
      'closed',
      'parameters',
      'output'
    ]);
    props = Object.freeze({
      ...fields,
      output: captureLineGeometryOutput(fields.id ?? 'line-smooth', fields.output, {
        writesApproximation: false
      })
    });
    this.id = props.id ?? 'line-smooth';
    this.props = props;
    this.closed = props.closed ?? false;
    this.spatialContext = resolveGPUSpatialContext(this.id, props.spatialContext);
    const {id} = this;
    const {iterationCount} = props;
    validateCapacity(id, 'iterationCount', iterationCount, 1, GPU_LINE_SMOOTH_MAXIMUM_ITERATIONS);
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
    validateCapacity(
      id,
      'positions.length * 2^iterationCount + lineCount',
      rowCount * 2 ** iterationCount + lineCount,
      1,
      MAXIMUM_REQUIRED_VERTEX_COUNT
    );
    validateSinglePackedView(props.parameters, ['float32'], `${id} parameters`);
    if (props.parameters.length < GPU_LINE_SMOOTH_PARAMETER_LENGTH) {
      throw new Error(
        `${id} parameters must hold ${GPU_LINE_SMOOTH_PARAMETER_LENGTH} float32 values`
      );
    }
    validateLineGeometryOutput(id, props.output, lineCount);
    validateCapacity(
      id,
      'output.positions.length',
      props.output.positions.length,
      1,
      MAXIMUM_POSITION_COUNT
    );
    if (props.output.sourceRows || props.output.measures)
      validateCapacity(
        id,
        'metadata row count',
        Math.max(rowCount, props.output.positions.length),
        1,
        MAXIMUM_METADATA_ROW_COUNT
      );
    validateOutlineOutputPasses(
      id,
      {
        positions: props.output.positions,
        lineOffsets: props.output.lineOffsets,
        ...props.output.status,
        sourceRows: props.output.sourceRows,
        measures: props.output.measures,
        sourceLineIndices: props.output.sourceLineIndices
      },
      [
        ['lineOffsets', 'overflow', 'vertexCount', 'requiredVertexCount'],
        ['count', 'requiredCount'],
        ['lineOffsets', 'sourceRows', 'measures'],
        ['positions'],
        ['sourceLineIndices']
      ]
    );
    validateCapacity(
      id,
      'level position count',
      props.output.positions.length + Number(this.closed && props.iterationCount > 1),
      1,
      MAXIMUM_POSITION_COUNT
    );
    if (props.output.sourceRows || props.output.measures)
      validateCapacity(
        id,
        'level metadata row count',
        props.output.positions.length + Number(this.closed && props.iterationCount > 1),
        1,
        MAXIMUM_METADATA_ROW_COUNT
      );
    validateGeometryReadWriteViews(
      id,
      [props.output.lineOffsets],
      [props.output.sourceRows, props.output.measures]
    );
    validateGraphOutputsDisjointFromInputs(id, getLineGeometryOutputViews(props.output), [
      props.positions,
      props.lineOffsets,
      props.parameters
    ]);
  }

  /**
   * Returns the prepare node, the scan nodes, one node per iteration, publish, line count and
   * source lines.
   */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {props, id, closed} = this;
    const {output, iterationCount} = props;
    validateGraphChunkBindingRanges(graph, id, {
      positions: props.positions,
      lineOffsets: props.lineOffsets,
      parameters: props.parameters,
      ...Object.fromEntries(
        getLineGeometryOutputViews(output).map((view, index) => [`output.${index}`, view])
      )
    });
    // A truncated closed prefix still needs the next vertex for its final interpolation.
    // One look-ahead row suffices at every doubling level, including a one-row output capacity.
    const levelCapacity = output.positions.length + Number(closed && iterationCount > 1);
    const withMetadata = Boolean(output.sourceRows || output.measures);
    for (const [name, byteLength] of Object.entries({
      lineColumnsAndScan: props.lineOffsets.length * 4,
      inputCopy: props.positions.length * 8,
      levelPositions: levelCapacity * 8,
      ...(withMetadata
        ? {
            inputMetadata: props.positions.length * 16,
            levelMetadata: levelCapacity * 16,
            sourceMeasures: props.positions.length * 4
          }
        : {})
    })) {
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        byteLength,
        'split lines or reduce output capacity'
      );
      validateCapacity(id, `${name} byteLength`, byteLength, 1, graph.device.limits.maxBufferSize);
    }
    const lineCount = props.lineOffsets.length - 1;
    const capacity = output.positions.length;
    const column = (name: string) =>
      createTransientView(graph, `${id}-${name}`, 'uint32', lineCount + 1);
    const smoothCounts = column('smooth-counts');
    const plainCounts = column('plain-counts');
    const smoothFlags = column('smooth-flags');
    const smoothStarts = column('smooth-starts');
    const plainStarts = column('plain-starts');
    const smoothFlagStarts = closed ? column('smooth-flag-starts') : undefined;
    const nodes: GPUCommandNode<Parameters>[] = [
      createSmoothPrepareNode<Parameters>(graph, {
        id: `${id}-prepare`,
        operation: OPERATION,
        positions: props.positions,
        lineOffsets: props.lineOffsets,
        closed,
        smoothCounts,
        plainCounts,
        smoothFlags
      }),
      ...new GPUScan({
        id: `${id}-smooth-scan`,
        input: smoothCounts,
        output: smoothStarts
      }).getCommandNodes(graph),
      ...new GPUScan({
        id: `${id}-plain-scan`,
        input: plainCounts,
        output: plainStarts
      }).getCommandNodes(graph)
    ];
    if (smoothFlagStarts) {
      nodes.push(
        ...new GPUScan({
          id: `${id}-flag-scan`,
          input: smoothFlags,
          output: smoothFlagStarts
        }).getCommandNodes(graph)
      );
    }
    // Every level binds aligned arrays. Copying with a kernel supports STORAGE-only callers and
    // prevents caller byte offsets from specializing the first/final level's shader.
    const inputCopy = createTransientView(
      graph,
      `${id}-input-copy`,
      'float32x2',
      props.positions.length
    );
    const levelBuffers = [0, 1].map(index =>
      createTransientView(graph, `${id}-level-${index}`, 'float32x2', levelCapacity)
    );
    const levelState = createTransientView(graph, `${id}-level-state`, 'uint32', 2);
    const copyPositions = (
      name: string,
      source: GraphDataView<'float32x2'>,
      destination: GraphDataView<'float32x2'>
    ) =>
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-${name}`,
        operation: OPERATION,
        variant: 'copy-positions',
        invocationCount: destination.length,
        bindings: [
          {name: 'source', view: source, type: 'f32', access: 'read'},
          {name: 'destination', view: destination, type: 'f32', access: 'read_write'}
        ],
        body: 'destination[destinationOffset + index * 2u] = source[sourceOffset + index * 2u]; destination[destinationOffset + index * 2u + 1u] = source[sourceOffset + index * 2u + 1u];'
      });
    nodes.push(copyPositions('copy-input', props.positions, inputCopy));
    const metadataLevels = withMetadata
      ? [0, 1].map(index =>
          createTransientView(graph, `${id}-metadata-${index}`, 'uint32x4', levelCapacity)
        )
      : [];
    let metadataSource = withMetadata
      ? createTransientView(graph, `${id}-input-metadata`, 'uint32x4', props.positions.length)
      : undefined;
    if (metadataSource) {
      const rowMeasures = createTransientView(
        graph,
        `${id}-source-measures`,
        'float32',
        props.positions.length
      );
      nodes.push(
        createLinePrefixNode(graph, {
          id,
          operation: OPERATION,
          positions: props.positions,
          lineOffsets: props.lineOffsets,
          coordinateSystem: 'planar',
          radius: 1,
          rowMeasures
        })
      );
      nodes.push(
        createSmoothMetadataPrepareNode(graph, {
          id,
          positions: props.positions,
          lineOffsets: props.lineOffsets,
          rowMeasures,
          destination: metadataSource,
          closed
        })
      );
    }
    nodes.push(
      createSmoothLevelStateNode<Parameters>(graph, {
        id: `${id}-level-reset`,
        operation: OPERATION,
        levelState,
        iterationCount,
        reset: true
      })
    );
    let source: GraphDataView<'float32x2'> = inputCopy;
    for (let level = 0; level < iterationCount; level++) {
      const isFinal = level === iterationCount - 1;
      const destination = levelBuffers[level % 2];
      nodes.push(
        createSmoothLevelNode<Parameters>(graph, {
          id: `${id}-level-${level}`,
          operation: OPERATION,
          level,
          levelState,
          isFinal,
          closed,
          lineCount,
          source,
          lineOffsets: props.lineOffsets,
          smoothStarts,
          plainStarts,
          smoothFlagStarts,
          parameters: props.parameters,
          destination
        })
      );
      if (metadataSource) {
        const metadataDestination = metadataLevels[level % 2];
        nodes.push(
          createSmoothLevelNode(graph, {
            id: `${id}-metadata-level-${level}`,
            operation: OPERATION,
            level,
            levelState,
            isFinal,
            closed,
            lineCount,
            source: metadataSource,
            destination: metadataDestination,
            metadata: true,
            lineOffsets: props.lineOffsets,
            smoothStarts,
            plainStarts,
            smoothFlagStarts,
            parameters: props.parameters
          })
        );
        metadataSource = metadataDestination;
      }
      if (!isFinal) {
        nodes.push(
          createSmoothLevelStateNode<Parameters>(graph, {
            id: `${id}-level-${level}-advance`,
            operation: OPERATION,
            levelState,
            reset: false
          })
        );
      }
      source = destination;
    }
    nodes.push(
      createSmoothPublishNode<Parameters>(graph, {
        id: `${id}-publish`,
        operation: OPERATION,
        iterationCount,
        closed,
        lineCount,
        smoothStarts,
        plainStarts,
        smoothFlagStarts,
        capacity,
        outputLineOffsets: output.lineOffsets,
        overflow: output.status.overflow,
        vertexCount: output.status.vertexCount,
        requiredVertexCount: output.status.requiredVertexCount
      }),
      createLineGeometryCountNode<Parameters>(graph, {
        id,
        operation: OPERATION,
        output,
        lineCapacity: lineCount
      })
    );
    nodes.push(copyPositions('copy-output', source, output.positions));
    if (metadataSource)
      nodes.push(
        createSmoothMetadataPublishNode(graph, {
          id,
          metadata: metadataSource,
          lineOffsets: props.lineOffsets,
          smoothStarts,
          output,
          closed,
          iterationCount
        })
      );
    if (output.sourceLineIndices) {
      nodes.push(
        createIdentitySourceLineIndicesNode<Parameters>(graph, {
          id: `${id}-source-line-indexs`,
          operation: OPERATION,
          sourceLineIndices: output.sourceLineIndices
        })
      );
    }
    return nodes;
  }
}
