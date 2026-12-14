// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateTerrainBindings} from '../terrain-processing/terrain-binding-preflight';
import {
  createTransientView,
  type DrawCommandBufferView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPURasterContours,
  type GPURasterBand,
  type GPURasterHaloStage,
  type GPURasterMetadata
} from '@luma.gl/graph/gpu-raster';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {getGraphViewPhysicalBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {
  GPUCardinalityPort,
  GPUOverflowStatusPort
} from '../../analysis-core/kernels/gpu-contributor-types';
import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  captureGraphCommandNodes,
  validateCapacity,
  validateFiniteNumber,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getRasterBufferBandNodes,
  snapshotRasterBand,
  snapshotRasterGrid,
  validateRasterBandBelongsToGraph,
  validateRasterGrid
} from '../../raster-analysis/raster-band-utils';

/** A non-indexed indirect draw record stores four uint32 words. */
const CONTOUR_DRAW_WORD_COUNT = 4;
/** The instanced draw's vertex count is a WGSL u32 literal and an indirect draw word. */
const MAXIMUM_VERTICES_PER_INSTANCE = 0xffffffff;

/** One contour level and its caller-owned outputs, mirroring `GPURasterContoursProps`. */
export type GPUTerrainContourLevel = {
  /** Fixed level (topology) or a one-row float32 view rewritten per frame. Equal samples count as high. */
  level: number | GraphDataView<'float32'>;
  /** Two float32x2 local pixel-center positions per segment. */
  vertices: GraphDataView<'float32x2'>;
  /**
   * One-row status scalars of this level: `count` receives `min(required, capacity)` segments,
   * the optional `requiredCount` the unclamped segment count and the optional `overflow` the
   * per-level overflow (a graph transient is used when omitted).
   */
  status: GPUCardinalityPort & Partial<GPUOverflowStatusPort>;
  /**
   * Optional non-indexed indirect draw record (16 bytes). All four words (`vertexCount`,
   * `instanceCount`, `firstVertex`, `firstInstance`) are rewritten on every encoding from the
   * GPU-side segment count, which is already clamped to capacity. `drawLayout` picks the shape.
   */
  draw?: DrawCommandBufferView;
  /** Draw record index. */
  drawCommandIndex?: number;
  /**
   * Shape of the draw record written to `draw`. Defaults to `'instanced'`.
   *
   * - `'instanced'`: `[verticesPerInstance, status.count, 0, 0]`. One instance per segment, for
   *   instanced-segment renderers (a quad per segment uses 4 or 6 vertices) that read endpoints
   *   by instance index from `vertices`.
   * - `'line-list'`: `[2 * status.count, 1, 0, 0]`. One non-instanced `line-list` draw over the
   *   `vertices` buffer used as an ordinary vertex buffer (two vertices per segment).
   */
  drawLayout?: 'instanced' | 'line-list';
  /**
   * Vertices per instance for `drawLayout: 'instanced'`. Defaults to 2, matching the original
   * two-vertex record. Must be an integer in [1, 0xffffffff]; rejected with `'line-list'`.
   */
  verticesPerInstance?: number;
  /** Optional segment capacity below `vertices.length / 2`. */
  capacity?: number;
};

/** One-row status words written by {@link GPUTerrainContours}. */
export type GPUTerrainContoursStatus = {
  /** First uint32 word receives 1 when any level overflowed in this encoding, else 0. */
  overflow: GraphDataView<'uint32'>;
};

/** Caller-owned outputs of {@link GPUTerrainContours}; per-level outputs live in each level. */
export type GPUTerrainContoursOutput = {
  /** Contributor-wide status words. */
  status: GPUTerrainContoursStatus;
};

/**
 * Properties for {@link GPUTerrainContours}.
 *
 * Topology: grid, elevation format, the number of levels, numeric level values, and capacities.
 * Per-frame: GPU level views and elevation contents.
 * Within one level, the raster contour outputs (vertices, status scalars, and default draw)
 * each use a separate buffer from the other raster outputs and inputs. A custom draw uses a
 * separate buffer from that level's count. Different levels can share disjoint byte ranges
 * of one buffer because each level dispatches separately.
 */
export type GPUTerrainContoursProps = {
  /** Prefix for node and transient IDs. Defaults to `'terrain-contours'`. */
  id?: string;
  /**
   * Raster grid: its width and height size the kernels. Forwarded to every level;
   * `pixelInterpretation: 'point'` removes the half-pixel vertex offset.
   */
  grid: GPURasterMetadata;
  /** Elevation band, buffer or texture. */
  elevation: GPURasterBand;
  /** At least one contour level. */
  levels: readonly GPUTerrainContourLevel[];
  /** Caller-owned outputs. */
  output: GPUTerrainContoursOutput;
};

/**
 * Extracts marching-squares contour segments for several elevation levels into bounded buffers.
 *
 * Each level is one `GPURasterContours` pipeline (classify, scan, scatter, publish); one
 * contributor-wide overflow flag reports truncation in any level. Live output byte ranges must
 * be disjoint from each other and from the elevation, validity and GPU threshold inputs.
 */
export class GPUTerrainContours implements GPUCommandNodeProducer, GPURasterHaloStage {
  /** Prefix for every node and transient ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: GPUTerrainContoursProps;
  /** Marching-squares cells read one pixel right and below. */
  readonly requiredHalo = 1;

  constructor(inputProps: GPUTerrainContoursProps) {
    const captured = captureConstructionFields(inputProps, [
      'id',
      'grid',
      'elevation',
      'levels',
      'output'
    ]);
    this.id = captured.id ?? 'terrain-contours';
    const output = captureConstructionFields(captured.output, ['status']);
    const props = Object.freeze({
      ...captured,
      grid: snapshotRasterGrid(captured.grid),
      elevation: Object.freeze(snapshotRasterBand(captured.elevation)),
      levels: Object.freeze(
        captured.levels.map((level, index) => snapshotContourLevel(this.id, level, index))
      ),
      output: Object.freeze({
        status: captureWritableStatusFields(this.id, output.status, ['overflow'])
      })
    });
    const {id} = this;
    validateRasterGrid(id, props.grid);
    const {overflow} = props.output.status;
    validateRequirement(
      id,
      props.levels.length >= 1,
      'levels must contain at least one contour level'
    );
    validateSinglePackedView(overflow, ['uint32'], `${id} output.status.overflow`);
    validateRequirement(
      id,
      overflow.length >= 1,
      'output.status.overflow must contain at least one uint32 row'
    );

    validateContourRanges(id, props);
    this.props = props;
  }

  /** Returns optional elevation gather, then per level the contour pipeline and an overflow OR. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateTerrainBindings(graph, this.id, this.props, {
      'contour scratch': 4 * this.props.grid.width * this.props.grid.height
    });
    const {id, props} = this;
    const {width, height} = props.grid;
    const {overflow} = props.output.status;
    validateRasterBandBelongsToGraph(id, graph, props.elevation, []);
    validateGraphViewsBelongToGraph(id, graph, [
      overflow,
      ...props.levels.flatMap(level => [
        level.vertices,
        level.status.count,
        level.status.requiredCount,
        level.status.overflow,
        typeof level.level === 'number' ? undefined : level.level,
        level.draw?.words
      ])
    ]);
    const source = getRasterBufferBandNodes(graph, id, props.elevation, props.grid, false);
    const nodes: GPUCommandNode<Parameters>[] = [...source.nodes];
    for (const [index, level] of props.levels.entries()) {
      // The default two-vertex instanced record is written by the raster publish pass itself;
      // every other shape is written by a contributor node that reads the clamped segment count.
      const customDraw = level.draw !== undefined && !isDefaultContourDraw(level);
      const levelOverflow =
        level.status.overflow ??
        createTransientView(graph, `${id}-level-${index}-overflow`, 'uint32', 1);
      nodes.push(
        ...captureGraphCommandNodes(graph, () =>
          new GPURasterContours({
            id: `${id}-level-${index}`,
            width,
            height,
            input: source.band,
            level: level.level,
            vertices: level.vertices,
            segmentCount: level.status.count,
            overflow: levelOverflow,
            requiredSegmentCount: level.status.requiredCount,
            draw: customDraw ? undefined : level.draw,
            drawCommandIndex: customDraw ? undefined : level.drawCommandIndex,
            capacity: level.capacity,
            metadata: props.grid
          }).addToGraph(graph)
        )
      );
      if (customDraw && level.draw) {
        nodes.push(createContourDrawNode<Parameters>(graph, id, index, level, level.draw));
      }
      // The level-0 node writes without reading, so every encoding resets the contributor flag.
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-overflow-${index}`,
          operation: 'GPUTerrainContours',
          variant: 'overflow',
          bindings: [
            {name: 'levelOverflow', view: levelOverflow, type: 'u32', access: 'read'},
            {name: 'outputOverflow', view: overflow, type: 'u32', access: 'read_write'}
          ],
          invocationCount: 1,
          body: `let previous = ${index === 0 ? '0u' : 'outputOverflow[outputOverflowOffset]'};
  outputOverflow[outputOverflowOffset] =
    select(0u, 1u, previous != 0u || levelOverflow[levelOverflowOffset] != 0u);`
        })
      );
    }
    return nodes;
  }
}

function snapshotContourLevel(
  id: string,
  input: GPUTerrainContourLevel,
  index: number
): GPUTerrainContourLevel {
  const level = captureConstructionFields(input, [
    'level',
    'vertices',
    'status',
    'draw',
    'drawCommandIndex',
    'drawLayout',
    'verticesPerInstance',
    'capacity'
  ]);
  return Object.freeze({
    ...level,
    status: captureWritableStatusFields(
      id,
      level.status,
      ['count', 'requiredCount', 'overflow'],
      `levels[${index}].status`
    ),
    draw:
      level.draw &&
      captureConstructionFields(level.draw, [
        'type',
        'capacity',
        'recordByteLength',
        'buffer',
        'words',
        'instanceCounts',
        'firstInstances'
      ])
  });
}

/** Validation metadata only. Graph bindings retain their original view identities. */
function getContourWriteRange(view: GraphDataView, length: number, byteOffset = view.byteOffset) {
  return {
    ...captureConstructionFields(view, ['buffer', 'format', 'byteStride', 'rowByteLength']),
    length,
    byteOffset
  };
}

function validateContourRanges(id: string, props: GPUTerrainContoursProps): void {
  const {width, height} = props.grid;
  const maximumSegments = 2 * (width - 1) * (height - 1);
  const aggregateOverflow = props.output.status.overflow;
  const outputs: Record<string, GraphDataView> = {
    'output.status.overflow': getContourWriteRange(aggregateOverflow, 1)
  };
  const inputs: Record<string, GraphDataView | undefined> = {
    'elevation.storage.values':
      props.elevation.storage.kind === 'buffer' ? props.elevation.storage.values : undefined,
    'elevation.validity': props.elevation.validity
  };
  const rasterInputs = props.elevation.storage.kind === 'buffer' ? {...inputs} : {};
  for (const [index, level] of props.levels.entries()) {
    const path = `levels[${index}]`;
    const {vertices, status, draw} = level;
    if (typeof level.level === 'number') {
      validateFiniteNumber(id, `${path}.level`, level.level);
    } else {
      validateSinglePackedView(level.level, ['float32'], `${id} ${path}.level`);
      validateViewLength(id, `${path}.level`, level.level, 1);
      inputs[`${path}.level`] = level.level;
    }
    validateSinglePackedView(vertices, ['float32x2'], `${id} ${path}.vertices`);
    const availablePairs = vertices.length / 2;
    validateRequirement(
      id,
      Number.isInteger(availablePairs),
      `${path}.vertices must contain an even number of positions`
    );
    const capacity = level.capacity ?? availablePairs;
    validateCapacity(id, `${path}.capacity`, capacity, 0, availablePairs);
    outputs[`${path}.vertices`] = getContourWriteRange(
      vertices,
      2 * Math.min(capacity, maximumSegments)
    );

    for (const name of ['count', 'requiredCount', 'overflow'] as const) {
      const view = status[name];
      if (name !== 'count' && view === undefined) continue;
      const statusPath = `${path}.status.${name}`;
      validateRequirement(id, view !== undefined, `${statusPath} must contain one uint32 row`);
      validateSinglePackedView(view, ['uint32'], `${id} ${statusPath}`);
      validateViewLength(id, statusPath, view, 1);
      outputs[statusPath] = view;
    }

    validateContourLevelDraw(id, path, level);
    const defaultDraw = isDefaultContourDraw(level);
    const rasterOutputs = {
      [`${path}.vertices`]: vertices,
      [`${path}.status.count`]: status.count,
      [`${path}.status.requiredCount`]: status.requiredCount,
      [`${path}.status.overflow`]: status.overflow,
      [`${path}.draw`]: defaultDraw ? draw?.words : undefined
    };
    // GPURasterContours requires distinct buffers even for disjoint writable views.
    const rasterOutputBuffers = new Map<object, string>();
    for (const [name, view] of Object.entries(rasterOutputs)) {
      if (!view) continue;
      const buffer = getGraphViewPhysicalBufferIdentity(view);
      const previous = rasterOutputBuffers.get(buffer);
      validateRequirement(
        id,
        previous === undefined,
        `${name} and ${previous} must use separate buffers`
      );
      rasterOutputBuffers.set(buffer, name);
    }
    validateGraphOutputsDisjointFromInputs(id, rasterOutputs, {
      ...rasterInputs,
      [`${path}.level`]: inputs[`${path}.level`]
    });
    if (draw) {
      if (!defaultDraw) {
        validateWritableBuffersDisjointFromReadOnly(
          id,
          {[`${path}.draw`]: draw.words},
          {[`${path}.status.count`]: status.count}
        );
      }
      const byteOffset =
        draw.words.byteOffset + (level.drawCommandIndex ?? 0) * draw.recordByteLength;
      outputs[`${path}.draw`] = getContourWriteRange(
        draw.words,
        CONTOUR_DRAW_WORD_COUNT,
        byteOffset
      );
    }
  }

  // Across dispatches only live bytes matter. Shared read-only inputs may overlap each other.
  type Range = {name: string; start: number; end: number; writable: boolean};
  const rangesByBuffer = new Map<object, Range[]>();
  for (const [views, writable] of [
    [outputs, true],
    [inputs, false]
  ] as const) {
    for (const [name, view] of Object.entries(views)) {
      if (!view || view.length === 0) continue;
      const buffer = getGraphViewPhysicalBufferIdentity(view);
      const ranges = rangesByBuffer.get(buffer) ?? [];
      ranges.push({
        name,
        start: view.byteOffset,
        end: view.byteOffset + (view.length - 1) * view.byteStride + view.rowByteLength,
        writable
      });
      rangesByBuffer.set(buffer, ranges);
    }
  }
  for (const ranges of rangesByBuffer.values()) {
    let furthestRange: Range | undefined;
    let lastWrite: Range | undefined;
    for (const range of ranges.sort((first, second) => first.start - second.start)) {
      const previous = range.writable ? furthestRange : lastWrite;
      if (previous) {
        validateRequirement(
          id,
          previous.end <= range.start,
          `${previous.name} and ${range.name} logical byte ranges must not overlap when views share buffers`
        );
      }
      if (!furthestRange || range.end > furthestRange.end) furthestRange = range;
      if (range.writable) lastWrite = range;
    }
  }

  for (const [index, {status}] of props.levels.entries()) {
    if (!status.overflow) continue;
    // The aggregate flag and the current level's overflow are bound in the same dispatch.
    validateGraphOutputsDisjointFromInputs(
      id,
      {'output.status.overflow': aggregateOverflow},
      {[`levels[${index}].status.overflow`]: status.overflow}
    );
  }
}

function isDefaultContourDraw(level: GPUTerrainContourLevel): boolean {
  return (
    (level.drawLayout ?? 'instanced') === 'instanced' && (level.verticesPerInstance ?? 2) === 2
  );
}

function validateContourLevelDraw(id: string, path: string, level: GPUTerrainContourLevel): void {
  const {draw} = level;
  if (!draw) {
    validateRequirement(
      id,
      level.drawCommandIndex === undefined &&
        level.drawLayout === undefined &&
        level.verticesPerInstance === undefined,
      `${path}.drawCommandIndex, drawLayout and verticesPerInstance require draw`
    );
    return;
  }
  const layout = level.drawLayout ?? 'instanced';
  validateRequirement(
    id,
    layout === 'instanced' || layout === 'line-list',
    `${path}.drawLayout must be 'instanced' or 'line-list'`
  );
  if (level.verticesPerInstance !== undefined) {
    validateRequirement(
      id,
      layout === 'instanced',
      `${path}.verticesPerInstance requires drawLayout 'instanced'`
    );
    validateRequirement(
      id,
      Number.isInteger(level.verticesPerInstance) &&
        level.verticesPerInstance >= 1 &&
        level.verticesPerInstance <= MAXIMUM_VERTICES_PER_INSTANCE,
      `${path}.verticesPerInstance must be a positive integer in [1, ${MAXIMUM_VERTICES_PER_INSTANCE}]`
    );
  }
  const commandIndex = level.drawCommandIndex ?? 0;
  validateRequirement(
    id,
    Number.isSafeInteger(commandIndex) && commandIndex >= 0,
    `${path}.drawCommandIndex must be a non-negative integer`
  );
  validateRequirement(
    id,
    draw.type === 'draw' &&
      draw.recordByteLength === CONTOUR_DRAW_WORD_COUNT * Uint32Array.BYTES_PER_ELEMENT,
    `${path}.draw must be a 16-byte non-indexed indirect draw record view`
  );
  validateRequirement(
    id,
    commandIndex < draw.capacity,
    `${path}.drawCommandIndex exceeds the indirect draw capacity (${draw.capacity} records)`
  );
  validateSinglePackedView(draw.words, ['uint32'], `${id} ${path}.draw words`);
  validateRequirement(
    id,
    draw.words.buffer === draw.buffer &&
      draw.words.length >= draw.capacity * CONTOUR_DRAW_WORD_COUNT,
    `${path}.draw words must span every draw record`
  );
}

function createContourDrawNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  index: number,
  level: GPUTerrainContourLevel,
  draw: DrawCommandBufferView
): GPUCommandNode<Parameters> {
  const capacity = level.capacity ?? Math.floor(level.vertices.length / 2);
  const wordOffset = (level.drawCommandIndex ?? 0) * CONTOUR_DRAW_WORD_COUNT;
  const isLineList = level.drawLayout === 'line-list';
  return createWGSLKernelNode<Parameters>(graph, {
    id: `${id}-level-${index}-draw`,
    operation: 'GPUTerrainContours',
    variant: 'draw',
    bindings: [
      {name: 'segmentCount', view: level.status.count, type: 'u32', access: 'read'},
      {name: 'drawWords', view: draw.words, type: 'u32', access: 'read_write'}
    ],
    invocationCount: 1,
    body: `let count = min(segmentCount[segmentCountOffset], ${capacity}u);
  let base = drawWordsOffset + ${wordOffset}u;
  drawWords[base] = ${isLineList ? '2u * count' : `${level.verticesPerInstance ?? 2}u`};
  drawWords[base + 1u] = ${isLineList ? '1u' : 'count'};
  drawWords[base + 2u] = 0u;
  drawWords[base + 3u] = 0u;`
  });
}
