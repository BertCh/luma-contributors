// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../../analysis-core/contracts/spatial-context';
import {validateWritableImportHandles} from '../../../analysis-core/counter-random-stream/validate-writable-import-handles';
import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';
import {validateGraphChunkBindingRanges} from '../../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPU_EMPTY_SPACE_SKIP_MAXIMUM_AXIS_CELLS,
  GPU_EMPTY_SPACE_SKIP_MAXIMUM_CELL_COUNT
} from '../empty-space-skip-parameters';
import {createNestedEmptySpaceSkipNode} from './nested-empty-space-skip-kernels';
import {
  GPU_NESTED_EMPTY_SPACE_SKIP_MAXIMUM_BRICK_CELL_WORD_COUNT,
  GPU_NESTED_EMPTY_SPACE_SKIP_MAXIMUM_BRICK_COUNT,
  GPU_NESTED_EMPTY_SPACE_SKIP_MAXIMUM_RAY_COUNT
} from './nested-empty-space-skip-parameters';

const LATTICE_SPATIAL_CONTEXT = {
  coordinateSpace: 'discrete-grid',
  metric: 'none',
  gridFamily: 'cartesian'
} as const satisfies GPUSpatialContext;

/** Describe residency in the brick records or cell states. Omit any producer status port. */
export type GPUNestedEmptySpaceSkipTraversalInput = {
  /** Logical grid shape with x-fastest storage. Use depth 1 for a raster. */
  dimensions: readonly [width: number, height: number, depth: number];
  /**
   * Rows are [kind, address]. Row zero covers a cube at the origin whose side is the smallest
   * power of two enclosing the grid. The logical grid clips the cube and all its descendants.
   * An empty tag certifies every in-grid cell in the brick is known empty. An unknown tag
   * supplies no usable information. Both ignore the address.
   * A branch's address is the first row of a forward child octet starting at a row 1 + 8n.
   * Order within it is x + 2y + 4z, with each bit choosing the upper half of its axis.
   * A cells tag's address is a word index relative to brickCells. Keep indirection fixed
   * across submissions. Unknown children can be represented by explicit unknown records.
   */
  bricks: GraphDataView<'uint32x2'>;
  /**
   * Atlas of dense brick cells. Each stored brick starts at a word boundary, with sixteen
   * two-bit states per word, low bits first. Order is x-fastest within the brick clipped
   * to the logical grid. Zero represents an unavailable cell, including holes in a partially
   * resident brick. If omitted, every cells tag is treated as unknown.
   */
  brickCells?: GraphDataView<'uint32'>;
};

export type GPUNestedEmptySpaceSkipTraversalOutput = {
  /**
   * One packed [cellIndex, iterationCount, complete, iterationLimitReached] row per ray.
   * cellIndex is the x-fastest grid index of the first occupied cell, or 0xffffffff.
   * iterationCount counts tested terminal intervals (one empty brick or one voxel each;
   * a terminal unknown region counts once). Branch lookups are excluded.
   * complete is 1 for a certified hit or miss. It is 0 for an unknown region, a visited
   * malformed record, invalid endpoints, or a budget exit. iterationLimitReached is 1 only
   * if the budget ends before the ray is resolved. Both flags are rewritten on every run.
   */
  hits: GraphDataView<'uint32x4'>;
};

export type GPUNestedEmptySpaceSkipTraversalProps = {
  id?: string;
  input: GPUNestedEmptySpaceSkipTraversalInput;
  /** Defaults to a metric-free Cartesian discrete grid. */
  spatialContext?: GPUSpatialContext;
  /** Segment starts in corner-based grid coordinates, at 256 ticks per cell. */
  rayStarts: GraphDataView<'sint32x3'>;
  /** Exclusive segment ends in the same coordinate system and row order as rayStarts. */
  rayEnds: GraphDataView<'sint32x3'>;
  /** Per-ray terminal-interval limit in [0, width + height + depth]. Defaults to that sum. */
  maximumIterations?: number;
  /** Caller-owned packed destination on a buffer disjoint from the inputs. */
  output: GPUNestedEmptySpaceSkipTraversalOutput;
};

/**
 * First-occupied-cell traversal of aligned, caller-supplied voxel bricks. Rays are supplied
 * in quantized lattice coordinates, including z = 0 for 2D rasters, after any world transform.
 * The traversal only jumps over positively certified empty regions. Branches are refined and
 * unavailable occupancy stops the ray, so a later hit cannot hide an earlier unknown interval.
 *
 * Compile-time: ID, dimensions, spatialContext, iteration budget and all view layouts.
 * Per-frame: ray words, brick tags, brick cell states, and destination words. Child and atlas
 * addresses describe the caller's fixed layout. This class neither builds nor updates topology.
 */
export class GPUNestedEmptySpaceSkipTraversal implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly input: GPUNestedEmptySpaceSkipTraversalInput;
  private readonly rayStarts: GraphDataView<'sint32x3'>;
  private readonly rayEnds: GraphDataView<'sint32x3'>;
  private readonly hits: GraphDataView<'uint32x4'>;
  private readonly maximumIterations: number;
  private readonly views: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(props: GPUNestedEmptySpaceSkipTraversalProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'input',
      'spatialContext',
      'rayStarts',
      'rayEnds',
      'maximumIterations',
      'output'
    ]);
    const id = captured.id ?? 'nested-empty-space-skip-traversal';
    this.id = id;
    validateRequirement(id, captured.input != null, 'input must supply dimensions and bricks');
    validateRequirement(id, captured.output != null, 'output must supply hits');
    // Structural typing allows a composed producer port to retain loss evidence in its status.
    const source: GPUNestedEmptySpaceSkipTraversalInput & {status?: unknown} = captured.input;
    const {status, ...input} = captureConstructionFields(source, [
      'dimensions',
      'bricks',
      'brickCells',
      'status'
    ]);
    validateRequirement(
      id,
      status === undefined,
      'input.status must be omitted. Encode unavailable occupancy with unknown brick or cell states.'
    );
    const spatialContext = resolveGPUSpatialContext(
      `${id} spatialContext`,
      captured.spatialContext ?? LATTICE_SPATIAL_CONTEXT,
      {coordinateSpaces: ['discrete-grid'], metrics: ['none'], units: ['native']}
    );
    validateRequirement(
      id,
      spatialContext.gridFamily === LATTICE_SPATIAL_CONTEXT.gridFamily,
      `spatialContext.gridFamily must be '${LATTICE_SPATIAL_CONTEXT.gridFamily}'`
    );
    const {hits} = captureConstructionFields(captured.output, ['hits']);
    const {rayStarts, rayEnds} = captured;

    validateRequirement(
      id,
      input.dimensions?.length === 3,
      'input.dimensions must have exactly 3 axes'
    );
    const dimensions = [input.dimensions[0], input.dimensions[1], input.dimensions[2]] as const;
    for (const [axis, length] of dimensions.entries()) {
      validateCapacity(
        id,
        `input.dimensions[${axis}]`,
        length,
        1,
        GPU_EMPTY_SPACE_SKIP_MAXIMUM_AXIS_CELLS,
        'GPU_EMPTY_SPACE_SKIP_MAXIMUM_AXIS_CELLS'
      );
    }
    const [width, height, depth] = dimensions;
    validateMaximumCount(
      id,
      'input.dimensions cellCount',
      width * height * depth,
      GPU_EMPTY_SPACE_SKIP_MAXIMUM_CELL_COUNT,
      'GPU_EMPTY_SPACE_SKIP_MAXIMUM_CELL_COUNT'
    );
    const gridIterationLimit = width + height + depth;
    const maximumIterations =
      captured.maximumIterations === undefined ? gridIterationLimit : captured.maximumIterations;
    validateCapacity(id, 'maximumIterations', maximumIterations, 0, gridIterationLimit);

    validateSinglePackedView(input.bricks, ['uint32x2'], `${id} input.bricks`, id);
    validateCapacity(
      id,
      'input.bricks length',
      input.bricks.length,
      1,
      GPU_NESTED_EMPTY_SPACE_SKIP_MAXIMUM_BRICK_COUNT,
      'GPU_NESTED_EMPTY_SPACE_SKIP_MAXIMUM_BRICK_COUNT'
    );
    validateRequirement(
      id,
      (input.bricks.length - 1) % 8 === 0,
      'input.bricks length must be one root plus a multiple of 8 child rows'
    );
    if (input.brickCells !== undefined) {
      validateSinglePackedView(input.brickCells, ['uint32'], `${id} input.brickCells`, id);
      validateCapacity(
        id,
        'input.brickCells length',
        input.brickCells.length,
        1,
        GPU_NESTED_EMPTY_SPACE_SKIP_MAXIMUM_BRICK_CELL_WORD_COUNT,
        'GPU_NESTED_EMPTY_SPACE_SKIP_MAXIMUM_BRICK_CELL_WORD_COUNT'
      );
    }
    validateSinglePackedView(rayStarts, ['sint32x3'], `${id} rayStarts`, id);
    validateMaximumCount(
      id,
      'rayStarts length',
      rayStarts.length,
      GPU_NESTED_EMPTY_SPACE_SKIP_MAXIMUM_RAY_COUNT,
      'GPU_NESTED_EMPTY_SPACE_SKIP_MAXIMUM_RAY_COUNT'
    );
    validateSinglePackedView(rayEnds, ['sint32x3'], `${id} rayEnds`, id);
    validateViewLength(id, 'rayEnds', rayEnds, rayStarts.length);
    validateSinglePackedView(hits, ['uint32x4'], `${id} output.hits`, id);
    validateViewLength(id, 'output.hits', hits, rayStarts.length);

    const inputs = {
      'input.bricks': input.bricks,
      'input.brickCells': input.brickCells,
      rayStarts,
      rayEnds
    };
    const outputs = {'output.hits': hits};
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateWritableImportHandles(id, outputs, inputs);
    this.input = {...input, dimensions};
    this.rayStarts = rayStarts;
    this.rayEnds = rayEnds;
    this.hits = hits;
    this.maximumIterations = maximumIterations;
    this.views = {...inputs, ...outputs};
    this.estimatedCommandNodeCount = Number(rayStarts.length > 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, input, rayStarts, rayEnds, hits, maximumIterations, views} = this;
    if (rayStarts.length === 0) {
      validateGraphViewsBelongToGraph(id, graph, Object.values(views));
      return [];
    }
    validateGraphChunkBindingRanges(graph, id, views);
    return [
      createNestedEmptySpaceSkipNode(graph, id, input, rayStarts, rayEnds, hits, maximumIterations)
    ];
  }
}
