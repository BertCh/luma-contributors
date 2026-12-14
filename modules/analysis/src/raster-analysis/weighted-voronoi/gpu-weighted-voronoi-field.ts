// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUHistogram} from '@luma.gl/graph/gpu-primitives';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {getGraphViewBufferIdentity} from '../../analysis-core/graph-support/buffer-identity';
import type {GPURasterCellSizeMode} from '../../analysis-core/contracts/raster-grid';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {GPUApproximationStatusPort} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createFillNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getDistanceFieldJumpFloodSteps} from '../distance-field/distance-field-kernels';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {createJumpFloodVoronoiNodes} from './weighted-voronoi-jump-flood';
import {createExactVoronoiNode, WEIGHTED_VORONOI_OPERATION} from './weighted-voronoi-kernels';
import {
  GPU_WEIGHTED_VORONOI_PARAMETER_LENGTH,
  validateWeightedVoronoiAffine,
  WEIGHTED_VORONOI_MAXIMUM_CELL_COUNT,
  WEIGHTED_VORONOI_MAXIMUM_DIMENSION,
  WEIGHTED_VORONOI_MAXIMUM_EXACT_PAIR_COUNT,
  WEIGHTED_VORONOI_MAXIMUM_SEED_COUNT
} from './weighted-voronoi-parameters';

/** Score at Euclidean distance `d` from a seed of weight `w`. */
export type GPUWeightedVoronoiFieldMetric = 'additive' | 'multiplicative' | 'power';

/** Tiled conservative pruning or an approximate jump-flood preview. */
export type GPUWeightedVoronoiFieldMode = 'exact' | 'jump-flood';

export type GPUWeightedVoronoiFieldOutput = {
  /** One uint32 input seed row per cell. Ties take the lowest row. Missing is 0xffffffff. */
  allocation: GraphDataView<'uint32'>;
  /**
   * One float32 weighted score per cell (`d - w`, `d / w`, or `d² - w`). Missing is NaN.
   * A multiplicative score that overflows float32 is +Infinity with allocation and validity
   * preserved. Scores that round below float32 range are zero.
   */
  distances: GraphDataView<'float32'>;
  /** One uint32 per cell. 1 means the cell has an allocation, otherwise 0. */
  validity: GraphDataView<'uint32'>;
  /** One uint32 cell count per input seed, including zero for seeds without allocations. */
  cellCount: GraphDataView<'uint32'>;
  /** `approximation` is one uint32 row: 1 for jump flooding, 0 for the exact route. */
  status: Required<GPUApproximationStatusPort>;
};

/**
 * Compile-time: ID, grid dimensions and pixel interpretation, metric, mode, spatial context,
 * cell size mode, seed count and port layouts. Per-frame: packed affine, seed positions and
 * weights, and the optional cell mask. Each view is single and packed.
 */
export type GPUWeightedVoronoiFieldProps = {
  id?: string;
  grid: GPURasterMetadata;
  /** Native planar distance context, which is also the default. */
  spatialContext?: GPUSpatialContext;
  /** Uses the affine's planar world units. Only 'uniform' is supported. */
  cellSizeMode?: GPURasterCellSizeMode;
  /** Ten float32 values from `getGPUWeightedVoronoiFieldParameterValues` for the selected mode. */
  parameters: GraphDataView<'float32'>;
  /**
   * 1–1024 float32x2 point rows relative to the affine's local origin, including points outside
   * the raster. A row with a nonfinite coordinate or magnitude above 2^40 is ignored.
   */
  seedPositions: GraphDataView<'float32x2'>;
  /**
   * One float32 weight per seed. Additive and power weights are signed and bounded by 2^80 in
   * magnitude. Multiplicative weights may be any positive finite float32, including subnormals.
   * Unusable rows are ignored.
   */
  seedWeights: GraphDataView<'float32'>;
  /** Defaults to 'additive'. */
  metric?: GPUWeightedVoronoiFieldMetric;
  /** Defaults to 'exact'. */
  mode?: GPUWeightedVoronoiFieldMode;
  /**
   * Optional cell validity or barrier mask. Zeros exclude cells from allocation and counts.
   * Nonzero cells use straight-line distances across the plane, including across masked cells.
   */
  mask?: GraphDataView<'uint32'>;
  /** Caller-owned, row-major results. Each output uses a separate buffer, disjoint from the inputs. */
  output: GPUWeightedVoronoiFieldOutput;
};

const HISTOGRAM_COMMAND_NODE_COUNT = 2;
const JUMP_FLOOD_FIXED_COMMAND_NODE_COUNT = 5;

/**
 * Assigns raster cell centers to weighted points in native planar world coordinates. The affine
 * is authoritative, including shear, rotation, and row direction. The exact route is reference
 * tier: at most 1024 seeds, 2^24 cells, sides up to 16384 and 2^28 cell–seed evaluations at worst.
 *
 * A tile's axis-aligned box contains every evaluated center. For a seed, the componentwise
 * distance to the box gives a Euclidean lower bound `L`; the componentwise farthest extents
 * give an upper bound `U`. Thus `L ≤ d ≤ U` throughout the tile. For the additive score,
 * subtracting the same `w` preserves the order, giving `[L-w, U-w]`. For the multiplicative
 * score, division by positive `w` preserves the order, giving `[L/w, U/w]`. For power,
 * squaring the nonnegative endpoints and subtracting `w` gives `[L²-w, U²-w]`.
 *
 * The box is reduced from the actual float32 centers. Additive and multiplicative norms use
 * scaled significands and integer exponents, preserving normal distances when their squares
 * underflow. Multiplicative scores retain that representation through comparison, independently
 * of how the selected score rounds to float32 for output. Near cancellation, power scoring
 * recovers rounding residuals from the coordinate differences and squared norm. Additive
 * scoring uses the corrected squared-norm difference divided by `d + w`. Power error is
 * measured against the uncancelled scale (squared distance plus |weight|), with a conservative
 * envelope of 2^-16 times that scale plus 2^-24 for computed float32 centers.
 *
 * Additive scoring converts the norm to float32 before applying the weight. Norms below
 * 2^-126 become zero at that conversion, so subnormal distances can tie with coincident
 * seeds. Subnormal additive scores can also round or flush to zero.
 *
 * Additive and power bounds expand by 2^-16 times the upper uncancelled scale, with a 2^-24
 * floor. The multiplicative bound expands the distance before division by 2^-16 times its
 * upper distance plus 2^-124. These guards cover rounding of component differences, norms and
 * weight application, including flushed subnormal differences. A candidate is dropped only if
 * its lower bound exceeds the smallest upper bound. Thus a surviving evaluation produces the
 * same winner and tie break as exhaustive evaluation using the same shader score. Near ties
 * can differ from float64 arithmetic.
 *
 * Jump flooding places each seed at its rounded and clamped inverse-affine grid position. If
 * several seeds land there, only the best score there survives (lowest row on ties). A fixed
 * halving schedule propagates these original seed rows. It may miss disconnected regions or
 * seeds suppressed at shared anchors, and it has no guaranteed distance error bound.
 */
export class GPUWeightedVoronoiField implements GPUCommandNodeProducer {
  readonly id: string;
  readonly metric: GPUWeightedVoronoiFieldMetric;
  readonly mode: GPUWeightedVoronoiFieldMode;
  readonly cellCount: number;
  readonly seedCount: number;
  readonly estimatedCommandNodeCount: number;
  private readonly props: GPUWeightedVoronoiFieldProps & {
    id: string;
    metric: GPUWeightedVoronoiFieldMetric;
  };
  private readonly jumpSteps: readonly number[];
  private readonly views: readonly (GraphDataView | undefined)[];
  private readonly histogram: GPUHistogram<'uint32'>;

  constructor(props: GPUWeightedVoronoiFieldProps) {
    const construction = captureConstructionFields(props, [
      'id',
      'grid',
      'metric',
      'mode',
      'parameters',
      'seedPositions',
      'seedWeights',
      'mask',
      'output',
      'spatialContext',
      'cellSizeMode'
    ]);
    const id = construction.id ?? 'weighted-voronoi';
    this.id = id;
    validateRequirement(
      id,
      typeof construction.grid === 'object' && construction.grid !== null,
      'grid must be a raster metadata object'
    );
    validateRequirement(
      id,
      typeof construction.output === 'object' && construction.output !== null,
      'output must be a raster result object'
    );
    const gridFields = captureConstructionFields(construction.grid, [
      'width',
      'height',
      'affine',
      'pixelInterpretation'
    ]);
    const sourceAffine = gridFields.affine;
    validateRequirement(
      id,
      Array.isArray(sourceAffine as unknown) && sourceAffine.length === 6,
      'grid.affine must be an array of six finite values'
    );
    const affine = Object.freeze([...sourceAffine] as const);
    validateRequirement(
      id,
      affine.every(Number.isFinite),
      'grid.affine must be an array of six finite values'
    );
    const grid = Object.freeze({...gridFields, affine});
    const outputFields = captureConstructionFields(construction.output, [
      'allocation',
      'distances',
      'validity',
      'cellCount',
      'status'
    ]);
    validateRequirement(
      id,
      typeof outputFields.status === 'object' && outputFields.status !== null,
      'output.status must provide one uint32 approximation row'
    );
    const status = captureWritableStatusFields(id, outputFields.status, ['approximation']);
    const output = Object.freeze({...outputFields, status});
    const {parameters, seedPositions, seedWeights, mask} = construction;
    this.metric = construction.metric ?? 'additive';
    this.mode = construction.mode ?? 'exact';
    const spatialContext = resolveGPUSpatialContext(id, construction.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native'],
      measure: 'distance'
    });
    validateRequirement(
      id,
      (construction.cellSizeMode ?? 'uniform') === 'uniform',
      'cellSizeMode must be uniform'
    );
    validateRequirement(
      id,
      ['additive', 'multiplicative', 'power'].includes(this.metric),
      'metric must be additive, multiplicative or power'
    );
    validateRequirement(
      id,
      this.mode === 'exact' || this.mode === 'jump-flood',
      'mode must be exact or jump-flood'
    );
    validateCapacity(id, 'grid.width', grid.width, 1, WEIGHTED_VORONOI_MAXIMUM_DIMENSION);
    validateCapacity(id, 'grid.height', grid.height, 1, WEIGHTED_VORONOI_MAXIMUM_DIMENSION);
    validateRequirement(
      id,
      grid.pixelInterpretation === 'area' || grid.pixelInterpretation === 'point',
      'grid.pixelInterpretation must be area or point'
    );
    this.cellCount = grid.width * grid.height;
    validateMaximumCount(
      id,
      'grid cell count',
      this.cellCount,
      WEIGHTED_VORONOI_MAXIMUM_CELL_COUNT
    );
    validateWeightedVoronoiAffine(id, grid, this.mode);
    validateSinglePackedView(parameters, ['float32'], `${id} parameters`);
    validateRequirement(
      id,
      parameters.length >= GPU_WEIGHTED_VORONOI_PARAMETER_LENGTH,
      `parameters must contain at least ${GPU_WEIGHTED_VORONOI_PARAMETER_LENGTH} values`
    );
    validateSinglePackedView(seedPositions, ['float32x2'], `${id} seedPositions`);
    this.seedCount = seedPositions.length;
    validateCapacity(
      id,
      'seedPositions.length',
      this.seedCount,
      1,
      WEIGHTED_VORONOI_MAXIMUM_SEED_COUNT
    );
    if (this.mode === 'exact') {
      validateMaximumCount(
        id,
        'grid cell count times seedPositions.length',
        this.cellCount * this.seedCount,
        WEIGHTED_VORONOI_MAXIMUM_EXACT_PAIR_COUNT
      );
    }
    for (const [name, view, format, rowCount] of [
      ['seedWeights', seedWeights, 'float32', this.seedCount],
      ['output.allocation', output.allocation, 'uint32', this.cellCount],
      ['output.distances', output.distances, 'float32', this.cellCount],
      ['output.validity', output.validity, 'uint32', this.cellCount],
      ['output.cellCount', output.cellCount, 'uint32', this.seedCount],
      ['output.status.approximation', status.approximation, 'uint32', 1],
      ...(mask ? [['mask', mask, 'uint32', this.cellCount] as const] : [])
    ] as const) {
      validateViewLength(id, name, view, rowCount);
      validateSinglePackedView(view, [format], `${id} ${name}`);
    }

    const inputs = {parameters, seedPositions, seedWeights, mask};
    const outputs = {
      'output.allocation': output.allocation,
      'output.distances': output.distances,
      'output.validity': output.validity,
      'output.cellCount': output.cellCount,
      'output.status.approximation': status.approximation
    };
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    const outputBuffers = Object.values(outputs).map(getGraphViewBufferIdentity);
    validateRequirement(
      id,
      new Set(outputBuffers).size === outputBuffers.length,
      'output views must use separate buffers'
    );
    this.views = [...Object.values(inputs), ...Object.values(outputs)];
    this.props = Object.freeze({
      ...construction,
      id,
      grid,
      spatialContext,
      output,
      metric: this.metric,
      mode: this.mode
    });

    this.jumpSteps = this.mode === 'jump-flood' ? getDistanceFieldJumpFloodSteps(grid, 0) : [];
    const routeNodeCount =
      this.mode === 'exact' ? 1 : JUMP_FLOOD_FIXED_COMMAND_NODE_COUNT + this.jumpSteps.length;
    this.estimatedCommandNodeCount = routeNodeCount + 1 + HISTOGRAM_COMMAND_NODE_COUNT;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    // With N bins on [0,N], uint32 seed index i < N maps to floor(i * N/N) = i.
    // The missing-key sentinel lies outside the domain and is excluded.
    this.histogram = new GPUHistogram({
      id: `${id}-cell-count`,
      input: output.allocation,
      output: output.cellCount,
      domain: [0, this.seedCount]
    });
  }

  /** Declares allocation, per-seed counts, and route status in the caller's graph. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, mode} = this;
    validateGraphViewsBelongToGraph(id, graph, this.views);
    validateRasterStorageBindings(
      graph,
      id,
      this.views,
      mode === 'jump-flood'
        ? {
            'jump-flood cell plane': this.cellCount * 4,
            'seed anchor nominations': this.seedCount * 8
          }
        : {}
    );
    const nodes =
      mode === 'exact'
        ? [createExactVoronoiNode(graph, props)]
        : createJumpFloodVoronoiNodes(graph, props, this.jumpSteps);
    return [
      ...nodes,
      ...this.histogram.getCommandNodes(graph),
      createFillNode(graph, {
        id: `${id}-approximation`,
        operation: WEIGHTED_VORONOI_OPERATION,
        view: props.output.status.approximation,
        type: 'u32',
        value: mode === 'exact' ? '0u' : '1u'
      })
    ];
  }
}
