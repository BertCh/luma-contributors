// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {resolveKernelShapeName} from '../shared/kernel-shape-name';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView,
  type GPUGraphVectorView as GraphVectorView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {ANALYSIS_GRID_COORDINATE_WGSL} from '../../analysis-core/kernels/analysis-grid';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  getGPUGridIndexMaximumCellCount,
  getGraphViewChunks,
  isGraphVectorView,
  validateCapacity,
  validateCommandNodeBudget,
  validateFiniteNumber,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewTopology,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateSinglePackedView,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateRasterGrid} from '../../analysis-core/graph-support/raster-grid-metadata';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/index';
import {createGridCellRowOrderNodes} from '../shared/grid-cell-row-order';
import {createPointNeighborGridIndexNodes} from '../../analysis-core/kernels/point-neighbor-grid-index';
import {
  getDensityDomainConstantsWGSL,
  getDensityNeighborScanWGSL,
  DENSITY_VALUE_WGSL
} from './density-neighbor-wgsl';
import {
  getGPUKernelDensityParameterValues,
  GPU_KERNEL_DENSITY_MAXIMUM_POINT_COUNT,
  GPU_KERNEL_DENSITY_PARAMETER_LENGTH,
  type GPUKernelDensityNormalization
} from './gpu-kernel-density';
import {
  GPU_KERNEL_DENSITY_GAUSSIAN_TRUNCATION,
  type GPUKernelDensityKernel,
  type GPUKernelDensityKernelName
} from './kernel-density-math';
import {getKernelValueWGSL} from './kernel-density-wgsl';

import {
  DENSITY_MAXIMUM_SORT_ROW_COUNT,
  DENSITY_MAXIMUM_INDEX_DIMENSION,
  stageDensityOutputViews,
  validateDensityIndexedScratch,
  validateDensityViewBindings,
  validateDensityWritableViews
} from './density-point-passes';

import {
  snapshotDensityConstructionProps,
  type DensityConstructionSnapshot
} from './density-construction-snapshot';
import {
  getAdaptiveChunkNodeEstimate,
  getChunkedAdaptiveDensityNodes,
  type AdaptiveDensityChunk
} from './adaptive-density-chunks';
import {
  ADAPTIVE_PARAMETER_VALIDITY_WGSL,
  ADAPTIVE_POINT_BANDWIDTH_WGSL,
  ADAPTIVE_SENSITIVITY_WGSL,
  getAdaptivePilotContributionWGSL,
  getAdaptivePointWeightsWGSL,
  getAdaptiveRasterContributionWGSL,
  getAdaptiveRasterFrameWGSL,
  getAdaptiveRasterResultWGSL
} from './adaptive-density-wgsl';

const OPERATION = 'GPUAdaptiveBandwidthKernelDensity';

/** Number of float32 elements in a {@link GPUAdaptiveBandwidthKernelDensity} parameter view. */
export const GPU_ADAPTIVE_BANDWIDTH_KERNEL_DENSITY_PARAMETER_LENGTH =
  GPU_KERNEL_DENSITY_PARAMETER_LENGTH + 1;

/** Default sensitivity of the Abramson rule: the square root, `alpha = 1/2` (Abramson 1982). */
export const GPU_ADAPTIVE_BANDWIDTH_DEFAULT_SENSITIVITY = 0.5;

/**
 * Default and largest accepted `bandwidthFactorLimit`. The gather of a cell must search as far as
 * the widest point bandwidth, `5 h L` for a Gaussian kernel, so the limit bounds the cost; 16
 * widens the search square 256-fold.
 */
export const GPU_ADAPTIVE_BANDWIDTH_DEFAULT_FACTOR_LIMIT = 4;
export const GPU_ADAPTIVE_BANDWIDTH_MAXIMUM_FACTOR_LIMIT = 16;

/** Per-frame settings of {@link GPUAdaptiveBandwidthKernelDensity}. */
export type GPUAdaptiveBandwidthKernelDensitySettings = {
  /** Pilot and global bandwidth `h` in position units. Positive and finite as float32. */
  bandwidth: number;
  /** Abramson exponent `alpha` in `[0, 1]`; 0 is the fixed bandwidth. Defaults to 1/2. */
  sensitivity?: number;
};

/**
 * Packs per-frame parameters: the layout of `getGPUKernelDensityParameterValues` (slots 0 to 8, the
 * window slots unused) followed by the sensitivity in slot 9.
 *
 * @param settings Bandwidth and sensitivity.
 * @param grid The output grid: axis-aligned with a nonzero finite cell size.
 * @param target Optional destination of at least
 *   {@link GPU_ADAPTIVE_BANDWIDTH_KERNEL_DENSITY_PARAMETER_LENGTH} elements.
 */
export function getGPUAdaptiveBandwidthKernelDensityParameterValues(
  settings: GPUAdaptiveBandwidthKernelDensitySettings,
  grid: GPURasterMetadata,
  target: Float32Array = new Float32Array(GPU_ADAPTIVE_BANDWIDTH_KERNEL_DENSITY_PARAMETER_LENGTH)
): Float32Array {
  if (target.length < GPU_ADAPTIVE_BANDWIDTH_KERNEL_DENSITY_PARAMETER_LENGTH) {
    throw new Error(
      `Adaptive kernel density parameter target must hold ${GPU_ADAPTIVE_BANDWIDTH_KERNEL_DENSITY_PARAMETER_LENGTH} elements`
    );
  }
  const sensitivity = settings.sensitivity ?? GPU_ADAPTIVE_BANDWIDTH_DEFAULT_SENSITIVITY;
  if (!(sensitivity >= 0 && sensitivity <= 1)) {
    throw new Error('Adaptive kernel density sensitivity must be in [0, 1]');
  }
  getGPUKernelDensityParameterValues({bandwidth: settings.bandwidth}, grid, target);
  target[GPU_KERNEL_DENSITY_PARAMETER_LENGTH] = sensitivity;
  return target;
}

/** Properties for {@link GPUAdaptiveBandwidthKernelDensity}. */
export type GPUAdaptiveBandwidthKernelDensityProps<
  Positions extends
    | GraphDataView<'float32x2'>
    | GraphVectorView<'float32x2'> = GraphDataView<'float32x2'>,
  Weights extends GraphDataView<'float32'> | GraphVectorView<'float32'> = GraphDataView<'float32'>
> = {
  /** Prefix for generated node and transient IDs. Defaults to `'adaptive-kernel-density'`. */
  id?: string;
  /** Planar/native only, as {@link GPUKernelDensity}. */
  spatialContext?: GPUSpatialContext;
  /** Packed or ordered chunked point positions in the same units as the grid and bandwidth. */
  positions: Positions;
  /** Optional non-negative weights, with the same layout as positions. Non-finite weights exclude the row. */
  weights?: Weights;
  /** Optional uint32 inclusion mask, packed or chunked to match positions. Nonzero keeps a row. */
  mask?: GraphDataView<'uint32'> | GraphVectorView<'uint32'>;
  /**
   * Per-frame float32 view of at least
   * {@link GPU_ADAPTIVE_BANDWIDTH_KERNEL_DENSITY_PARAMETER_LENGTH} values written with
   * {@link getGPUAdaptiveBandwidthKernelDensityParameterValues}.
   */
  parameters: GraphDataView<'float32'>;
  /** Output raster grid, as {@link GPUKernelDensityProps.grid}. */
  grid: GPURasterMetadata;
  /** Dimensions of the internal `GPUGridIndex`, as {@link GPUKernelDensityProps.indexGridSize}. */
  indexGridSize: readonly [number, number];
  /** Inclusive point domain of the grid index; points outside it are excluded. */
  indexBounds: readonly [number, number, number, number];
  /** Kernel, as {@link GPUKernelDensityProps.kernel}. Defaults to `'gaussian'`. */
  kernel?: GPUKernelDensityKernelName;
  /** `'intensity'` (default) or `'probability'`, as {@link GPUKernelDensityProps.normalization}. */
  normalization?: GPUKernelDensityNormalization;
  /**
   * Each point bandwidth is clamped to `[h / L, h L]` with `L` this limit (compile-time: it sets
   * the search radius). Defaults to {@link GPU_ADAPTIVE_BANDWIDTH_DEFAULT_FACTOR_LIMIT}.
   */
  bandwidthFactorLimit?: number;
  /** Caller-owned outputs. */
  output: GPUAdaptiveBandwidthKernelDensityOutput;
};

/** Caller-owned outputs of {@link GPUAdaptiveBandwidthKernelDensity}. */
export type GPUAdaptiveBandwidthKernelDensityOutput = {
  /** Density per cell (`grid.width * grid.height` rows). NaN for an invalid frame or probability with zero weight. */
  values: GraphDataView<'float32'>;
  /** Optional one-row sum of the included weights, the divisor of `'probability'`. */
  weightSum?: GraphDataView<'float32'>;
  /** Packed bandwidths in original row order. Zero for excluded rows or invalid adaptive parameters. */
  pointBandwidths?: GraphDataView<'float32'>;
  /** Packed pilots in original row order. Zero for excluded rows or invalid adaptive parameters. */
  pilotDensities?: GraphDataView<'float32'>;
};

const CONSTRUCTION_FIELDS = [
  'bandwidthFactorLimit',
  'grid',
  'id',
  'indexBounds',
  'indexGridSize',
  'kernel',
  'mask',
  'normalization',
  'output',
  'parameters',
  'positions',
  'spatialContext',
  'weights'
] as const;
const CONSTRUCTION_OUTPUT_FIELDS = [
  'values',
  'weightSum',
  'pointBandwidths',
  'pilotDensities'
] as const;

type AdaptiveBandwidthKernelDensityConstructionSnapshot<
  Positions extends GraphDataView<'float32x2'> | GraphVectorView<'float32x2'>,
  Weights extends GraphDataView<'float32'> | GraphVectorView<'float32'>
> = DensityConstructionSnapshot<
  GPUAdaptiveBandwidthKernelDensityProps<Positions, Weights>,
  (typeof CONSTRUCTION_FIELDS)[number],
  (typeof CONSTRUCTION_OUTPUT_FIELDS)[number],
  never
>;

/**
 * Adaptive-bandwidth (variable-kernel) density estimate on a raster: the bandwidth of each point
 * is wider where the data are sparse and narrower where they are dense.
 *
 * `lambda(u) = sum_i w_i K_{h_i}(|u - x_i|)` with `h_i = h * clamp((f(x_i) / g)^(-alpha), 1/L, L)`,
 * where `f` is the fixed-bandwidth pilot estimate with bandwidth `h` (including the point itself),
 * `g = exp(sum_i w_i ln f(x_i) / sum_i w_i)` is its weighted geometric mean and `alpha` is
 * the sensitivity, 1/2 for the square-root law. With `alpha = 0` this is the fixed-bandwidth
 * estimate up to the truncation of the support.
 *
 * **Reference.** Abramson (1982), "On bandwidth variation in kernel estimates: a square root law",
 * Annals of Statistics 10(4); Silverman (1986), Density Estimation for Statistics and Data
 * Analysis, section 5.3.1 (the two-stage form with a geometric-mean scale). The specs compare
 * with an independent binary64 evaluation of those formulas; no package was run (spatstat's
 * `adaptive.density` is a different, resampling-based scheme and was not used).
 *
 * It reuses the kernel shapes, support radii and the parameter packer of {@link GPUKernelDensity}
 * and the same sorted `GPUGridIndex` gather; {@link GPUKernelDensity} itself is unchanged, so its
 * results do not depend on this class. The clamp `L` is a deliberate approximation that keeps the
 * search radius finite. Not implemented: edge correction, the binned method, polygon windows,
 * bandwidth selection.
 *
 * Multi-chunk pilot queries visit every nonempty source chunk before the global geometric mean.
 * Inputs use matching ordered chunk boundaries (including an explicit singleton vector). Ineligible
 * rows (zero mask or weight, negative/non-finite weight, or an out-of-domain/non-finite position) keep
 * their row slots. Chunked execution is subject to per-binding limits and a command budget for the
 * quadratic number of chunk pairs. Its float32 summation order can differ from the packed path.
 * Resident bandwidth must be positive and finite, and sensitivity must be in `[0, 1]`. The
 * multi-chunk route additionally checks that the smallest clamped bandwidth is at least `2^-63`
 * and the largest clamped kernel support radius is below `2^64`, using float32 arithmetic. Invalid
 * parameters produce NaN raster values and zero point diagnostics. The eligible `weightSum`
 * is still published. The packed and single-nonempty-chunk routes use the legacy raster search.
 *
 * Per-frame: contents of `parameters` (bandwidth, sensitivity), positions, weights and mask.
 * Compile-time: grid size, point count and chunk boundaries, index size and bounds, `kernel`,
 * `normalization`, `bandwidthFactorLimit` and the presence of optional inputs and outputs.
 */
export class GPUAdaptiveBandwidthKernelDensity<
  Positions extends
    | GraphDataView<'float32x2'>
    | GraphVectorView<'float32x2'> = GraphDataView<'float32x2'>,
  Weights extends GraphDataView<'float32'> | GraphVectorView<'float32'> = GraphDataView<'float32'>
> implements GPUCommandNodeProducer
{
  /** Prefix for every node and transient ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: AdaptiveBandwidthKernelDensityConstructionSnapshot<Positions, Weights>;
  /** Resolved coordinate and metric contract (planar/native). */
  readonly spatialContext: GPUSpatialContext;
  /** Canonical kernel name; `'bisquare'` reads back as `'quartic'`. */
  readonly kernel: GPUKernelDensityKernel;
  /** Resolved output scaling. */
  readonly normalization: GPUKernelDensityNormalization;
  /** Resolved clamp of the point bandwidth factor. */
  readonly bandwidthFactorLimit: number;
  /** `grid.width * grid.height`. */
  readonly cellCount: number;
  /** Upper bound on the graph's command count when there are multiple nonempty chunks. */
  readonly estimatedCommandNodeCount: number | undefined;
  private readonly chunks: readonly AdaptiveDensityChunk[];

  constructor(inputProps: GPUAdaptiveBandwidthKernelDensityProps<Positions, Weights>) {
    const props = snapshotDensityConstructionProps(
      inputProps,
      CONSTRUCTION_FIELDS,
      CONSTRUCTION_OUTPUT_FIELDS,
      []
    );
    const id = props.id ?? 'adaptive-kernel-density';
    this.id = id;
    this.props = props;
    this.cellCount = validateRasterGrid(id, props.grid);
    this.spatialContext = resolveGPUSpatialContext(id, props.spatialContext, {
      ...GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
      measure: 'area'
    } as const);
    this.kernel = resolveKernelShapeName(id, props.kernel ?? 'gaussian', [
      'gaussian',
      'quartic',
      'epanechnikov'
    ]);
    this.normalization = props.normalization ?? 'intensity';
    this.bandwidthFactorLimit =
      props.bandwidthFactorLimit ?? GPU_ADAPTIVE_BANDWIDTH_DEFAULT_FACTOR_LIMIT;
    validateRequirement(
      id,
      ['gaussian', 'quartic', 'epanechnikov'].includes(this.kernel),
      'kernel must be gaussian, quartic (alias bisquare) or epanechnikov'
    );
    validateRequirement(
      id,
      ['intensity', 'probability'].includes(this.normalization),
      'normalization must be intensity or probability'
    );
    validateFiniteNumber(id, 'bandwidthFactorLimit', this.bandwidthFactorLimit);
    validateRequirement(
      id,
      this.bandwidthFactorLimit >= 1 &&
        this.bandwidthFactorLimit <= GPU_ADAPTIVE_BANDWIDTH_MAXIMUM_FACTOR_LIMIT,
      `bandwidthFactorLimit must be in [1, ${GPU_ADAPTIVE_BANDWIDTH_MAXIMUM_FACTOR_LIMIT}]`
    );
    validateRequirement(
      id,
      props.indexGridSize.length === 2,
      'indexGridSize must contain exactly two dimensions'
    );
    for (const [name, size] of [
      ['indexGridSize[0]', props.indexGridSize[0]],
      ['indexGridSize[1]', props.indexGridSize[1]]
    ] as const) {
      validateCapacity(id, name, size, 1, DENSITY_MAXIMUM_INDEX_DIMENSION);
    }
    for (const [index, value] of props.indexBounds.entries()) {
      validateFiniteNumber(id, `indexBounds[${index}]`, value);
    }
    const [minX, minY, maxX, maxY] = props.indexBounds;
    validateRequirement(
      id,
      props.indexBounds.length === 4 &&
        props.indexBounds.every(Number.isFinite) &&
        minX <= maxX &&
        minY <= maxY,
      'indexBounds must be finite and ordered'
    );
    const chunked = isGraphVectorView(props.positions);
    const positionChunks = getGraphViewChunks(props.positions);
    const weightChunks = props.weights && getGraphViewChunks(props.weights);
    const maskChunks = props.mask && getGraphViewChunks(props.mask);
    const validationIdentity = {id, contributor: OPERATION};
    for (const [chunkIndex, positions] of positionChunks.entries()) {
      validateSinglePackedView(
        positions,
        ['float32x2'],
        validationIdentity,
        chunked ? `positions[${chunkIndex}]` : 'positions'
      );
      if (chunked) {
        validateCapacity(
          id,
          `positions[${chunkIndex}].length`,
          positions.length,
          0,
          DENSITY_MAXIMUM_SORT_ROW_COUNT
        );
      }
    }
    validateCapacity(
      id,
      'positions length',
      props.positions.length,
      1,
      chunked ? GPU_KERNEL_DENSITY_MAXIMUM_POINT_COUNT : DENSITY_MAXIMUM_SORT_ROW_COUNT
    );
    const pointCount = props.positions.length;
    if (props.weights) {
      validateRequirement(
        id,
        props.weights.length === pointCount,
        'weights length must equal positions length'
      );
      validateGraphViewTopology(id, 'weights', props.positions, props.weights);
    }
    validateGraphViewTopology(id, 'mask', props.positions, props.mask);
    for (const [chunkIndex, weights] of (weightChunks ?? []).entries()) {
      validateSinglePackedView(
        weights,
        ['float32'],
        validationIdentity,
        chunked ? `weights[${chunkIndex}]` : 'weights'
      );
    }
    for (const [chunkIndex, mask] of (maskChunks ?? []).entries()) {
      validateSinglePackedView(
        mask,
        ['uint32'],
        validationIdentity,
        chunked ? `mask[${chunkIndex}]` : 'mask'
      );
    }
    const chunks: AdaptiveDensityChunk[] = [];
    let firstRow = 0;
    for (const [chunkIndex, positions] of positionChunks.entries()) {
      if (positions.length > 0) {
        chunks.push({
          chunkIndex,
          firstRow,
          positions,
          weights: weightChunks?.[chunkIndex],
          mask: maskChunks?.[chunkIndex]
        });
      }
      firstRow += positions.length;
    }
    validateRequirement(
      id,
      firstRow === pointCount,
      'positions length must equal the sum of its ordered chunk lengths'
    );
    this.chunks = chunks;
    const multipleChunks = chunks.length > 1;
    this.estimatedCommandNodeCount = multipleChunks
      ? getAdaptiveChunkNodeEstimate(chunks.length)
      : undefined;
    if (this.estimatedCommandNodeCount !== undefined) {
      validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    }
    validateSinglePackedView(props.parameters, ['float32'], `${id} parameters`);
    validateRequirement(
      id,
      props.parameters.length >= GPU_ADAPTIVE_BANDWIDTH_KERNEL_DENSITY_PARAMETER_LENGTH,
      `parameters must hold ${GPU_ADAPTIVE_BANDWIDTH_KERNEL_DENSITY_PARAMETER_LENGTH} float32 values`
    );
    validateSinglePackedView(props.output.values, ['float32'], `${id} output.values`);
    validateRequirement(
      id,
      props.output.values.length >= this.cellCount,
      'output.values must hold grid.width * grid.height rows'
    );
    if (props.output.weightSum) {
      validateSinglePackedView(props.output.weightSum, ['float32'], `${id} output.weightSum`);
      validateRequirement(
        id,
        props.output.weightSum.length === 1,
        'output.weightSum must contain exactly one float32 row'
      );
    }
    for (const name of ['pointBandwidths', 'pilotDensities'] as const) {
      const view = props.output[name];
      if (view) {
        validateSinglePackedView(view, ['float32'], `${id} output.${name}`);
        validateRequirement(
          id,
          view.length >= pointCount,
          `output.${name} must hold one row per point`
        );
      }
    }
    validateDensityWritableViews(id, {
      values: props.output.values,
      weightSum: props.output.weightSum,
      pointBandwidths: props.output.pointBandwidths,
      pilotDensities: props.output.pilotDensities
    });
    validateGraphOutputsDisjointFromInputs(
      id,
      [
        props.output.values,
        props.output.weightSum,
        props.output.pointBandwidths,
        props.output.pilotDensities
      ],
      {
        positions: props.positions,
        weights: props.weights,
        mask: props.mask,
        parameters: props.parameters
      }
    );
  }

  /** Returns the index, pilot, bandwidth and gather nodes. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, kernel, normalization, bandwidthFactorLimit, cellCount} = this;
    const {output: callerOutput, grid, indexGridSize, indexBounds} = props;
    const {width, height} = grid;
    validateGraphViewsBelongToGraph(id, graph, [
      props.positions,
      props.weights,
      props.mask,
      props.parameters,
      callerOutput.values,
      callerOutput.weightSum,
      callerOutput.pointBandwidths,
      callerOutput.pilotDensities
    ]);
    if (this.chunks.length > 1) {
      return getChunkedAdaptiveDensityNodes(graph, {
        id,
        chunks: this.chunks,
        parameters: props.parameters,
        output: callerOutput,
        width,
        height,
        indexGridSize,
        indexBounds,
        kernel,
        normalization,
        bandwidthFactorLimit
      });
    }
    const {positions, weights, mask} = this.chunks[0];
    let output = callerOutput;
    validateMaximumCount(
      id,
      'indexGridSize cells',
      indexGridSize[0] * indexGridSize[1],
      getGPUGridIndexMaximumCellCount(graph.device)
    );
    validateDensityViewBindings(
      graph,
      id,
      [
        ['positions', positions],
        ['weights', weights],
        ['mask', mask],
        ['parameters', props.parameters],
        ['output.values', output.values],
        ['output.weightSum', output.weightSum],
        ['output.pointBandwidths', output.pointBandwidths],
        ['output.pilotDensities', output.pilotDensities]
      ],
      {dispatchMetadata: false}
    );
    validateDensityIndexedScratch(graph, id, positions.length, indexGridSize[0] * indexGridSize[1]);
    const staged = stageDensityOutputViews(graph, id, OPERATION, callerOutput, {
      values: cellCount,
      pointBandwidths: positions.length,
      pilotDensities: positions.length
    });
    output = staged.views;
    const pointCount = positions.length;
    const index = createPointNeighborGridIndexNodes<Parameters>(graph, {
      id,
      indexId: `${id}-index`,
      positions,
      gridSize: indexGridSize,
      bounds: indexBounds,
      rowCount: pointCount
    });
    const {cellOffsets, sortedRows: objectIds, gridCount: indexCount} = index;
    const nodes: GPUCommandNode<Parameters>[] = [...index.nodes];
    // The grid index scatters with atomics; the stable sort restores ascending row order in a
    // cell so that float sums do not depend on thread order.
    const cellRowOrder = createGridCellRowOrderNodes(graph, {
      id: `${id}-cell-row-order`,
      operation: OPERATION,
      cellOffsets,
      objectIds,
      indexCount,
      rowCount: pointCount
    });
    nodes.push(...cellRowOrder.nodes);
    const sortedIds = cellRowOrder.sortedRows;

    const pointWeights = createTransientView(graph, `${id}-point-weights`, 'float32', pointCount);
    const pilot =
      output.pilotDensities ?? createTransientView(graph, `${id}-pilot`, 'float32', pointCount);
    const logTerms = createTransientView(graph, `${id}-log-terms`, 'float32', pointCount);
    const bandwidths =
      output.pointBandwidths ??
      createTransientView(graph, `${id}-bandwidths`, 'float32', pointCount);
    const weightSum =
      output.weightSum ?? createTransientView(graph, `${id}-weight-sum`, 'float32', 1);
    const logSum = createTransientView(graph, `${id}-log-sum`, 'float32', 1);
    const domainConstants = getDensityDomainConstantsWGSL(indexBounds);
    const supportFactor = getWGSLFloatLiteral(
      kernel === 'gaussian' ? GPU_KERNEL_DENSITY_GAUSSIAN_TRUNCATION : 1
    );
    const indexBindings: WGSLKernelBinding[] = [
      {name: 'cellOffsets', view: cellOffsets, type: 'u32', access: 'read'},
      {name: 'sortedIds', view: sortedIds, type: 'u32', access: 'read'}
    ];
    const indexDeclarations = `const INDEX_WIDTH: u32 = ${indexGridSize[0]}u;
const INDEX_HEIGHT: u32 = ${indexGridSize[1]}u;
const SUPPORT_FACTOR: f32 = ${supportFactor};
${domainConstants}
${DENSITY_VALUE_WGSL}${ANALYSIS_GRID_COORDINATE_WGSL}${ADAPTIVE_PARAMETER_VALIDITY_WGSL}
${getKernelValueWGSL(kernel)}`;
    const getScan = getDensityNeighborScanWGSL;

    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-point-weights`,
        operation: OPERATION,
        variant: 'point-weights',
        bindings: [
          {name: 'positions', view: positions, type: 'f32', access: 'read'},
          ...(weights
            ? [{name: 'inputWeights', view: weights, type: 'f32', access: 'read'} as const]
            : []),
          ...(mask ? [{name: 'rowMask', view: mask, type: 'u32', access: 'read'} as const] : []),
          {name: 'pointWeights', view: pointWeights, type: 'f32', access: 'read_write'}
        ],
        invocationCount: pointCount,
        declarations: `${domainConstants}
${DENSITY_VALUE_WGSL}${ANALYSIS_GRID_COORDINATE_WGSL}`,
        body: getAdaptivePointWeightsWGSL(Boolean(weights), Boolean(mask))
      }),
      ...new GPUReduction({
        id: `${id}-weight-sum`,
        input: pointWeights,
        output: weightSum,
        operation: 'sum'
      }).getCommandNodes(graph),
      // Pilot: the fixed-bandwidth estimate at every included point, and w ln(pilot) for the
      // geometric mean.
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-pilot`,
        operation: OPERATION,
        variant: `pilot-${kernel}`,
        bindings: [
          {name: 'positions', view: positions, type: 'f32', access: 'read'},
          {name: 'pointWeights', view: pointWeights, type: 'f32', access: 'read'},
          {name: 'params', view: props.parameters, type: 'f32', access: 'read'},
          ...indexBindings,
          {name: 'pilot', view: pilot, type: 'f32', access: 'read_write'},
          {name: 'logTerms', view: logTerms, type: 'f32', access: 'read_write'}
        ],
        invocationCount: pointCount,
        workgroupSize: 64,
        declarations: indexDeclarations,
        body: `let own = pointWeights[pointWeightsOffset + index];
  pilot[pilotOffset + index] = 0.0;
  logTerms[logTermsOffset + index] = 0.0;
  let bandwidth = params[paramsOffset + 4u];
  if (!(own > 0.0) || !validAdaptiveParameters(bandwidth, ${ADAPTIVE_SENSITIVITY_WGSL})) {
    return;
  }
  let center = vec2f(positions[positionsOffset + 2u * index], positions[positionsOffset + 2u * index + 1u]);
  let radius = SUPPORT_FACTOR * bandwidth;
  let supportSquared = radius * radius;
  var total = 0.0;
  ${getScan(getAdaptivePilotContributionWGSL('sample'))}
  pilot[pilotOffset + index] = total;
  logTerms[logTermsOffset + index] = select(0.0, own * log(total), total > 0.0);`
      }),
      ...new GPUReduction({
        id: `${id}-log-sum`,
        input: logTerms,
        output: logSum,
        operation: 'sum'
      }).getCommandNodes(graph),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-point-bandwidths`,
        operation: OPERATION,
        variant: 'point-bandwidths',
        bindings: [
          {name: 'pointWeights', view: pointWeights, type: 'f32', access: 'read'},
          {name: 'pilot', view: pilot, type: 'f32', access: 'read'},
          {name: 'logSum', view: logSum, type: 'f32', access: 'read'},
          {name: 'weightSum', view: weightSum, type: 'f32', access: 'read'},
          {name: 'params', view: props.parameters, type: 'f32', access: 'read'},
          {name: 'bandwidths', view: bandwidths, type: 'f32', access: 'read_write'}
        ],
        invocationCount: pointCount,
        workgroupSize: 64,
        declarations: `const FACTOR_LIMIT: f32 = ${getWGSLFloatLiteral(bandwidthFactorLimit)};`,
        body: ADAPTIVE_POINT_BANDWIDTH_WGSL
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-gather`,
        operation: OPERATION,
        variant: `gather-${kernel}-${normalization}`,
        bindings: [
          {name: 'positions', view: positions, type: 'f32', access: 'read'},
          {name: 'pointWeights', view: pointWeights, type: 'f32', access: 'read'},
          {name: 'bandwidths', view: bandwidths, type: 'f32', access: 'read'},
          {name: 'params', view: props.parameters, type: 'f32', access: 'read'},
          ...indexBindings,
          ...(normalization === 'probability'
            ? [{name: 'weightSum', view: weightSum, type: 'f32', access: 'read'} as const]
            : []),
          {name: 'valuesOut', view: output.values, type: 'f32', access: 'read_write'}
        ],
        invocationCount: cellCount,
        workgroupSize: 64,
        declarations: `const WIDTH: u32 = ${width}u;
const HEIGHT: u32 = ${height}u;
const FACTOR_LIMIT: f32 = ${getWGSLFloatLiteral(bandwidthFactorLimit)};
${indexDeclarations}`,
        body: `${getAdaptiveRasterFrameWGSL(false)}
  var total = 0.0;
  if (valid) {
    ${getScan(getAdaptiveRasterContributionWGSL('sample'))}
  }
  ${getAdaptiveRasterResultWGSL(normalization === 'probability')}`
      })
    );
    return [...nodes, ...staged.publishNodes];
  }
}
