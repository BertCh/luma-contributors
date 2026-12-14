// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureContributorProps} from '../../analysis-core/kernels/construction-snapshot';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView,
  GPUGraphVectorView as GraphVectorView
} from '@luma.gl/graph/api';
import {GPUSort} from '@luma.gl/graph/gpu-primitives';
import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  validateCapacity,
  validateMaximumCount,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPU_COMPOSITE_SCORE_COLUMN_STATISTICS_STRIDE,
  GPU_COMPOSITE_SCORE_JACOBI_MAXIMUM_SWEEPS,
  GPU_COMPOSITE_SCORE_JACOBI_TOLERANCE,
  GPU_COMPOSITE_SCORE_LOADING_TIE_TOLERANCE,
  GPU_COMPOSITE_SCORE_MAXIMUM_INDICATOR_COUNT,
  GPU_COMPOSITE_SCORE_PARAMETER_LENGTH,
  GPU_COMPOSITE_SCORE_POLISH_STEPS,
  GPU_COMPOSITE_SCORE_PRINCIPAL_COMPONENT_SUMMARY_LENGTH,
  GPU_COMPOSITE_SCORE_ZERO_SUM_TOLERANCE
} from './composite-score-parameters';
import {
  FIXED_POINT_WGSL,
  getFixedPointHeadroomBits
} from '../../analysis-core/kernels/fixed-point-accumulator';
import {FINITE_MEAN_WGSL} from '../key-join/finite-mean-wgsl';
import {FLOAT32_SCALE_DOWN_WGSL} from '../column-classification/float32-scale-down-wgsl';
import {getSymmetricEigenWGSL} from '../../analysis-core/kernels/symmetric-eigen-wgsl';
import {
  DECODE_ORDERED_KEY_WGSL,
  GET_NAN_WGSL,
  GET_ORDERED_KEY_WGSL,
  IS_FINITE_BITS_WGSL,
  IS_FINITE_VALUE_WGSL,
  IS_NAN_BITS_WGSL
} from '../../analysis-core/kernels/wgsl-common';

import {
  validateGraphChunkBindingRanges,
  validateDisjointWritableViews
} from '../../analysis-core/kernels/graph-chunk-dispatch';

/** Flat indicator/rank addressing uses uint32. */
const MAXIMUM_ELEMENT_COUNT = 0xffffffff;
/** Published rank sorts accept at most 2^31 rows. */
const MAXIMUM_RANK_ROW_COUNT = 0x80000000;

const OPERATION = 'GPUCompositeScore';
/** Rows summed in fixed order by one thread of a tile pass. */
const TILE_ROWS = 256;
/** Lanes of the cooperative workgroup that reduces the per-tile partials in a fixed order. */
const REDUCTION_LANES = 256;

/** Caller-owned outputs of {@link GPUCompositeScore}. */
export type GPUCompositeScoreOutput = {
  /** Composite score per row; NaN for excluded rows. */
  score: GraphDataView<'float32'>;
  /**
   * Optional direction-adjusted scaled indicators, row-major `row * indicatorCount + column`;
   * NaN for excluded rows. In `'principal-component'` mode they are direction-adjusted z-scores.
   */
  scaled?: GraphDataView<'float32'>;
  /**
   * Optional per-indicator `[minimum, maximum, mean, standardDeviation]` (population standard deviation) over the
   * included rows, `indicatorCount * 4` values. NaN when no row is included.
   */
  columnStatistics?: GraphDataView<'float32'>;
  /**
   * Optional first-principal-component loadings, one per indicator, on direction-adjusted
   * z-scores. Needs `enablePrincipalComponent`.
   */
  loadings?: GraphDataView<'float32'>;
  /**
   * Optional `[eigenvalue, explainedVarianceRatio, residual]`, see
   * `GPU_COMPOSITE_SCORE_PRINCIPAL_COMPONENT_SUMMARY`. Needs `enablePrincipalComponent`.
   */
  principalComponentSummary?: GraphDataView<'float32'>;
};

/**
 * Properties for {@link GPUCompositeScore}.
 *
 * Per-frame (no rebuild or recompile): the contents of `indicators`, `mask` and `parameters`
 * (scaler, aggregation, weights, directions, epsilon). Compile-time: the row count,
 * `indicatorCount`, `enableRank`, `enablePrincipalComponent`, and which optional views are present.
 */
export type GPUCompositeScoreProps = {
  /** Prefix for generated node and transient IDs. Defaults to `'composite-score'`. */
  id?: string;
  /** Packed float32 indicators, row-major `row * indicatorCount + column`. */
  indicators: GraphDataView<'float32'>;
  /** Number of indicators (columns), 1 to 16. Compile-time. */
  indicatorCount: number;
  /** Optional packed `uint32` row mask; zero excludes the row. */
  mask?: GraphDataView<'uint32'>;
  /**
   * Per-frame parameters: float32 view of at least `GPU_COMPOSITE_SCORE_PARAMETER_LENGTH` elements
   * written with `getGPUCompositeScoreParameterValues`.
   */
  parameters: GraphDataView<'float32'>;
  /**
   * Compiles the per-column sorts behind the `'rank'` scaler. Without it, a frame that selects the
   * rank scaler writes NaN scores. Default false.
   */
  enableRank?: boolean;
  /**
   * Compiles the correlation matrix and the eigenvector solve (closed form for two indicators,
   * cyclic Jacobi rotations for more) behind the `'principal-component'`
   * aggregation and the `loadings` output. Without it, that aggregation writes NaN scores.
   * Default false.
   */
  enablePrincipalComponent?: boolean;
  /** Caller-owned outputs. */
  output: GPUCompositeScoreOutput;
};

/**
 * Builds a composite indicator score per row from several indicator columns, as in CARTO's
 * composite-indicator procedures and ArcGIS index builders: per-column scaling (min-max, z-score
 * or percentile rank), per-indicator direction ("higher is worse"), and a weighted sum, weighted
 * geometric mean, or first-principal-component projection. Weights, directions, scaler and
 * aggregation live in the parameter view, so weight sliders recolor every row without a rebuild.
 *
 * A row is included when its mask is non-zero and every indicator is finite; excluded rows write
 * NaN and do not contribute to the column statistics.
 *
 * Scalers (direction `-1` flips them: `1 - s` for min-max and rank, `-s` for z-scores):
 * - `'min-max'`: `(x - min) / (max - min)`, or 0 for a constant column (as scikit-learn).
 * - `'z-score'`: `(x - mean) / std` with the population standard deviation, or 0 for a constant
 *   column.
 * - `'rank'`: percentile rank `r / (n - 1)` where `r` is the zero-based rank averaged over ties
 *   (0.5 when `n = 1`). Ranks come from one stable radix sort per column of order-preserving u32
 *   keys and a binary search for each tie run, so they are exact.
 *
 * Aggregations:
 * - `'weighted-sum'`: `sum(w * s) / sum(|w|)`; NaN when every weight is 0.
 * - `'weighted-geometric-mean'`: `exp(sum(w * ln(s + epsilon)) / sum(w))` over `max(w, 0)`; NaN when
 *   `s + epsilon <= 0` for a positively weighted indicator (use min-max or rank scaling) or when no
 *   weight is positive.
 * - `'principal-component'`: `sum(v * s)` where `s` are direction-adjusted z-scores and `v` is the
 *   first eigenvector of their correlation matrix (weights and the scaler are ignored). For two
 *   non-constant indicators `v` is the closed form: `(1, 1) / sqrt(2)` with eigenvalue `1 + r`
 *   when the correlation `r` is zero or positive, `(1, -1) / sqrt(2)` with `1 - r` when it is
 *   negative (at `r = 0` the two eigenvalues tie and `(1, 1)` is taken). Otherwise `v` is the
 *   last eigenvector of a cyclic Jacobi decomposition (the shared
 *   `analysis-core/kernels/symmetric-eigen-wgsl.ts`, at most 24 sweeps, off-diagonal tolerance
 *   1e-7), which separates eigenvalues that are close; when the largest eigenvalue is repeated,
 *   any unit vector of its eigenspace is a first component and the one returned is fixed by
 *   the rotation order. `v` is signed so that its sum is positive; when the sum is zero (within
 *   1e-5 of the sum of magnitudes), the first loading that ties the largest magnitude (within
 *   1e-4) is positive. `principalComponentSummary` reports the residual `|C v - lambda v|`.
 *   Constant columns get zero correlations and zero loadings (all loadings are zero when every
 *   column is constant); the explained-variance ratio divides by the number of non-constant
 *   columns.
 *
 * Determinism: no atomics at all. Column min and max (order-preserving u32 keys, exact) and the
 * valid-row count are per-tile reductions merged in tile order. Means and centered (co)variances are
 * fixed-order sums around a stable reference. After the extrema pass, means are summed around
 * a close same-sign endpoint (zero for wide/sparse columns), retaining a separate mean offset
 * for moments and scoring even when the public mean rounds. Centered totals use 96-bit integers. One thread
 * per (256-row tile, column) sums in row order, then one 256-lane workgroup per column merges
 * tiles (strided, then a fixed binary tree). The covariance is symmetric, so only the upper triangle
 * of (column, column) pairs is accumulated and mirrored when merging.
 * The eigen decomposition runs in a single thread. Results are bitwise reproducible on one adapter.
 */
export class GPUCompositeScore implements GPUCommandNodeProducer {
  /** Prefix for every node and transient ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: GPUCompositeScoreProps;
  /** Row count, `indicators.length / indicatorCount`. */
  readonly rowCount: number;

  constructor(inputProps: GPUCompositeScoreProps) {
    const {id, props} = captureContributorProps(inputProps, 'composite-score', {
      indicators: true,
      indicatorCount: true,
      mask: true,
      parameters: true,
      enableRank: true,
      enablePrincipalComponent: true,
      output: {
        score: true,
        scaled: true,
        columnStatistics: true,
        loadings: true,
        principalComponentSummary: true
      }
    });
    this.id = id;
    this.props = props;
    const {indicatorCount, output} = props;
    validateCapacity(
      id,
      'indicatorCount',
      indicatorCount,
      1,
      GPU_COMPOSITE_SCORE_MAXIMUM_INDICATOR_COUNT
    );
    validateSinglePackedView(props.indicators, ['float32'], `${id} indicators`);
    if (props.indicators.length % indicatorCount !== 0) {
      throw new Error(`${id} indicators length must be a multiple of indicatorCount`);
    }
    this.rowCount = props.indicators.length / indicatorCount;
    validateMaximumCount(id, 'indicators length', props.indicators.length, MAXIMUM_ELEMENT_COUNT);
    if (props.enableRank)
      validateMaximumCount(
        id,
        'values rows with enableRank',
        this.rowCount,
        MAXIMUM_RANK_ROW_COUNT
      );
    if (this.rowCount < 1) {
      throw new Error(`${id} needs at least one row`);
    }
    if (props.mask) {
      validateSinglePackedView(props.mask, ['uint32'], `${id} mask`);
      if (props.mask.length !== this.rowCount) {
        throw new Error(`${id} mask length must equal the row count`);
      }
    }
    validateSinglePackedView(props.parameters, ['float32'], `${id} parameters`);
    if (props.parameters.length < GPU_COMPOSITE_SCORE_PARAMETER_LENGTH) {
      throw new Error(
        `${id} parameters must hold ${GPU_COMPOSITE_SCORE_PARAMETER_LENGTH} float32 values`
      );
    }
    const lengths: [keyof GPUCompositeScoreOutput, number][] = [
      ['score', this.rowCount],
      ['scaled', this.rowCount * indicatorCount],
      ['columnStatistics', indicatorCount * GPU_COMPOSITE_SCORE_COLUMN_STATISTICS_STRIDE],
      ['loadings', indicatorCount],
      ['principalComponentSummary', GPU_COMPOSITE_SCORE_PRINCIPAL_COMPONENT_SUMMARY_LENGTH]
    ];
    for (const [name, length] of lengths) {
      const view = output[name];
      if (!view) {
        if (name === 'score') {
          throw new Error(`${id} output.score is required`);
        }
        continue;
      }
      validateSinglePackedView(view, ['float32'], `${id} output.${name}`);
      if (view.length < length) {
        throw new Error(`${id} output.${name} must hold at least ${length} values`);
      }
    }
    if ((output.loadings || output.principalComponentSummary) && !props.enablePrincipalComponent) {
      throw new Error(`${id} principal-component outputs need enablePrincipalComponent`);
    }
    {
      const writableOutputs: Readonly<Record<string, GraphDataView | GraphVectorView | undefined>> =
        output;
      const publicationPasses: readonly (readonly (
        | GraphDataView
        | GraphVectorView
        | undefined
      )[])[] = [
        [output.loadings, output.principalComponentSummary],
        [output.columnStatistics, output.loadings, output.score, output.scaled]
      ];
      validateDisjointWritableViews(id, writableOutputs, {separateDispatches: true});
      for (const fields of publicationPasses) {
        validateDisjointWritableViews(
          id,
          Object.fromEntries(
            fields.map((view, index) => [
              Object.entries(writableOutputs).find(([, candidate]) => candidate === view)?.[0] ??
                String(index),
              view
            ])
          )
        );
      }
    }
    validateGraphOutputsDisjointFromInputs(
      id,
      lengths.map(([name]) => output[name]),
      [props.indicators, props.mask, props.parameters]
    );
  }

  /**
   * Returns validate, mean, moment, optional principal-component, optional per-column rank, and
   * score nodes in order.
   */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {props, id, rowCount} = this;
    const {output, indicatorCount, parameters, indicators} = props;
    validateGraphChunkBindingRanges(graph, id, {
      indicators,
      mask: props.mask,
      parameters,
      ...output
    });
    const enableRank = Boolean(props.enableRank);
    const enablePrincipalComponent = Boolean(props.enablePrincipalComponent);
    const tileCount = Math.ceil(rowCount / TILE_ROWS);
    // Full correlation matrix for the principal component, otherwise only the variances.
    const momentCount = enablePrincipalComponent ? indicatorCount * indicatorCount : indicatorCount;
    const maximumPairCount = enablePrincipalComponent
      ? (indicatorCount * (indicatorCount + 1)) / 2
      : indicatorCount;
    for (const [name, length] of Object.entries({
      rowValid: rowCount + 2 * indicatorCount,
      tileSums: tileCount * indicatorCount * 3,
      tileCounts: tileCount,
      tileMoments: tileCount * maximumPairCount,
      moments: momentCount,
      columnStatistics: indicatorCount * GPU_COMPOSITE_SCORE_COLUMN_STATISTICS_STRIDE,
      loadings: enablePrincipalComponent ? indicatorCount : 0,
      principalComponentSummary: enablePrincipalComponent
        ? GPU_COMPOSITE_SCORE_PRINCIPAL_COMPONENT_SUMMARY_LENGTH
        : 0,
      ranks: enableRank ? rowCount * indicatorCount : 0,
      sortRows: enableRank ? rowCount : 0,
      scalars: 1
    })) {
      if (length > 0) {
        validateGPUStorageBindingByteLength(
          graph.device,
          id,
          `${name} scratch`,
          length * 4,
          'reduce rows or indicatorCount'
        );
        validateMaximumCount(
          id,
          `${name} scratch byteLength`,
          length * 4,
          graph.device.limits.maxBufferSize
        );
      }
    }
    const transient = <Format extends 'uint32' | 'float32'>(
      name: string,
      format: Format,
      length: number
    ) => createTransientView(graph, `${id}-${name}`, format, Math.max(length, 1));
    // Keep reference/mean-offset words after row validity, sharing its existing score binding.
    // The fully enabled score kernel already uses all eight storage bindings.
    const rowValid = transient('row-valid', 'uint32', rowCount + 2 * indicatorCount);
    const validCount = transient('valid-count', 'uint32', 1);
    const tileSums = transient('tile-sums', 'float32', tileCount * indicatorCount * 3);
    const tileCenteredSums = new GraphDataView(tileSums.buffer, {
      format: 'uint32',
      length: tileSums.length,
      byteOffset: 0,
      byteStride: 4,
      rowByteLength: 4
    });
    // Per (tile, column) ordered-key extremes and per tile valid-row count, merged by 'means'.
    const tileMinKeys = transient('tile-min-keys', 'uint32', tileCount * indicatorCount);
    const tileMaxKeys = transient('tile-max-keys', 'uint32', tileCount * indicatorCount);
    const tileCounts = transient('tile-counts', 'uint32', tileCount);
    // The covariance matrix is symmetric: one partial per unordered pair (i <= j).
    const pairCount = enablePrincipalComponent
      ? (indicatorCount * (indicatorCount + 1)) / 2
      : indicatorCount;
    const tileMoments = transient('tile-moments', 'float32', tileCount * pairCount);
    const moments = transient('moments', 'float32', momentCount);
    const statistics =
      output.columnStatistics ??
      transient(
        'column-statistics',
        'float32',
        indicatorCount * GPU_COMPOSITE_SCORE_COLUMN_STATISTICS_STRIDE
      );
    const loadings = enablePrincipalComponent
      ? (output.loadings ?? transient('loadings', 'float32', indicatorCount))
      : undefined;
    const ranks = enableRank ? transient('ranks', 'float32', rowCount * indicatorCount) : undefined;

    const read = (name: string, view: GraphDataView, type: 'u32' | 'f32'): WGSLKernelBinding => ({
      name,
      view,
      type,
      access: 'read'
    });
    const write = (
      name: string,
      view: GraphDataView,
      type: 'u32' | 'f32' | 'atomic<u32>'
    ): WGSLKernelBinding => ({name, view, type, access: 'read_write'});
    const declarations = `const COLUMN_COUNT: u32 = ${indicatorCount}u;
const ROW_COUNT: u32 = ${rowCount}u;
const TILE_ROWS: u32 = ${TILE_ROWS}u;
const TILE_COUNT: u32 = ${tileCount}u;
const MOMENT_COUNT: u32 = ${momentCount}u;
const PAIR_COUNT: u32 = ${pairCount}u;
const FULL_MOMENTS: bool = ${enablePrincipalComponent};
const MAXIMUM_COLUMNS: u32 = ${GPU_COMPOSITE_SCORE_MAXIMUM_INDICATOR_COUNT}u;
${COMPOSITE_SCORE_WGSL}`;
    const nodes: GPUCommandNode<Parameters>[] = [];

    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-validate`,
        operation: OPERATION,
        variant: 'validate',
        bindings: [
          read('indicators', indicators, 'f32'),
          ...(props.mask ? [read('rowMask', props.mask, 'u32')] : []),
          write('rowValid', rowValid, 'u32')
        ],
        invocationCount: rowCount,
        declarations,
        body: `var isValid = true;
  ${props.mask ? 'isValid = rowMask[rowMaskOffset + index] != 0u;' : ''}
  let base = indicatorsOffset + index * COLUMN_COUNT;
  for (var column = 0u; column < COLUMN_COUNT; column++) {
    if (!isFiniteBits(indicators[base + column])) {
      isValid = false;
    }
  }
  rowValid[rowValidOffset + index] = select(0u, 1u, isValid);`
      })
    );

    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-tile-sums`,
        operation: OPERATION,
        variant: 'tile-sums',
        bindings: [
          read('indicators', indicators, 'f32'),
          read('rowValid', rowValid, 'u32'),
          write('tileSums', tileSums, 'f32'),
          write('tileMinKeys', tileMinKeys, 'u32'),
          write('tileMaxKeys', tileMaxKeys, 'u32'),
          write('tileCounts', tileCounts, 'u32')
        ],
        invocationCount: tileCount * indicatorCount,
        declarations,
        body: `let tile = index / COLUMN_COUNT;
  let column = index % COLUMN_COUNT;
  let firstRow = tile * TILE_ROWS;
  let endRow = min(firstRow + TILE_ROWS, ROW_COUNT);
  var sum = 0.0;
  var count = 0u;
  var minimumKey = 0xffffffffu;
  var maximumKey = 0u;
  for (var row = firstRow; row < endRow; row++) {
    if (rowValid[rowValidOffset + row] != 0u) {
      let value = indicators[indicatorsOffset + row * COLUMN_COUNT + column];
      sum = sum + value;
      count = count + 1u;
      let key = getOrderedKey(value);
      minimumKey = min(minimumKey, key);
      maximumKey = max(maximumKey, key);
    }
  }
  tileSums[tileSumsOffset + index] = sum;
  tileMinKeys[tileMinKeysOffset + index] = minimumKey;
  tileMaxKeys[tileMaxKeysOffset + index] = maximumKey;
  if (column == 0u) {
    tileCounts[tileCountsOffset + tile] = count;
  }`
      })
    );

    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-means`,
        operation: OPERATION,
        variant: 'means',
        bindings: [
          read('tileSums', tileSums, 'f32'),
          read('tileMinKeys', tileMinKeys, 'u32'),
          read('tileMaxKeys', tileMaxKeys, 'u32'),
          read('tileCounts', tileCounts, 'u32'),
          write('validCount', validCount, 'u32'),
          write('rowValid', rowValid, 'u32'),
          write('statistics', statistics, 'f32')
        ],
        invocationCount: indicatorCount * REDUCTION_LANES,
        workgroupSize: REDUCTION_LANES,
        guardIndex: false,
        declarations: `${declarations}
var<workgroup> laneCounts: array<u32, ${REDUCTION_LANES}>;
var<workgroup> laneSums: array<f32, ${REDUCTION_LANES}>;
var<workgroup> laneMinimumKeys: array<u32, ${REDUCTION_LANES}>;
var<workgroup> laneMaximumKeys: array<u32, ${REDUCTION_LANES}>;`,
        // One workgroup per column: lane l folds tiles l, l + 256, ... in order, then a fixed
        // binary tree combines the lane partials, so the result is run-to-run reproducible.
        body: `let column = workgroupIndex;
  let lane = localInvocationIndex;
  var count = 0u;
  var sum = 0.0;
  var minimumKey = 0xffffffffu;
  var maximumKey = 0u;
  for (var tile = lane; tile < TILE_COUNT; tile += ${REDUCTION_LANES}u) {
    count = count + tileCounts[tileCountsOffset + tile];
    sum = sum + tileSums[tileSumsOffset + tile * COLUMN_COUNT + column];
    minimumKey = min(minimumKey, tileMinKeys[tileMinKeysOffset + tile * COLUMN_COUNT + column]);
    maximumKey = max(maximumKey, tileMaxKeys[tileMaxKeysOffset + tile * COLUMN_COUNT + column]);
  }
  laneCounts[lane] = count;
  laneSums[lane] = sum;
  laneMinimumKeys[lane] = minimumKey;
  laneMaximumKeys[lane] = maximumKey;
  workgroupBarrier();
  for (var stride = ${REDUCTION_LANES / 2}u; stride > 0u; stride = stride >> 1u) {
    if (lane < stride) {
      laneCounts[lane] = laneCounts[lane] + laneCounts[lane + stride];
      laneSums[lane] = laneSums[lane] + laneSums[lane + stride];
      laneMinimumKeys[lane] = min(laneMinimumKeys[lane], laneMinimumKeys[lane + stride]);
      laneMaximumKeys[lane] = max(laneMaximumKeys[lane], laneMaximumKeys[lane + stride]);
    }
    workgroupBarrier();
  }
  if (lane == 0u) {
    let totalCount = laneCounts[0];
    if (column == 0u) {
      validCount[validCountOffset] = totalCount;
    }
    let nan = getNaN();
    let hasRows = totalCount != 0u;
    let base = statisticsOffset + column * 4u;
    let minimum = decodeOrderedKey(laneMinimumKeys[0]);
    let maximum = decodeOrderedKey(laneMaximumKeys[0]);
    // The float32 running sum drifts at large offsets (256 copies of 1e7 average to 9999980), so
    // the mean is held inside [minimum, maximum]: a constant column gets its value exactly and
    // therefore a zero deviation and zero standardized scores.
    let mean = select(clamp(laneSums[0] / f32(max(totalCount, 1u)), minimum, maximum), minimum, minimum == maximum);
    statistics[base] = select(nan, minimum, hasRows);
    statistics[base + 1u] = select(nan, maximum, hasRows);
    statistics[base + 2u] = select(nan, mean, hasRows);
    // A close same-sign column uses an endpoint so subtraction preserves small differences.
    // A wide or sparse column uses zero, avoiding many large artificial offset terms.
    var reference = 0.0;
    if (minimum > 0.0 && minimum >= maximum * 0.5) { reference = minimum; }
    if (maximum < 0.0 && maximum <= minimum * 0.5) { reference = maximum; }
    if (minimum == maximum) { reference = minimum; }
    rowValid[rowValidOffset + ROW_COUNT + 2u * column] = bitcast<u32>(reference);
    rowValid[rowValidOffset + ROW_COUNT + 2u * column + 1u] = 0u;
  }`
      })
    );

    // Reuse the raw tile sum allocation for 96-bit centered integer totals. This avoids
    // reassociation-sensitive compensated arithmetic and preserves sparse totals too.
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-tile-centered-sums`,
        operation: OPERATION,
        variant: 'tile-centered-sums',
        bindings: [
          read('indicators', indicators, 'f32'),
          read('rowValid', rowValid, 'u32'),
          read('statistics', statistics, 'f32'),
          write('tileSums', tileCenteredSums, 'u32')
        ],
        invocationCount: tileCount * indicatorCount,
        declarations: `${declarations}
${FIXED_POINT_WGSL}`,
        body: `let tile = index / COLUMN_COUNT;
  let column = index % COLUMN_COUNT;
  let base = statisticsOffset + column * 4u;
  let reference = bitcast<f32>(rowValid[rowValidOffset + ROW_COUNT + 2u * column]);
  let exponent = max(getFixedPointExponentBits(statistics[base]), getFixedPointExponentBits(statistics[base + 1u]));
  let unitExponent = getFixedPointUnitExponent(exponent, ${getFixedPointHeadroomBits(rowCount)}u);
  let firstRow = tile * TILE_ROWS;
  let endRow = min(firstRow + TILE_ROWS, ROW_COUNT);
  var sum = vec3<u32>(0u);
  for (var row = firstRow; row < endRow; row++) {
    if (rowValid[rowValidOffset + row] != 0u) {
      let difference = indicators[indicatorsOffset + row * COLUMN_COUNT + column] - reference;
      sum = addFixedPoint(sum, quantizeFixedPoint(difference, unitExponent));
    }
  }
  tileSums[tileSumsOffset + 3u * index] = sum.x;
  tileSums[tileSumsOffset + 3u * index + 1u] = sum.y;
  tileSums[tileSumsOffset + 3u * index + 2u] = sum.z;`
      })
    );
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-centered-means`,
        operation: OPERATION,
        variant: 'centered-means',
        bindings: [
          read('tileSums', tileCenteredSums, 'u32'),
          read('validCount', validCount, 'u32'),
          write('statistics', statistics, 'f32'),
          write('rowValid', rowValid, 'u32')
        ],
        invocationCount: indicatorCount * REDUCTION_LANES,
        workgroupSize: REDUCTION_LANES,
        guardIndex: false,
        declarations: `${declarations}
${FIXED_POINT_WGSL}
${FINITE_MEAN_WGSL}
var<workgroup> laneSums: array<vec3<u32>, ${REDUCTION_LANES}>;`,
        body: `let column = workgroupIndex;
  let lane = localInvocationIndex;
  var sum = vec3<u32>(0u);
  for (var tile = lane; tile < TILE_COUNT; tile += ${REDUCTION_LANES}u) {
    let base = tileSumsOffset + 3u * (tile * COLUMN_COUNT + column);
    sum = addFixedPoint(sum, vec3<u32>(tileSums[base], tileSums[base + 1u], tileSums[base + 2u]));
  }
  laneSums[lane] = sum;
  workgroupBarrier();
  for (var stride = ${REDUCTION_LANES / 2}u; stride > 0u; stride = stride >> 1u) {
    if (lane < stride) { laneSums[lane] = addFixedPoint(laneSums[lane], laneSums[lane + stride]); }
    workgroupBarrier();
  }
  if (lane == 0u) {
    let count = validCount[validCountOffset];
    let base = statisticsOffset + column * 4u;
    let minimum = statistics[base];
    let maximum = statistics[base + 1u];
    let exponent = max(getFixedPointExponentBits(minimum), getFixedPointExponentBits(maximum));
    let unitExponent = getFixedPointUnitExponent(exponent, ${getFixedPointHeadroomBits(rowCount)}u);
    let reference = bitcast<f32>(rowValid[rowValidOffset + ROW_COUNT + 2u * column]);
    let meanOffset = getFiniteFixedPointMean(laneSums[0], unitExponent, count);
    rowValid[rowValidOffset + ROW_COUNT + 2u * column + 1u] = bitcast<u32>(meanOffset);
    statistics[base + 2u] = select(getNaN(), clamp(reference + meanOffset, minimum, maximum), count != 0u);
  }`
      })
    );

    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-tile-moments`,
        operation: OPERATION,
        variant: enablePrincipalComponent ? 'tile-covariance' : 'tile-variance',
        bindings: [
          read('indicators', indicators, 'f32'),
          read('rowValid', rowValid, 'u32'),
          write('tileMoments', tileMoments, 'f32')
        ],
        invocationCount: tileCount * pairCount,
        declarations: `${declarations}
${CENTERED_DEVIATION_WGSL}`,
        body: `let tile = index / PAIR_COUNT;
  let pair = index % PAIR_COUNT;
  var left = pair;
  var right = pair;
  if (FULL_MOMENTS) {
    // Unrank the upper-triangle pair index into (left <= right).
    left = 0u;
    var remaining = pair;
    while (remaining >= COLUMN_COUNT - left) {
      remaining = remaining - (COLUMN_COUNT - left);
      left = left + 1u;
    }
    right = left + remaining;
  }
  let leftMean = bitcast<f32>(rowValid[rowValidOffset + ROW_COUNT + 2u * left + 1u]);
  let rightMean = bitcast<f32>(rowValid[rowValidOffset + ROW_COUNT + 2u * right + 1u]);
  let leftReference = bitcast<f32>(rowValid[rowValidOffset + ROW_COUNT + 2u * left]);
  let rightReference = bitcast<f32>(rowValid[rowValidOffset + ROW_COUNT + 2u * right]);
  let firstRow = tile * TILE_ROWS;
  let endRow = min(firstRow + TILE_ROWS, ROW_COUNT);
  var sum = 0.0;
  for (var row = firstRow; row < endRow; row++) {
    if (rowValid[rowValidOffset + row] != 0u) {
      let base = indicatorsOffset + row * COLUMN_COUNT;
      let leftDeviation = getCompositeDeviation(indicators[base + left], leftReference, leftMean);
      let rightDeviation = getCompositeDeviation(indicators[base + right], rightReference, rightMean);
      sum = sum + leftDeviation * rightDeviation;
    }
  }
  tileMoments[tileMomentsOffset + index] = sum;`
      })
    );

    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-moments`,
        operation: OPERATION,
        variant: 'moments',
        bindings: [
          read('tileMoments', tileMoments, 'f32'),
          read('validCount', validCount, 'u32'),
          write('moments', moments, 'f32'),
          write('statistics', statistics, 'f32')
        ],
        invocationCount: momentCount * REDUCTION_LANES,
        workgroupSize: REDUCTION_LANES,
        guardIndex: false,
        declarations: `${declarations}
var<workgroup> laneSums: array<f32, ${REDUCTION_LANES}>;`,
        // One workgroup per moment index, strided over tiles with a fixed binary tree.
        body: `let momentIndex = workgroupIndex;
  let lane = localInvocationIndex;
  var pair = momentIndex;
  if (FULL_MOMENTS) {
    // Mirror the lower triangle onto the upper one; the products commute, so this is exact.
    let first = momentIndex / COLUMN_COUNT;
    let second = momentIndex % COLUMN_COUNT;
    let low = min(first, second);
    let high = max(first, second);
    pair = low * COLUMN_COUNT - (low * (low - 1u)) / 2u + (high - low);
  }
  var sum = 0.0;
  for (var tile = lane; tile < TILE_COUNT; tile += ${REDUCTION_LANES}u) {
    sum = sum + tileMoments[tileMomentsOffset + tile * PAIR_COUNT + pair];
  }
  laneSums[lane] = sum;
  workgroupBarrier();
  for (var stride = ${REDUCTION_LANES / 2}u; stride > 0u; stride = stride >> 1u) {
    if (lane < stride) {
      laneSums[lane] = laneSums[lane] + laneSums[lane + stride];
    }
    workgroupBarrier();
  }
  if (lane == 0u) {
    let count = validCount[validCountOffset];
    let moment = select(getNaN(), laneSums[0] / f32(max(count, 1u)), count != 0u);
    moments[momentsOffset + momentIndex] = moment;
    var column = momentIndex;
    var isDiagonal = true;
    if (FULL_MOMENTS) {
      column = momentIndex / COLUMN_COUNT;
      isDiagonal = column == momentIndex % COLUMN_COUNT;
    }
    if (isDiagonal) {
      statistics[statisticsOffset + column * 4u + 3u] = select(sqrt(max(moment, 0.0)), moment, isNanBits(moment));
    }
  }`
      })
    );

    if (enablePrincipalComponent && loadings) {
      const summary =
        output.principalComponentSummary ??
        transient(
          'principal-component-summary',
          'float32',
          GPU_COMPOSITE_SCORE_PRINCIPAL_COMPONENT_SUMMARY_LENGTH
        );
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-principal-component`,
          operation: OPERATION,
          variant: 'principal-component',
          bindings: [
            read('moments', moments, 'f32'),
            read('params', parameters, 'f32'),
            write('loadings', loadings, 'f32'),
            write('summary', summary, 'f32')
          ],
          invocationCount: 1,
          declarations: `${declarations}
${IS_FINITE_VALUE_WGSL}
${getSymmetricEigenWGSL(GPU_COMPOSITE_SCORE_MAXIMUM_INDICATOR_COUNT)}
const INVERSE_SQRT_TWO: f32 = 0.70710678118654752;
const JACOBI_MAXIMUM_SWEEPS: u32 = ${GPU_COMPOSITE_SCORE_JACOBI_MAXIMUM_SWEEPS}u;
const JACOBI_TOLERANCE: f32 = ${GPU_COMPOSITE_SCORE_JACOBI_TOLERANCE};
const POLISH_STEPS: u32 = ${GPU_COMPOSITE_SCORE_POLISH_STEPS}u;
const ZERO_SUM_TOLERANCE: f32 = ${GPU_COMPOSITE_SCORE_ZERO_SUM_TOLERANCE};
const LOADING_TIE_TOLERANCE: f32 = ${GPU_COMPOSITE_SCORE_LOADING_TIE_TOLERANCE};`,
          body: PRINCIPAL_COMPONENT_BODY
        })
      );
    }

    if (enableRank && ranks) {
      const sortKeys = transient('sort-keys', 'uint32', rowCount);
      const sortRows = transient('sort-rows', 'uint32', rowCount);
      const sortedKeys = transient('sorted-keys', 'uint32', rowCount);
      const sortedRows = transient('sorted-rows', 'uint32', rowCount);
      // The ranked column index lives in a GPU word, so no kernel source names a column and the
      // pipeline count does not grow with `indicatorCount`.
      const rankColumnState = transient('rank-column', 'uint32', 1);
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-rank-reset`,
          operation: OPERATION,
          variant: 'rank-reset',
          bindings: [write('rankColumnState', rankColumnState, 'u32')],
          invocationCount: 1,
          body: `rankColumnState[rankColumnStateOffset] = 0u;`
        })
      );
      for (let column = 0; column < indicatorCount; column++) {
        nodes.push(
          createWGSLKernelNode<Parameters>(graph, {
            id: `${id}-rank-keys-${column}`,
            operation: OPERATION,
            variant: 'rank-keys',
            bindings: [
              read('indicators', indicators, 'f32'),
              read('rowValid', rowValid, 'u32'),
              write('sortKeys', sortKeys, 'u32'),
              write('sortRows', sortRows, 'u32'),
              read('rankColumnState', rankColumnState, 'u32')
            ],
            invocationCount: rowCount,
            declarations,
            body: `let rankColumn = rankColumnState[rankColumnStateOffset];
  let isValid = rowValid[rowValidOffset + index] != 0u;
  let value = indicators[indicatorsOffset + index * COLUMN_COUNT + rankColumn];
  // Finite keys are below 0xff800000, so excluded rows sort after every included row; -0 ranks as +0.
  sortKeys[sortKeysOffset + index] = select(0xffffffffu, getOrderedKey(select(value, 0.0, value == 0.0)), isValid);
  sortRows[sortRowsOffset + index] = index;`
          })
        );
        nodes.push(
          ...new GPUSort({
            id: `${id}-rank-sort-${column}`,
            keys: sortKeys,
            values: sortRows,
            outputKeys: sortedKeys,
            outputValues: sortedRows,
            keyBits: 32
          }).getCommandNodes(graph)
        );
        nodes.push(
          createWGSLKernelNode<Parameters>(graph, {
            id: `${id}-rank-scatter-${column}`,
            operation: OPERATION,
            variant: 'rank-scatter',
            bindings: [
              read('sortedKeys', sortedKeys, 'u32'),
              read('sortedRows', sortedRows, 'u32'),
              read('validCount', validCount, 'u32'),
              write('ranks', ranks, 'f32'),
              read('rankColumnState', rankColumnState, 'u32')
            ],
            invocationCount: rowCount,
            declarations,
            body: RANK_SCATTER_BODY
          })
        );
        nodes.push(
          createWGSLKernelNode<Parameters>(graph, {
            id: `${id}-rank-advance-${column}`,
            operation: OPERATION,
            variant: 'rank-advance',
            bindings: [write('rankColumnState', rankColumnState, 'u32')],
            invocationCount: 1,
            declarations: `const COLUMN_COUNT: u32 = ${indicatorCount}u;`,
            body: `rankColumnState[rankColumnStateOffset] = (rankColumnState[rankColumnStateOffset] + 1u) % COLUMN_COUNT;`
          })
        );
      }
    }

    const hasScaled = Boolean(output.scaled);
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-score`,
        operation: OPERATION,
        variant: 'score',
        // Retained statistics/loadings may share the packed writable score buffer.
        bindings: [
          read('indicators', indicators, 'f32'),
          read('rowValid', rowValid, 'u32'),
          write('statistics', statistics, 'f32'),
          read('params', parameters, 'f32'),
          ...(ranks ? [read('ranks', ranks, 'f32')] : []),
          ...(loadings ? [write('loadings', loadings, 'f32')] : []),
          ...(output.scaled ? [write('scaledOut', output.scaled, 'f32')] : []),
          write('score', output.score, 'f32')
        ],
        invocationCount: rowCount,
        declarations: `${declarations}
${FLOAT32_SCALE_DOWN_WGSL}
${CENTERED_DEVIATION_WGSL}
${COMPOSITE_MIN_MAX_WGSL}
const HAS_RANK: bool = ${enableRank};
const HAS_PRINCIPAL_COMPONENT: bool = ${enablePrincipalComponent};`,
        body: getScoreBody({hasRanks: enableRank, hasLoadings: Boolean(loadings), hasScaled})
      })
    );
    return nodes;
  }
}

/** Order keys, NaN helpers and finite checks shared by the composite-score kernels. */
const COMPOSITE_SCORE_WGSL = /* wgsl */ `
${GET_NAN_WGSL}

${IS_NAN_BITS_WGSL}

${IS_FINITE_BITS_WGSL}

${GET_ORDERED_KEY_WGSL}

${DECODE_ORDERED_KEY_WGSL}
`;

// Correlation of direction-adjusted z-scores, then its first eigenvector.
const PRINCIPAL_COMPONENT_BODY = /* wgsl */ `let directionBase = paramsOffset + 4u + MAXIMUM_COLUMNS;
  var deviations: array<f32, ${GPU_COMPOSITE_SCORE_MAXIMUM_INDICATOR_COUNT}>;
  var nonConstant = 0.0;
  for (var column = 0u; column < COLUMN_COUNT; column++) {
    let variance = moments[momentsOffset + column * COLUMN_COUNT + column];
    let isUsable = variance > 0.0;
    deviations[column] = select(0.0, sqrt(max(variance, 0.0)), isUsable);
    nonConstant = nonConstant + select(0.0, 1.0, isUsable);
  }
  var correlation: array<f32, ${GPU_COMPOSITE_SCORE_MAXIMUM_INDICATOR_COUNT * GPU_COMPOSITE_SCORE_MAXIMUM_INDICATOR_COUNT}>;
  for (var row = 0u; row < COLUMN_COUNT; row++) {
    for (var column = 0u; column < COLUMN_COUNT; column++) {
      let scale = deviations[row] * deviations[column];
      let sign = select(-1.0, 1.0, params[directionBase + row] >= 0.0) *
        select(-1.0, 1.0, params[directionBase + column] >= 0.0);
      var value = 0.0;
      if (scale > 0.0) {
        value = sign * moments[momentsOffset + row * COLUMN_COUNT + column] / scale;
      }
      correlation[row * COLUMN_COUNT + column] = value;
    }
  }
  // The first eigenvector. A power iteration is not used: it cannot separate two leading
  // eigenvalues that are close (a correlation of -0.01 between two indicators leaves 64 steps
  // from any start between the two eigenvectors), and its start can be an exact eigenvector of
  // the wrong eigenvalue.
  var vector: array<f32, ${GPU_COMPOSITE_SCORE_MAXIMUM_INDICATOR_COUNT}>;
  var product: array<f32, ${GPU_COMPOSITE_SCORE_MAXIMUM_INDICATOR_COUNT}>;
  if (COLUMN_COUNT == 2u && nonConstant == 2.0) {
    // Two indicators: [[1, r], [r, 1]] has the eigenpairs (1 + r, (1, 1) / sqrt(2)) and
    // (1 - r, (1, -1) / sqrt(2)) for every r. With r exactly 0 the two tie and (1, 1) is taken.
    vector[0] = INVERSE_SQRT_TWO;
    vector[1] = select(-INVERSE_SQRT_TWO, INVERSE_SQRT_TWO, correlation[1] >= 0.0);
  } else if (nonConstant > 0.0) {
    // Cyclic Jacobi rotations (the shared symmetric eigen decomposition), which resolve close
    // and repeated eigenvalues. It works on a copy with its own stride and destroys it.
    var working: array<f32, ${GPU_COMPOSITE_SCORE_MAXIMUM_INDICATOR_COUNT * GPU_COMPOSITE_SCORE_MAXIMUM_INDICATOR_COUNT}>;
    var eigenvectors: array<f32, ${GPU_COMPOSITE_SCORE_MAXIMUM_INDICATOR_COUNT * GPU_COMPOSITE_SCORE_MAXIMUM_INDICATOR_COUNT}>;
    for (var row = 0u; row < COLUMN_COUNT; row++) {
      for (var column = 0u; column < COLUMN_COUNT; column++) {
        working[row * MAXIMUM_COLUMNS + column] = correlation[row * COLUMN_COUNT + column];
      }
    }
    let eigen = getSymmetricEigen_${GPU_COMPOSITE_SCORE_MAXIMUM_INDICATOR_COUNT}(
      &working,
      &eigenvectors,
      COLUMN_COUNT,
      JACOBI_MAXIMUM_SWEEPS,
      JACOBI_TOLERANCE
    );
    // Eigenvalues ascend: the last column is the first principal component. A non-finite
    // correlation (no included row) leaves no decomposition and gives NaN loadings.
    for (var column = 0u; column < COLUMN_COUNT; column++) {
      vector[column] = select(
        eigenvectors[column * MAXIMUM_COLUMNS + COLUMN_COUNT - 1u],
        getNaN(),
        eigen.status == 1u
      );
    }
    // A few power steps from the Jacobi vector remove the float32 rounding the rotations leave
    // in the other eigen-directions; they start at the answer, so they need no convergence.
    for (var step = 0u; step < POLISH_STEPS; step++) {
      var norm = 0.0;
      for (var row = 0u; row < COLUMN_COUNT; row++) {
        var sum = 0.0;
        for (var column = 0u; column < COLUMN_COUNT; column++) {
          sum = sum + correlation[row * COLUMN_COUNT + column] * vector[column];
        }
        product[row] = sum;
        norm = norm + sum * sum;
      }
      norm = sqrt(norm);
      if (!(norm > 0.0)) {
        break;
      }
      for (var row = 0u; row < COLUMN_COUNT; row++) {
        vector[row] = product[row] / norm;
      }
    }
  }
  // Sign: the sum of the loadings is positive. When the sum is zero to rounding (always the case
  // for two indicators with a negative correlation), the first loading that ties the largest
  // magnitude is positive, so that rounding does not decide the sign of every score.
  var total = 0.0;
  var absoluteTotal = 0.0;
  var largestMagnitude = 0.0;
  for (var column = 0u; column < COLUMN_COUNT; column++) {
    total = total + vector[column];
    absoluteTotal = absoluteTotal + abs(vector[column]);
    largestMagnitude = max(largestMagnitude, abs(vector[column]));
  }
  var leading = 0u;
  for (var column = 0u; column < COLUMN_COUNT; column++) {
    if (abs(vector[column]) >= largestMagnitude * (1.0 - LOADING_TIE_TOLERANCE)) {
      leading = column;
      break;
    }
  }
  let isZeroSum = abs(total) <= ZERO_SUM_TOLERANCE * absoluteTotal;
  let orientation = select(
    -1.0,
    1.0,
    (!isZeroSum && total > 0.0) || (isZeroSum && vector[leading] >= 0.0)
  );
  var eigenvalue = 0.0;
  for (var row = 0u; row < COLUMN_COUNT; row++) {
    vector[row] = orientation * vector[row];
  }
  for (var row = 0u; row < COLUMN_COUNT; row++) {
    var sum = 0.0;
    for (var column = 0u; column < COLUMN_COUNT; column++) {
      sum = sum + correlation[row * COLUMN_COUNT + column] * vector[column];
    }
    product[row] = sum;
    eigenvalue = eigenvalue + vector[row] * sum;
  }
  var residual = 0.0;
  for (var row = 0u; row < COLUMN_COUNT; row++) {
    let difference = product[row] - eigenvalue * vector[row];
    residual = residual + difference * difference;
    loadings[loadingsOffset + row] = vector[row];
  }
  let nan = getNaN();
  let hasVariance = nonConstant > 0.0;
  summary[summaryOffset] = select(nan, eigenvalue, hasVariance);
  summary[summaryOffset + 1u] = select(nan, eigenvalue / max(nonConstant, 1.0), hasVariance);
  summary[summaryOffset + 2u] = select(nan, sqrt(residual), hasVariance);`;

// Rank of each sorted position: average of the first and last position of its tie run.
const RANK_SCATTER_BODY = /* wgsl */ `let rankColumn = rankColumnState[rankColumnStateOffset];
  let count = validCount[validCountOffset];
  if (index >= count) {
    return;
  }
  let key = sortedKeys[sortedKeysOffset + index];
  var low = 0u;
  var high = index;
  while (low < high) {
    let middle = (low + high) / 2u;
    if (sortedKeys[sortedKeysOffset + middle] < key) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  let first = low;
  low = index;
  high = count;
  while (low < high) {
    let middle = (low + high) / 2u;
    if (sortedKeys[sortedKeysOffset + middle] <= key) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  let last = low - 1u;
  let averageRank = 0.5 * (f32(first) + f32(last));
  let percentile = select(0.5, averageRank / f32(max(count, 2u) - 1u), count > 1u);
  let row = sortedRows[sortedRowsOffset + index];
  ranks[ranksOffset + row * COLUMN_COUNT + rankColumn] = percentile;`;

// A bit-level magnitude/sign boundary keeps Metal from folding the offset back into the
// rounded reference when reassociating (value - reference) - meanOffset.
const CENTERED_DEVIATION_WGSL = /* wgsl */ `
fn getCompositeDeviation(value: f32, reference: f32, meanOffset: f32) -> f32 {
  let bits = bitcast<u32>(value - reference);
  let magnitude = bitcast<f32>(bits & 0x7fffffffu);
  if ((bits & 0x80000000u) != 0u) { return -magnitude - meanOffset; }
  return magnitude - meanOffset;
}
`;

const COMPOSITE_MIN_MAX_WGSL = /* wgsl */ `
fn scaleCompositeMinMax(value: f32, minimum: f32, maximum: f32) -> f32 {
  // Leave room for a finite span and a normal reciprocal in the large endpoint path.
  let maximumMagnitude = max(bitcast<u32>(minimum) & 0x7fffffffu, bitcast<u32>(maximum) & 0x7fffffffu);
  if (maximumMagnitude >= 0x7e000000u && maximumMagnitude < 0x7f800000u) {
    let scaledMinimum = scaleDownFloat32(minimum, 3u);
    let scaledRange = scaleDownFloat32(maximum, 3u) - scaledMinimum;
    return select(0.0, (scaleDownFloat32(value, 3u) - scaledMinimum) / scaledRange, scaledRange > 0.0);
  }
  let range = maximum - minimum;
  return select(0.0, (value - minimum) / range, range > 0.0);
}
`;

function getScoreBody(props: {
  hasRanks: boolean;
  hasLoadings: boolean;
  hasScaled: boolean;
}): string {
  const {hasRanks, hasLoadings, hasScaled} = props;
  return /* wgsl */ `let nan = getNaN();
  let isValid = rowValid[rowValidOffset + index] != 0u;
  let scaler = u32(params[paramsOffset]);
  let aggregation = u32(params[paramsOffset + 1u]);
  let epsilon = params[paramsOffset + 2u];
  let weightBase = paramsOffset + 4u;
  let directionBase = paramsOffset + 4u + MAXIMUM_COLUMNS;
  let base = indicatorsOffset + index * COLUMN_COUNT;
  let isPrincipal = aggregation == 2u;
  var isSupported = isValid && aggregation <= 2u && scaler <= 2u;
  if (scaler == 2u && !isPrincipal && !HAS_RANK) {
    isSupported = false;
  }
  if (isPrincipal && !HAS_PRINCIPAL_COMPONENT) {
    isSupported = false;
  }
  var weightShift = 0u;
  if (!isPrincipal) {
    var largestExponent = 0u;
    for (var column = 0u; column < COLUMN_COUNT; column++) {
      let exponent = (bitcast<u32>(params[weightBase + column]) >> 23u) & 0xffu;
      largestExponent = max(largestExponent, exponent);
    }
    // Leave 23 exponent bits of headroom for up to 16 products with z-scores
    // (bounded by sqrt(row count) before rounding) or the logarithm of a positive f32.
    // Shift only by the excess to retain small weights when the magnitudes differ.
    let maximumExponent = 127u + 104u;
    weightShift = max(largestExponent, maximumExponent) - maximumExponent;
  }
  var weightedSum = 0.0;
  var weightTotal = 0.0;
  var logSum = 0.0;
  var positiveWeightTotal = 0.0;
  var projection = 0.0;
  for (var column = 0u; column < COLUMN_COUNT; column++) {
    let value = indicators[base + column];
    let statisticBase = statisticsOffset + column * 4u;
    let isReversed = params[directionBase + column] < 0.0;
    var scaled = 0.0;
    if (isPrincipal || scaler == 1u) {
      let deviation = statistics[statisticBase + 3u];
      let reference = bitcast<f32>(rowValid[rowValidOffset + ROW_COUNT + 2u * column]);
      let meanOffset = bitcast<f32>(rowValid[rowValidOffset + ROW_COUNT + 2u * column + 1u]);
      scaled = select(0.0, getCompositeDeviation(value, reference, meanOffset) / deviation, deviation > 0.0);
      scaled = select(scaled, -scaled, isReversed);
    } else {
      if (scaler == 0u) {
        scaled = scaleCompositeMinMax(value, statistics[statisticBase], statistics[statisticBase + 1u]);
      } else {
        ${hasRanks ? 'scaled = ranks[ranksOffset + index * COLUMN_COUNT + column];' : ''}
      }
      scaled = select(scaled, 1.0 - scaled, isReversed);
    }
    ${hasScaled ? 'scaledOut[scaledOutOffset + index * COLUMN_COUNT + column] = select(nan, scaled, isSupported);' : ''}
    let weight = params[weightBase + column];
    var scaledWeight = weight;
    if (weightShift != 0u) {
      scaledWeight = scaleDownFloat32(weight, weightShift);
    }
    weightedSum = weightedSum + scaledWeight * scaled;
    weightTotal = weightTotal + abs(scaledWeight);
    if (weight > 0.0) {
      let shifted = scaled + epsilon;
      logSum = logSum + scaledWeight * select(nan, log(shifted), shifted > 0.0);
      positiveWeightTotal = positiveWeightTotal + scaledWeight;
    }
    ${hasLoadings ? 'projection = projection + loadings[loadingsOffset + column] * scaled;' : ''}
  }
  var result = nan;
  if (isSupported) {
    if (aggregation == 0u) {
      result = select(nan, weightedSum / weightTotal, weightTotal > 0.0);
    } else if (aggregation == 1u) {
      result = select(nan, exp(logSum / positiveWeightTotal), positiveWeightTotal > 0.0);
    } else {
      result = projection;
    }
  }
  score[scoreOffset + index] = result;`;
}
