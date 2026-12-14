// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {snapshotRegressionWeights} from './regression-weights-snapshot';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import type {GPUSolverStatusPort} from '../../analysis-core/contracts/index';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getStorageBindingElementLimit,
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateCommandNodeBudget,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {type GPUSpatialWeights, validateGPUSpatialWeights} from '../spatial-weights/index';
import {GPUSpatialWeightsTranspose} from '../spatial-weights/gpu-spatial-weights-transpose';
import {
  getRegressionCompletenessViews,
  getRegressionLossFoldCount,
  getRegressionWeightsLossNodes
} from './regression-weights-completeness';
import {
  GPU_SPATIAL_REGRESSION_DIAGNOSTICS_SUMMARY_EXCLUDED_ROW_COUNT,
  GPU_SPATIAL_REGRESSION_DIAGNOSTICS_SUMMARY_LENGTH,
  GPU_SPATIAL_REGRESSION_DIAGNOSTICS_TESTS_LENGTH
} from './spatial-regression-diagnostics-parameters';
import {
  getCholeskyWGSL,
  SPATIAL_REGRESSION_MAXIMUM_PREDICTOR_COUNT
} from './spatial-regression-solve';
import {
  ERFC_VALUE_WGSL,
  GET_NAN_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {getPairwiseSumWGSL} from './pairwise-sum-wgsl';
import {getRegressionTileLayout, getRowTileSumNodes} from './regression-row-tiles';
import {ROUNDED_DIFFERENCE_WGSL} from '../../analysis-core/kernels/rounded-difference-wgsl';
import {getDiagnosticsObservedOriginNodes} from './diagnostics-observed-origin';
import {getDiagnosticsMoranPrecisionNodes} from './diagnostics-moran-precision-nodes';
import {validateRegressionAllocations} from './spatial-likelihood-allocations';

const OPERATION = 'GPUSpatialRegressionDiagnostics';
const TILE_WORKGROUP_SIZE = 64;
const MAXIMUM_DEFAULT_TILE_COUNT = 4096;
const MINIMUM_DEFAULT_TILE_ROWS = 64;
/** Scalar moments after the five `p x p` matrices: S0, S2, Sww, e'e, e'We, e'Wy, v'v. */
const SCALAR_MOMENT_COUNT = 7;
/** Fitted-row count `n`, accumulated after the scalar moments and the `p` fitted-lag products. */
const COUNT_MOMENT_COUNT = 1;

/**
 * Largest `rows * (predictorCount + 3)` of {@link GPUSpatialRegressionDiagnostics} on `device`: the
 * per-row table holds the intercept, the predictors, the response and the residual,
 * `predictorCount + 3` float32 values per row, and is read at random through the weights, so it
 * must fit one storage binding, 2^25 values on a default device (128 MiB bindings). At 15
 * predictors that is 1864135 rows.
 */
export function getGPUSpatialRegressionDiagnosticsMaximumRowTableValueCount(
  device: Device
): number {
  return getStorageBindingElementLimit(device, 4);
}

/**
 * Largest per-tile moment table of {@link GPUSpatialRegressionDiagnostics} on `device`, in float32
 * values: `ceil(rows / tileRowCount) * (5 p^2 + p + 8)` with `p = predictorCount + 1`, which must
 * fit one storage binding, so 2^25 on a default device. The default `tileRowCount` (at most 4096
 * tiles) always fits; a small explicit `tileRowCount` on many rows may not.
 */
export function getGPUSpatialRegressionDiagnosticsMaximumTileMomentCount(device: Device): number {
  return getStorageBindingElementLimit(device, 4);
}

/** Caller-owned outputs of {@link GPUSpatialRegressionDiagnostics}. */
export type GPUSpatialRegressionDiagnosticsOutput = {
  /**
   * At least 18 float32 values: six tests of three values each (statistic, degrees of freedom,
   * p-value); see the `GPU_SPATIAL_REGRESSION_DIAGNOSTICS_TEST_*` row constants.
   */
  tests: GraphDataView<'float32'>;
  /**
   * At least 13 float32 values: the intermediate quantities (`n`, sigma squared, `T`, `J`, `S0`,
   * Moran's I with its expectation, variance, z and p-value, `e'We`, `e'Wy`) and the number of
   * excluded rows; see the `GPU_SPATIAL_REGRESSION_DIAGNOSTICS_SUMMARY_*` slot constants.
   */
  summary: GraphDataView<'float32'>;
  /** One-row `code`; see the `GPU_SPATIAL_REGRESSION_DIAGNOSTICS_STATUS_*` constants. */
  status: Pick<GPUSolverStatusPort, 'code'>;
};

/**
 * Properties for {@link GPUSpatialRegressionDiagnostics}.
 *
 * Per-frame (no recompile): the contents of every input buffer. Topology (needs a new graph):
 * `predictorCount`, the row count, the weights views and `tileRowCount`.
 */
export type GPUSpatialRegressionDiagnosticsProps = {
  /** Prefix for generated node and transient IDs. Defaults to `'spatial-regression-diagnostics'`. */
  id?: string;
  /**
   * Square weights `W` over the regression rows. Any sparsity pattern is accepted: contiguity,
   * lattice and distance-band weights, but also directed ones such as plain kNN weights and
   * row-standardized weights. `W'` is formed on the GPU with `GPUSpatialWeightsTranspose`.
   */
  weights: GPUSpatialWeights;
  /** Row-major predictors, `predictors[row * predictorCount + column]`, without an intercept. */
  predictors: GraphDataView<'float32'>;
  /** Response `y`, one value per row. */
  response: GraphDataView<'float32'>;
  /**
   * Residuals `e = y - Xb` of an ordinary least squares fit with an intercept, one per row, for
   * example `GPUOrdinaryLeastSquares` `output.residuals`. A row whose residual (or response, or
   * any predictor) is not finite is excluded from the analysis, which is how a masked or
   * partially missing OLS fit hands over its fitted rows (excluded rows have NaN residuals). If
   * the fit failed, every residual is NaN and the diagnostics report `TOO_FEW_ROWS`.
   */
  residuals: GraphDataView<'float32'>;
  /**
   * Optional packed `uint32` row mask with the same meaning as the OLS `mask`: a zero excludes the
   * row. Pass the mask of the OLS fit so the residual-based exclusion and the mask agree.
   */
  mask?: GraphDataView<'uint32'>;
  /**
   * When true, each fitted row's remaining weights (links to fitted rows) are rescaled to sum to
   * 1, which is `libpysal.weights.w_subset` followed by `transform = 'r'`. Default false: the
   * weights of the links that remain are used as given (`w_subset` with `transform = 'O'`).
   * Rows left without any fitted neighbor keep an all-zero row either way.
   */
  restandardizeRows?: boolean;
  /**
   * Number of predictor columns, compile-time, 1 to 15. The intercept is implicit.
   * `rows * (predictorCount + 3)` is at most
   * {@link getGPUSpatialRegressionDiagnosticsMaximumRowTableValueCount} (2^25 on a default device).
   */
  predictorCount: number;
  /**
   * Rows reduced by one invocation of the accumulation pass. Defaults to
   * `max(64, ceil(rows / 4096))`. The tile layout fixes the summation order, so results are
   * reproducible for a given value but differ in the last bits between values. The tile moment
   * table holds at most {@link getGPUSpatialRegressionDiagnosticsMaximumTileMomentCount} values.
   */
  tileRowCount?: number;
  /** Caller-owned outputs. */
  output: GPUSpatialRegressionDiagnosticsOutput;
};

/**
 * Spatial diagnostics for an ordinary least squares fit (spreg `diagnostics_sp`: `LMtests` and
 * `MoranRes`): LM-lag, LM-error, robust LM-lag, robust LM-error, LM-SARMA, and Moran's I of the
 * residuals with its regression-residual mean, variance, normal z and p-value. This is the GeoDa
 * "fit OLS, then which spatial model?" panel.
 *
 * With `n` rows, `p = predictorCount + 1` regressors (including the intercept), `Z = [1, X]`,
 * `M = I - Z (Z'Z)^-1 Z'`, residuals `e`, `sigma2 = e'e / n`, `T = tr(W'W + WW)`, the fitted
 * values `Zb = y - e` and `J = (W Zb)' M (W Zb) / sigma2 + T`. The variance divisor is `n`
 * (spreg `LMtests` uses `sig2n`). The pooled-panel LM tests of
 * `GPUSpatialPanelErrorMaximumLikelihood` divide by `n - p` instead (spreg `panel_LMerror` uses
 * `ols.sig2`), so on the same residuals and block-diagonal weights a panel LM-error is
 * `((n - p) / n)^2` times the cross-section one: compare each with its own reference, not with
 * each other.
 *
 * - `LM-error = (e'We / sigma2)^2 / T`, `LM-lag = (e'Wy / sigma2)^2 / J` (df 1 each)
 * - robust LM-error `= (d_e - T d_l / J)^2 / (T - T^2 / J)` and robust LM-lag
 *   `= (d_l - d_e)^2 / (J - T)` with `d_e = e'We / sigma2`, `d_l = e'Wy / sigma2` (df 1 each)
 * - `LM-SARMA = LM-lag + robust LM-error` (df 2)
 * - Moran's I `= (n / S0) e'We / e'e` with `E[I] = -(n / S0) tr((Z'Z)^-1 Z'WZ) / (n - p)` and
 *   `Var[I] = (n / S0)^2 (tr(MWMW') + tr(MWMW) + tr(MW)^2) / ((n - p)(n - p + 2)) - E[I]^2`.
 *   The traces expand into `tr((Z'Z)^-1 Q)` of the `p x p` Gram matrices `Q` of `Z`, `WZ` and `W'Z`.
 *
 * Every sum is a fixed-order reduction with no atomics: a tile pass (one invocation per
 * `tileRowCount` rows, rows in order) accumulates the Gram matrices and scalar moments for its
 * tile in f32, a merge pass sums the tiles in a fixed pairwise order, and a single
 * invocation solves the fitted-lag projection, a row pass and fixed-order reduction accumulate
 * its squared residual norm directly (never subtracting two large squared norms), and a final
 * invocation finishes the small arithmetic and p-values (chi-square via the closed forms for df 1
 * and 2, normal via a 1e-7 accurate `erfc`). Columns are centered before accumulation and the
 * Gram matrices are scaled to unit diagonal before the Cholesky solve. Fitted values are centered
 * before weighted lag accumulation; differing row sums restore the fitted origin explicitly.
 * Selected-row references reduce parallel tiles of at most 64 CSR slots
 * (MAXIMUM_DIAGNOSTICS_REFERENCE_TILE_SLOTS); uint32 CSR lookup takes at most 32 binary-search
 * iterations (MAXIMUM_DIAGNOSTICS_CSR_SEARCH_ITERATIONS). Nothing is read back.
 *
 * `W` is read inline rather than through `GPUSpatialLag`, so the `W`-products of `y`, `e`, the
 * fitted values and every column of `Z` cost one pass; the arithmetic is the same as
 * `GPUSpatialLag` (slot order, f32). The sparsity pattern may be asymmetric: `T = sum w_ij^2 +
 * sum w_ij w_ji` only involves pairs present in both directions, and `W'Z` (needed by the Moran
 * variance) is accumulated over the rows of the transposed CSR, so a link `i -> j` without
 * `j -> i` is counted exactly as in the dense definition.
 *
 * Masked and partially missing fits: a row is analyzed ("fitted") when its `mask` entry is not
 * zero and its response, residual and predictors are finite. Excluded rows are removed from the
 * whole analysis, not zero-filled: `n`, `S0`, `T`, every Gram matrix and every `W`-product run over
 * the fitted rows only, and a link from a fitted row to an excluded row is dropped. This is
 * `libpysal.weights.w_subset` on the fitted ids (`restandardizeRows` false, `transform = 'O'`) or
 * followed by row standardization (`restandardizeRows` true, `transform = 'r'`), and the results
 * match `spreg.OLS(..., spat_diag=True, moran=True)` on that subset. Choose `restandardizeRows`
 * when the original `W` was row-standardized: dropping links leaves rows that no longer sum to 1.
 * The number of excluded rows is reported in `summary` slot
 * `GPU_SPATIAL_REGRESSION_DIAGNOSTICS_SUMMARY_EXCLUDED_ROW_COUNT` (a count in the summary rather
 * than a status port, because `status` is a single result code of this operator). `NON_FINITE`
 * is now reported only for non-finite moments or an exactly zero residual sum of squares, and
 * `TOO_FEW_ROWS` when no more than `predictorCount + 2` rows are fitted (the kernel needs
 * `n > p + 1` with `p = predictorCount + 1`). `GPUOrdinaryLeastSquares` itself fits
 * `n = predictorCount + 2` rows, so on exactly that many rows the fit succeeds and the
 * diagnostics report `TOO_FEW_ROWS`.
 *
 * Not included: the Anselin-Kelejian test, which is defined on two-stage least squares residuals
 * and belongs with the spatial 2SLS contributor.
 */
export class GPUSpatialRegressionDiagnostics implements GPUCommandNodeProducer {
  /** Prefix for every node and transient ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: Readonly<GPUSpatialRegressionDiagnosticsProps>;
  /** Number of rows. */
  readonly rowCount: number;
  /** Rows reduced by one accumulation invocation. */
  readonly tileRowCount: number;
  /** Number of accumulation tiles. */
  readonly tileCount: number;
  /** Conservative bound including transpose, hierarchical reference reductions and precision passes. */
  readonly estimatedCommandNodeCount: number;

  constructor(props: GPUSpatialRegressionDiagnosticsProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'weights',
      'predictors',
      'response',
      'residuals',
      'mask',
      'predictorCount',
      'restandardizeRows',
      'tileRowCount',
      'output'
    ]);
    const weights = snapshotRegressionWeights(captured.weights);
    const capturedOutput = captureConstructionFields(captured.output, [
      'tests',
      'summary',
      'status'
    ]);
    props = Object.freeze({
      ...captured,
      weights,
      output: Object.freeze({
        ...capturedOutput,
        status: captureConstructionFields(capturedOutput.status, ['code'])
      })
    });
    const id = props.id ?? 'spatial-regression-diagnostics';
    this.id = id;
    this.props = props;
    const {predictorCount, output} = props;
    validateCapacity(
      id,
      'predictorCount',
      predictorCount,
      1,
      SPATIAL_REGRESSION_MAXIMUM_PREDICTOR_COUNT - 1
    );
    const rows = validateGPUSpatialWeights(id, props.weights);
    validateSinglePackedView(props.predictors, ['float32'], `${id} predictors`);
    validateSinglePackedView(props.response, ['float32'], `${id} response`);
    validateSinglePackedView(props.residuals, ['float32'], `${id} residuals`);
    if (props.response.length !== rows) {
      throw new Error(`${id} response length must equal the weights row count`);
    }
    if (props.residuals.length !== rows) {
      throw new Error(`${id} residuals length must equal the weights row count`);
    }
    if (props.predictors.length !== rows * predictorCount) {
      throw new Error(`${id} predictors length must equal the weights row count * predictorCount`);
    }
    if (props.mask) {
      validateSinglePackedView(props.mask, ['uint32'], `${id} mask`);
      if (props.mask.length !== rows) {
        throw new Error(`${id} mask length must equal the weights row count`);
      }
    }
    validateSinglePackedView(output.tests, ['float32'], `${id} output.tests`);
    if (output.tests.length < GPU_SPATIAL_REGRESSION_DIAGNOSTICS_TESTS_LENGTH) {
      throw new Error(
        `${id} output.tests must hold ${GPU_SPATIAL_REGRESSION_DIAGNOSTICS_TESTS_LENGTH} float32 values`
      );
    }
    validateSinglePackedView(output.summary, ['float32'], `${id} output.summary`);
    if (output.summary.length < GPU_SPATIAL_REGRESSION_DIAGNOSTICS_SUMMARY_LENGTH) {
      throw new Error(
        `${id} output.summary must hold ${GPU_SPATIAL_REGRESSION_DIAGNOSTICS_SUMMARY_LENGTH} float32 values`
      );
    }
    validateSinglePackedView(output.status.code, ['uint32'], `${id} output.status.code`);
    if (output.status.code.length < 1) {
      throw new Error(`${id} output.status.code must hold one uint32 row`);
    }
    if (props.tileRowCount !== undefined) {
      validateCapacity(id, 'tileRowCount', props.tileRowCount);
    }
    this.rowCount = rows;
    this.tileRowCount =
      props.tileRowCount ??
      Math.max(MINIMUM_DEFAULT_TILE_ROWS, Math.ceil(rows / MAXIMUM_DEFAULT_TILE_COUNT));
    this.tileCount = Math.ceil(rows / this.tileRowCount);
    this.estimatedCommandNodeCount = 256 + getRegressionLossFoldCount(props.weights);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    for (const view of getRegressionCompletenessViews(props.weights)) {
      validateSinglePackedView(view, ['uint32'], `${id} weights.status`);
      validateCapacity(id, 'weights.status length', view.length, 1);
    }
    validateGraphOutputsDisjointFromInputs(
      id,
      [output.tests, output.summary, output.status.code],
      [
        props.predictors,
        props.response,
        props.residuals,
        props.mask,
        props.weights.offsets,
        props.weights.neighbors,
        props.weights.weights,
        ...getRegressionCompletenessViews(props.weights)
      ]
    );
  }

  /**
   * Returns the nodes in order: column-mean tiles, mean merge, the row table of centered `Z`, `y`
   * and `e`, the transpose of `W`, the `W'Z` table, moment tiles, moment merge and the
   * single-invocation finish that writes `tests`, `summary` and `status`.
   */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, rowCount, tileRowCount, tileCount} = this;
    const {weights, output, predictorCount: k} = props;
    validateGraphViewsBelongToGraph(id, graph, [
      props.predictors,
      props.response,
      props.residuals,
      props.mask,
      weights.offsets,
      weights.neighbors,
      weights.weights,
      ...getRegressionCompletenessViews(weights),
      output.tests,
      output.summary,
      output.status.code
    ]);
    const p = k + 1;
    const momentCount = 5 * p * p + SCALAR_MOMENT_COUNT + p + COUNT_MOMENT_COUNT;
    validateMaximumCount(
      id,
      'rows x (predictorCount + 3)',
      rowCount * (k + 3),
      getGPUSpatialRegressionDiagnosticsMaximumRowTableValueCount(graph.device)
    );
    validateMaximumCount(
      id,
      'tiles x moments (rows, tileRowCount, predictorCount)',
      tileCount * momentCount,
      getGPUSpatialRegressionDiagnosticsMaximumTileMomentCount(graph.device)
    );
    const restandardize = props.restandardizeRows === true;
    validateRegressionAllocations(graph.device, id, {
      'observed origin partials': 2 * getRegressionTileLayout(rowCount).tileCount
    });
    const completeness = getRegressionWeightsLossNodes(graph, id, weights);
    const transient = (name: string, length: number) =>
      createTransientView(graph, `${id}-${name}`, 'float32', length);
    const partialMeans = transient('partial-means', tileCount * (k + 1));
    // Column means of the fitted rows, then the fitted-row count.
    const means = transient('means', k + 1);
    const partialMoments = transient('partial-moments', tileCount * momentCount);
    const moments = transient('moments', momentCount);
    const rowTable = transient('row-table', rowCount * (p + 2));
    const transposedLagTable = transient('transposed-lag-table', rowCount * p);
    const fittedProjection = transient('fitted-lag-projection', p + 1);
    const fittedProjectionResiduals = transient('fitted-lag-residual-squares', rowCount);
    const fittedProjectionNorm = transient('fitted-lag-residual-norm', 1);
    const rowScale = restandardize ? transient('row-scale', rowCount) : undefined;
    const transposed: GPUSpatialWeights = {
      offsets: createTransientView(graph, `${id}-transpose-offsets`, 'uint32', rowCount + 1),
      neighbors: createTransientView(
        graph,
        `${id}-transpose-neighbors`,
        'uint32',
        weights.neighbors.length
      ),
      weights: transient('transpose-weights', weights.neighbors.length)
    };
    const transposeNodes = new GPUSpatialWeightsTranspose({
      id: `${id}-transpose`,
      weights,
      output: transposed
    }).getCommandNodes(graph);
    // Row helpers own their tile overrides. Keep observation/design constants separate so a
    // helper's TILE_ROWS is never redeclared by this contributor's accumulation layout.
    const rowConstants = `const ROWS: u32 = ${rowCount}u;
const K: u32 = ${k}u;
const TABLE_WIDTH: u32 = ${p + 2}u;
const P: u32 = ${p}u;`;
    const constants = `${rowConstants}
const TILE_ROWS: u32 = ${tileRowCount}u;
const TILE_COUNT: u32 = ${tileCount}u;`;
    // Row validity for kernels that bind design, response, residuals and the optional rowMask.
    const fittedFunctions = `${constants}
${IS_FINITE_VALUE_WGSL}
fn isFittedRow(row: u32) -> bool {
  ${props.mask ? 'if (rowMask[rowMaskOffset + row] == 0u) {\n    return false;\n  }' : ''}
  if (!isFiniteValue(response[responseOffset + row]) ||
      !isFiniteValue(residuals[residualsOffset + row])) {
    return false;
  }
  for (var column = 0u; column < K; column++) {
    if (!isFiniteValue(design[designOffset + row * K + column])) {
      return false;
    }
  }
  return true;
}`;
    const maskBindings: WGSLKernelBinding[] = props.mask
      ? [{name: 'rowMask', view: props.mask, type: 'u32', access: 'read'}]
      : [];
    const fittedBindings: WGSLKernelBinding[] = [
      {name: 'design', view: props.predictors, type: 'f32', access: 'read'},
      {name: 'response', view: props.response, type: 'f32', access: 'read'},
      {name: 'residuals', view: props.residuals, type: 'f32', access: 'read'},
      ...maskBindings
    ];
    const rowScaleBindings: WGSLKernelBinding[] = rowScale
      ? [{name: 'rowScale', view: rowScale, type: 'f32', access: 'read'}]
      : [];
    // Weight multiplier of row r: 1 / (sum of its weights to fitted rows) when restandardizing.
    const rowScaleWGSL = rowScale
      ? 'fn getRowScale(row: u32) -> f32 {\n  return rowScale[rowScaleOffset + row];\n}'
      : 'fn getRowScale(row: u32) -> f32 {\n  return 1.0;\n}';
    const mergeLoop = (stride: number) =>
      getPairwiseSumWGSL({
        count: 'TILE_COUNT',
        term: `partial[partialOffset + sumItem * ${stride}u + index]`
      });
    const weightBindings: WGSLKernelBinding[] = [
      {name: 'offsets', view: weights.offsets, type: 'u32', access: 'read'},
      {name: 'neighbors', view: weights.neighbors, type: 'u32', access: 'read'},
      {name: 'weights', view: weights.weights, type: 'f32', access: 'read'}
    ];
    const rowTableBinding: WGSLKernelBinding = {
      name: 'table',
      view: rowTable,
      type: 'f32',
      access: 'read'
    };
    const observedOrigin = transient('observed-origin', 5);
    const originBinding: WGSLKernelBinding = {
      name: 'observedOrigin',
      view: observedOrigin,
      type: 'f32',
      access: 'read'
    };
    return [
      ...completeness.nodes,
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-means-tiles`,
        operation: OPERATION,
        variant: 'means-tiles',
        workgroupSize: TILE_WORKGROUP_SIZE,
        bindings: [
          ...fittedBindings,
          {name: 'partial', view: partialMeans, type: 'f32', access: 'read_write'}
        ],
        invocationCount: tileCount,
        declarations: fittedFunctions,
        body: `let firstRow = index * TILE_ROWS;
  let lastRow = min(firstRow + TILE_ROWS, ROWS);
  var sums: array<f32, ${k}>;
  var count = 0.0;
  for (var row = firstRow; row < lastRow; row++) {
    if (!isFittedRow(row)) {
      continue;
    }
    count = count + 1.0;
    for (var column = 0u; column < K; column++) {
      sums[column] = sums[column] + design[designOffset + row * K + column];
    }
  }
  for (var column = 0u; column < K; column++) {
    partial[partialOffset + index * ${k + 1}u + column] = sums[column];
  }
  partial[partialOffset + index * ${k + 1}u + K] = count;`
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-means-merge`,
        operation: OPERATION,
        variant: 'means-merge',
        bindings: [
          {name: 'partial', view: partialMeans, type: 'f32', access: 'read'},
          {name: 'means', view: means, type: 'f32', access: 'read_write'}
        ],
        invocationCount: k + 1,
        declarations: constants,
        body: `${mergeLoop(k + 1)}
  var rows = 0.0;
  for (var tile = 0u; tile < TILE_COUNT; tile++) {
    rows = rows + partial[partialOffset + tile * ${k + 1}u + K];
  }
  means[meansOffset + index] = select(sum, select(0.0, sum / rows, rows > 0.0), index < K);`
      }),
      // Row table: [1, centered predictors, y, e] per fitted row (zeros otherwise), so later passes
      // read one buffer and an excluded row contributes nothing to any W-product.
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-row-table`,
        operation: OPERATION,
        variant: 'row-table',
        bindings: [
          ...fittedBindings,
          {name: 'means', view: means, type: 'f32', access: 'read'},
          {name: 'tableOut', view: rowTable, type: 'f32', access: 'read_write'}
        ],
        invocationCount: rowCount,
        declarations: fittedFunctions,
        // An excluded row is all zeros, including the leading 1.0, which doubles as its flag.
        body: `let base = tableOutOffset + index * TABLE_WIDTH;
  if (!isFittedRow(index)) {
    for (var column = 0u; column < TABLE_WIDTH; column++) {
      tableOut[base + column] = 0.0;
    }
    return;
  }
  tableOut[base] = 1.0;
  for (var column = 0u; column < K; column++) {
    tableOut[base + 1u + column] =
      design[designOffset + index * K + column] - means[meansOffset + column];
  }
  tableOut[base + P] = response[responseOffset + index];
  tableOut[base + P + 1u] = residuals[residualsOffset + index];`
      }),
      ...(rowScale
        ? [
            createWGSLKernelNode<Parameters>(graph, {
              id: `${id}-row-scale`,
              operation: OPERATION,
              variant: 'row-scale',
              bindings: [
                ...weightBindings,
                rowTableBinding,
                {name: 'scaleOut', view: rowScale, type: 'f32', access: 'read_write'}
              ],
              invocationCount: rowCount,
              declarations: constants,
              // 1 / (sum of weights to fitted neighbors) for a fitted row; 0 for an excluded row
              // or a row with no fitted neighbor.
              body: `var total = 0.0;
  if (table[tableOffset + index * TABLE_WIDTH] > 0.5) {
    for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
      let neighbor = neighbors[neighborsOffset + slot];
      if (neighbor < ROWS && table[tableOffset + neighbor * TABLE_WIDTH] > 0.5) {
        total += weights[weightsOffset + slot];
      }
    }
  }
  scaleOut[scaleOutOffset + index] = select(0.0, 1.0 / total, total > 0.0);`
            })
          ]
        : []),
      ...getRowTileSumNodes(graph, {
        id: `${id}-origin-row`,
        operation: OPERATION,
        variant: 'origin-row',
        rowCount,
        layout: getRegressionTileLayout(rowCount),
        sumCount: 1,
        maximumCount: 1,
        bindings: [rowTableBinding],
        partial: transient('origin-partials', 2 * getRegressionTileLayout(rowCount).tileCount),
        output: observedOrigin,
        declarations: `${rowConstants}
fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
  if (table[tableOffset + row * TABLE_WIDTH] > 0.5) { (*terms)[1] = max((*terms)[1], f32(ROWS - row)); }
}`
      }),
      ...getDiagnosticsObservedOriginNodes(graph, {
        id,
        slotCount: weights.neighbors.length,
        constants: rowConstants,
        rowScaleWGSL,
        weightBindings,
        table: rowTableBinding,
        rowScaleBindings,
        origin: observedOrigin
      }),
      ...transposeNodes,
      // W'Z row by row over the transposed CSR: (W'Z)_i = sum_j w_ji z_j, with j ascending.
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-transposed-lag`,
        operation: OPERATION,
        variant: 'transposed-lag',
        bindings: [
          {name: 'offsets', view: transposed.offsets, type: 'u32', access: 'read'},
          {name: 'neighbors', view: transposed.neighbors, type: 'u32', access: 'read'},
          {name: 'weights', view: transposed.weights, type: 'f32', access: 'read'},
          rowTableBinding,
          ...rowScaleBindings,
          {name: 'lagOut', view: transposedLagTable, type: 'f32', access: 'read_write'}
        ],
        invocationCount: rowCount,
        declarations: `${constants}
${rowScaleWGSL}`,
        body: `var sums: array<f32, ${p}>;
  for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    // The transposed link j -> i carries w_ji, scaled by the row scale of its source row j.
    let weight = weights[weightsOffset + slot] * getRowScale(neighbor);
    for (var column = 0u; column < P; column++) {
      sums[column] += weight * table[tableOffset + neighbor * TABLE_WIDTH + column];
    }
  }
  for (var column = 0u; column < P; column++) {
    lagOut[lagOutOffset + index * P + column] = sums[column];
  }`
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-moments-tiles`,
        operation: OPERATION,
        variant: 'moments-tiles',
        workgroupSize: TILE_WORKGROUP_SIZE,
        bindings: [
          ...weightBindings,
          rowTableBinding,
          ...rowScaleBindings,
          {name: 'transposedLag', view: transposedLagTable, type: 'f32', access: 'read'},
          originBinding,
          {name: 'partial', view: partialMoments, type: 'f32', access: 'read_write'}
        ],
        invocationCount: tileCount,
        declarations: `${constants}
const PP: u32 = ${p * p}u;
const MOMENTS: u32 = ${momentCount}u;
${rowScaleWGSL}
${ROUNDED_DIFFERENCE_WGSL}
${getRowAccumulationWGSL()}`,
        body: `let base = partialOffset + index * MOMENTS;
  for (var slot = 0u; slot < MOMENTS; slot++) {
    partial[base + slot] = 0.0;
  }
  let firstRow = index * TILE_ROWS;
  let lastRow = min(firstRow + TILE_ROWS, ROWS);
  for (var row = firstRow; row < lastRow; row++) {
    accumulateRow(row, base);
  }`
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-moments-merge`,
        operation: OPERATION,
        variant: 'moments-merge',
        bindings: [
          {name: 'partial', view: partialMoments, type: 'f32', access: 'read'},
          {name: 'moments', view: moments, type: 'f32', access: 'read_write'}
        ],
        invocationCount: momentCount,
        declarations: constants,
        body: `${mergeLoop(momentCount)}
  moments[momentsOffset + index] = sum;`
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-fitted-lag-projection`,
        operation: OPERATION,
        variant: 'fitted-lag-projection',
        // contract-allow: single-invocation -- at most 16 design columns, enforced by predictorCount; no serial row scan.
        invocationCount: 1,
        bindings: [
          {name: 'moments', view: moments, type: 'f32', access: 'read'},
          {name: 'projectionOut', view: fittedProjection, type: 'f32', access: 'read_write'}
        ],
        declarations: `${constants}\n${GET_NAN_WGSL}\n${IS_FINITE_VALUE_WGSL}\n${getCholeskyWGSL(p)}`,
        body: `projectionOut[projectionOutOffset + P] = 0.0;
  var scale: array<f32, ${p}>;
  for (var column = 0u; column < P; column++) { projectionOut[projectionOutOffset + column] = getNaN(); }
  for (var column = 0u; column < P; column++) {
    let diagonal = moments[momentsOffset + column * P + column];
    if (!(diagonal > 0.0) || !isFiniteValue(diagonal)) { return; }
    scale[column] = inverseSqrt(diagonal);
  }
  var factor: array<f32, ${p * p}>;
  var projected: array<f32, ${p}>;
  for (var row = 0u; row < P; row++) {
    for (var column = 0u; column < P; column++) {
      factor[row * P + column] = moments[momentsOffset + row * P + column] * scale[row] * scale[column];
    }
    projected[row] = moments[momentsOffset + ${5 * p * p + 7}u + row] * scale[row];
  }
  if (!choleskyFactor_${p}(&factor)) { return; }
  choleskySolve_${p}(&factor, &projected);
  for (var column = 0u; column < P; column++) { projectionOut[projectionOutOffset + column] = projected[column] * scale[column]; }`
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-fitted-lag-residuals`,
        operation: OPERATION,
        variant: 'fitted-lag-residuals',
        invocationCount: rowCount,
        bindings: [
          ...weightBindings,
          rowTableBinding,
          ...rowScaleBindings,
          {name: 'projection', view: fittedProjection, type: 'f32', access: 'read'},
          originBinding,
          {name: 'squaresOut', view: fittedProjectionResiduals, type: 'f32', access: 'read_write'}
        ],
        declarations: `${constants}\n${rowScaleWGSL}\n${ROUNDED_DIFFERENCE_WGSL}`,
        body: `squaresOut[squaresOutOffset + index] = 0.0;
  if (table[tableOffset + index * TABLE_WIDTH] < 0.5) { return; }
  var lagFitted = 0.0; var rowWeight = 0.0;
  for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    if (neighbor < ROWS && table[tableOffset + neighbor * TABLE_WIDTH] > 0.5) {
      let base = tableOffset + neighbor * TABLE_WIDTH;
      let weight = weights[weightsOffset + slot] * getRowScale(index);
      let runtimeZero = bitcast<u32>(observedOrigin[observedOriginOffset]);
      let fitted = getRoundedDifference(table[base + P], table[base + P + 1u], runtimeZero);
      lagFitted += weight * getRoundedDifference(fitted, observedOrigin[observedOriginOffset + 3u], runtimeZero);
      rowWeight += weight;
    }
  }
  let runtimeZero = bitcast<u32>(projection[projectionOffset + P]);
  let weightedOrigin = observedOrigin[observedOriginOffset + 3u] * getRoundedDifference(rowWeight, observedOrigin[observedOriginOffset + 4u], runtimeZero);
  let centeredLag = getRoundedDifference(lagFitted, observedOrigin[observedOriginOffset + 1u], runtimeZero) + weightedOrigin;
  var residual = getRoundedDifference(centeredLag, projection[projectionOffset], runtimeZero);
  for (var column = 1u; column < P; column++) {
    residual -= table[tableOffset + index * TABLE_WIDTH + column] * projection[projectionOffset + column];
  }
  squaresOut[squaresOutOffset + index] = residual * residual;`
      }),
      ...getRowTileSumNodes<Parameters>(graph, {
        id: `${id}-fitted-lag-norm`,
        operation: OPERATION,
        variant: 'fitted-lag-norm',
        rowCount,
        layout: getRegressionTileLayout(rowCount),
        sumCount: 1,
        bindings: [{name: 'squares', view: fittedProjectionResiduals, type: 'f32', access: 'read'}],
        declarations:
          'fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) { (*terms)[0] += squares[squaresOffset + row]; }',
        partial: transient('fitted-lag-norm-partials', getRegressionTileLayout(rowCount).tileCount),
        output: fittedProjectionNorm
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-finish`,
        operation: OPERATION,
        variant: 'finish',
        bindings: [
          {name: 'moments', view: moments, type: 'f32', access: 'read'},
          {name: 'fittedProjectionNorm', view: fittedProjectionNorm, type: 'f32', access: 'read'},
          {name: 'testsOut', view: output.tests, type: 'f32', access: 'read_write'},
          {name: 'summaryOut', view: output.summary, type: 'f32', access: 'read_write'},
          {name: 'statusOut', view: output.status.code, type: 'u32', access: 'read_write'},
          ...(completeness.loss
            ? [
                {
                  name: 'weightsOverflow',
                  view: completeness.loss,
                  type: 'u32',
                  access: 'read'
                } as const
              ]
            : [])
        ],
        invocationCount: 1,
        declarations: `${constants}
const PP: u32 = ${p * p}u;
${getFinishWGSL(p)}`,
        body: `${completeness.loss ? 'if (weightsOverflow[weightsOverflowOffset] != 0u) { fail(3u, moments[momentsOffset + 5u * PP + 7u + P]); return; }' : ''}
finish();`
      }),
      ...getDiagnosticsMoranPrecisionNodes(graph, {
        id,
        rowCount,
        width: p,
        rowConstants,
        rowScaleWGSL,
        weightBindings,
        rowScaleBindings,
        table: rowTable,
        moments,
        origin: observedOrigin,
        summary: output.summary,
        tests: output.tests
      })
    ];
  }
}

/** The per-row accumulation of the moment tile pass. Expects the bindings of that kernel. */
function getRowAccumulationWGSL(): string {
  return /* wgsl */ `
fn tableValue(row: u32, column: u32) -> f32 {
  return table[tableOffset + row * TABLE_WIDTH + column];
}

fn accumulateRow(row: u32, base: u32) {
  // An excluded row (leading table entry 0) is outside the analysis.
  if (tableValue(row, 0u) < 0.5) {
    return;
  }
  let rowWeightScale = getRowScale(row);
  var z: array<f32, P>;
  var u: array<f32, P>;
  var v: array<f32, P>;
  for (var column = 0u; column < P; column++) {
    z[column] = tableValue(row, column);
    // (W'Z)_row, accumulated over the transposed CSR so one-way links are included.
    v[column] = transposedLag[transposedLagOffset + row * P + column];
  }
  var weightSum = 0.0;
  var squareSum = 0.0;
  var crossSum = 0.0;
  var lagResidual = 0.0;
  var lagResponse = 0.0;
  var lagFitted = 0.0;
  let residual = tableValue(row, P + 1u);
  for (var slot = offsets[offsetsOffset + row]; slot < offsets[offsetsOffset + row + 1u]; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    // Links to excluded rows are dropped from the restricted W.
    if (neighbor >= ROWS || tableValue(neighbor, 0u) < 0.5) {
      continue;
    }
    let weight = weights[weightsOffset + slot] * rowWeightScale;
    // Reverse weight w_ji by binary search of this row in the neighbor's sorted row; it is 0 for
    // a one-way link, which then contributes nothing to tr(WW).
    var reverse = 0.0;
    var low = offsets[offsetsOffset + neighbor];
    var high = offsets[offsetsOffset + neighbor + 1u];
    while (low < high) {
      let middle = (low + high) / 2u;
      let candidate = neighbors[neighborsOffset + middle];
      if (candidate == row) {
        reverse = weights[weightsOffset + middle] * getRowScale(neighbor);
        break;
      }
      if (candidate < row) {
        low = middle + 1u;
      } else {
        high = middle;
      }
    }
    weightSum += weight;
    squareSum += weight * weight;
    crossSum += weight * reverse;
    let neighborResponse = tableValue(neighbor, P);
    let neighborResidual = tableValue(neighbor, P + 1u);
    lagResponse += weight * neighborResponse;
    lagResidual += weight * neighborResidual;
    let runtimeZero = bitcast<u32>(observedOrigin[observedOriginOffset]);
    let fitted = getRoundedDifference(neighborResponse, neighborResidual, runtimeZero);
    lagFitted += weight * getRoundedDifference(fitted, observedOrigin[observedOriginOffset + 3u], runtimeZero);
    for (var column = 0u; column < P; column++) {
      u[column] += weight * tableValue(neighbor, column);
    }
  }
  for (var first = 0u; first < P; first++) {
    for (var second = 0u; second < P; second++) {
      let slot = first * P + second;
      partial[base + slot] += z[first] * z[second];
      partial[base + PP + slot] += z[first] * u[second];
      partial[base + 2u * PP + slot] += u[first] * u[second];
      partial[base + 3u * PP + slot] += v[first] * v[second];
      partial[base + 4u * PP + slot] += v[first] * u[second];
    }
  }
  let scalars = base + 5u * PP;
  let runtimeZero = bitcast<u32>(observedOrigin[observedOriginOffset]);
  lagFitted = getRoundedDifference(lagFitted, observedOrigin[observedOriginOffset + 1u], runtimeZero)
    + observedOrigin[observedOriginOffset + 3u] * getRoundedDifference(weightSum, observedOrigin[observedOriginOffset + 4u], runtimeZero);
  partial[scalars] += weightSum;
  partial[scalars + 1u] += squareSum;
  partial[scalars + 2u] += crossSum;
  partial[scalars + 3u] += residual * residual;
  partial[scalars + 4u] += residual * lagResidual;
  partial[scalars + 5u] += residual * lagResponse;
  partial[scalars + 6u] += lagFitted * lagFitted;
  for (var column = 0u; column < P; column++) {
    partial[scalars + 7u + column] += z[column] * lagFitted;
  }
  partial[scalars + 7u + P] += 1.0;
}
`;
}

/** The single-invocation finish: solves with the Gram matrix and evaluates the tests. */
function getFinishWGSL(p: number): string {
  return /* wgsl */ `
var<private> columnScale: array<f32, ${p}>;

${GET_NAN_WGSL}

${IS_FINITE_VALUE_WGSL}

// Complementary error function, fractional error below 1.2e-7 (Numerical Recipes erfcc).
${ERFC_VALUE_WGSL}

// Chi-square survival for the two degrees of freedom the LM tests use, in closed form:
// erfc(sqrt(x / 2)) for 1 and exp(-x / 2) for 2. Any other value is NaN, never the 2-degree
// form: a general caller uses getChiSquareSurvivalValue of analysis-core/kernels/incomplete-gamma-wgsl.
fn chiSquareSurvival(value: f32, degreesOfFreedom: u32) -> f32 {
  if (degreesOfFreedom == 1u) {
    return erfcValue(sqrt(max(value, 0.0) * 0.5));
  }
  if (degreesOfFreedom == 2u) {
    return exp(-max(value, 0.0) * 0.5);
  }
  return getNaN();
}

// Scaled (unit-diagonal Gram) entry of the p x p matrix stored at \`base\`.
fn scaledMoment(base: u32, row: u32, column: u32) -> f32 {
  return moments[momentsOffset + base + row * P + column] * columnScale[row] * columnScale[column];
}

${getCholeskyWGSL(p)}

// result = (Z'Z)^-1 Q (or its transpose version) for the matrix Q stored at \`base\`.
fn solveMatrix(
  factor: ptr<function, array<f32, ${p * p}>>,
  base: u32,
  transposed: bool,
  result: ptr<function, array<f32, ${p * p}>>
) {
  for (var column = 0u; column < P; column++) {
    var rhs: array<f32, ${p}>;
    for (var row = 0u; row < P; row++) {
      rhs[row] = select(
        scaledMoment(base, row, column),
        scaledMoment(base, column, row),
        transposed
      );
    }
    choleskySolve_${p}(factor, &rhs);
    for (var row = 0u; row < P; row++) {
      (*result)[row * P + column] = rhs[row];
    }
  }
}

fn writeTest(row: u32, statistic: f32, degreesOfFreedom: u32) {
  testsOut[testsOutOffset + row * 3u] = statistic;
  testsOut[testsOutOffset + row * 3u + 1u] = f32(degreesOfFreedom);
  testsOut[testsOutOffset + row * 3u + 2u] = select(
    getNaN(),
    chiSquareSurvival(statistic, degreesOfFreedom),
    isFiniteValue(statistic)
  );
}

fn fail(status: u32, fittedRows: f32) {
  let nan = getNaN();
  for (var slot = 0u; slot < 18u; slot++) {
    testsOut[testsOutOffset + slot] = nan;
  }
  for (var slot = 0u; slot < ${GPU_SPATIAL_REGRESSION_DIAGNOSTICS_SUMMARY_LENGTH}u; slot++) {
    summaryOut[summaryOutOffset + slot] = nan;
  }
  summaryOut[summaryOutOffset] = fittedRows;
  summaryOut[summaryOutOffset + ${GPU_SPATIAL_REGRESSION_DIAGNOSTICS_SUMMARY_EXCLUDED_ROW_COUNT}u] =
    f32(ROWS) - fittedRows;
  for (var row = 0u; row < 5u; row++) {
    testsOut[testsOutOffset + row * 3u + 1u] = select(1.0, 2.0, row == 4u);
  }
  testsOut[testsOutOffset + 16u] = 0.0;
  statusOut[statusOutOffset] = status;
}

fn finish() {
  let scalars = 5u * PP;
  // Rows analyzed: finite and unmasked. Everything below runs over those rows only.
  let n = moments[momentsOffset + scalars + 7u + P];
  let weightSum = moments[momentsOffset + scalars];
  let squareSum = moments[momentsOffset + scalars + 1u];
  let crossSum = moments[momentsOffset + scalars + 2u];
  let residualSquares = moments[momentsOffset + scalars + 3u];
  let residualLag = moments[momentsOffset + scalars + 4u];
  let responseLag = moments[momentsOffset + scalars + 5u];
  let fittedLagSquares = moments[momentsOffset + scalars + 6u];
  if (!(n > f32(P) + 1.0)) {
    fail(2u, select(0.0, n, isFiniteValue(n)));
    return;
  }
  if (!isFiniteValue(residualSquares) || !isFiniteValue(residualLag) ||
      !isFiniteValue(responseLag) || !isFiniteValue(fittedLagSquares) ||
      !isFiniteValue(squareSum) || !isFiniteValue(crossSum) || !(residualSquares > 0.0)) {
    fail(4u, n);
    return;
  }
  let traceT = squareSum + crossSum;
  if (!(weightSum > 0.0) || !(traceT > 0.0)) {
    fail(3u, n);
    return;
  }
  for (var column = 0u; column < P; column++) {
    let diagonal = moments[momentsOffset + column * P + column];
    if (!(diagonal > 0.0) || !isFiniteValue(diagonal)) {
      fail(1u, n);
      return;
    }
    columnScale[column] = 1.0 / sqrt(diagonal);
  }
  var factor: array<f32, ${p * p}>;
  for (var row = 0u; row < P; row++) {
    for (var column = 0u; column < P; column++) {
      factor[row * P + column] = scaledMoment(0u, row, column);
    }
  }
  if (!choleskyFactor_${p}(&factor)) {
    fail(1u, n);
    return;
  }
  var inverseC: array<f32, ${p * p}>;
  var inverseCTransposed: array<f32, ${p * p}>;
  var inverseD: array<f32, ${p * p}>;
  var inverseE: array<f32, ${p * p}>;
  var inverseF: array<f32, ${p * p}>;
  solveMatrix(&factor, PP, false, &inverseC);
  solveMatrix(&factor, PP, true, &inverseCTransposed);
  solveMatrix(&factor, 2u * PP, false, &inverseD);
  solveMatrix(&factor, 3u * PP, false, &inverseE);
  solveMatrix(&factor, 4u * PP, false, &inverseF);
  var traceC = 0.0;
  var traceD = 0.0;
  var traceE = 0.0;
  var traceF = 0.0;
  var traceCC = 0.0;
  var traceCCTransposed = 0.0;
  for (var row = 0u; row < P; row++) {
    traceC += inverseC[row * P + row];
    traceD += inverseD[row * P + row];
    traceE += inverseE[row * P + row];
    traceF += inverseF[row * P + row];
    for (var column = 0u; column < P; column++) {
      traceCC += inverseC[row * P + column] * inverseC[column * P + row];
      traceCCTransposed += inverseC[row * P + column] * inverseCTransposed[column * P + row];
    }
  }
  // Direct squared residual norm preserves J when v'v and its projection nearly cancel.
  let fittedLagResidualSquares = fittedProjectionNorm[fittedProjectionNormOffset];

  let sigmaSquared = residualSquares / n;
  let errorGradient = residualLag / sigmaSquared;
  let lagGradient = responseLag / sigmaSquared;
  let information = fittedLagResidualSquares / sigmaSquared + traceT;
  let lagStatistic = lagGradient * lagGradient / information;
  let errorStatistic = errorGradient * errorGradient / traceT;
  let robustDenominator = traceT - traceT * traceT / information;
  var robustError = getNaN();
  var robustLag = getNaN();
  var sarma = getNaN();
  if (robustDenominator > 0.0 && information > traceT) {
    let numerator = errorGradient - traceT * lagGradient / information;
    robustError = numerator * numerator / robustDenominator;
    let difference = lagGradient - errorGradient;
    robustLag = difference * difference / (information - traceT);
    sarma = lagStatistic + robustError;
  }
  writeTest(0u, lagStatistic, 1u);
  writeTest(1u, errorStatistic, 1u);
  writeTest(2u, robustLag, 1u);
  writeTest(3u, robustError, 1u);
  writeTest(4u, sarma, 2u);

  let degrees = n - f32(P);
  let scaleFactor = n / weightSum;
  let moranI = scaleFactor * residualLag / residualSquares;
  let moranExpectation = -scaleFactor * traceC / degrees;
  let traceMWMWt = squareSum - traceE - traceD + traceCCTransposed;
  let traceMWMW = crossSum - 2.0 * traceF + traceCC;
  let traceMW = -traceC;
  var moranVariance = scaleFactor * scaleFactor * (traceMWMWt + traceMWMW + traceMW * traceMW) /
    (degrees * (degrees + 2.0)) - moranExpectation * moranExpectation;
  let varianceScale = scaleFactor * scaleFactor * (abs(squareSum) + abs(traceE) + abs(traceD) +
    abs(traceCCTransposed) + abs(crossSum) + 2.0 * abs(traceF) + abs(traceCC) + traceMW * traceMW) /
    (degrees * (degrees + 2.0)) + moranExpectation * moranExpectation;
  if (abs(moranVariance) <= 7.62939453125e-6 * varianceScale) { moranVariance = 0.0; }
  var moranZ = getNaN();
  var moranP = getNaN();
  if (moranVariance > 0.0) {
    moranZ = (moranI - moranExpectation) / sqrt(moranVariance);
    moranP = erfcValue(abs(moranZ) * 0.70710678);
  }
  testsOut[testsOutOffset + 15u] = moranZ;
  testsOut[testsOutOffset + 16u] = 0.0;
  testsOut[testsOutOffset + 17u] = moranP;

  summaryOut[summaryOutOffset] = n;
  summaryOut[summaryOutOffset + 1u] = sigmaSquared;
  summaryOut[summaryOutOffset + 2u] = traceT;
  summaryOut[summaryOutOffset + 3u] = information;
  summaryOut[summaryOutOffset + 4u] = weightSum;
  summaryOut[summaryOutOffset + 5u] = moranI;
  summaryOut[summaryOutOffset + 6u] = moranExpectation;
  summaryOut[summaryOutOffset + 7u] = moranVariance;
  summaryOut[summaryOutOffset + 8u] = moranZ;
  summaryOut[summaryOutOffset + 9u] = moranP;
  summaryOut[summaryOutOffset + 10u] = residualLag;
  summaryOut[summaryOutOffset + 11u] = responseLag;
  summaryOut[summaryOutOffset + ${GPU_SPATIAL_REGRESSION_DIAGNOSTICS_SUMMARY_EXCLUDED_ROW_COUNT}u] =
    f32(ROWS) - n;
  statusOut[statusOutOffset] = 0u;
}
`;
}
