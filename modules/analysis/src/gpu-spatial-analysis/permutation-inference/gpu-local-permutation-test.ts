// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUPermutationInferenceMetadata} from './permutation-inference-metadata';
import {
  createPermutationOverflowResetNode,
  getPermutationCauseStatusNodes,
  validatePermutationCauseStatus,
  type GPUPermutationCauseStatus
} from './permutation-cause-status';

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {validateAnalysisIndexView} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  createFillNode,
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import type {
  GPUInferenceAlternative,
  GPUMultipleTestingMethod
} from '../../analysis-core/contracts/index';
import {
  getGPUSpatialWeightsNeighborLoopWGSL,
  resolveGPUIslandPolicy,
  type GPUIslandPolicy,
  type GPUSpatialWeights
} from '../spatial-weights/spatial-weights';
import {createSpatialStatisticsRowNode} from '../spatial-weights/spatial-statistics-row-dispatch';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {validateGPUStorageBindingByteLength} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPUMultipleTestingAdjustment,
  resolveGPUMultipleTestingMethod
} from '../multiple-testing/index';
import {
  BLOCK_ROWS,
  getColumnSumNodes,
  getNegativeValueCountNodes,
  getPermutationInputNodes,
  getPermutationParameterWGSL,
  PERMUTATION_FLOAT_WGSL,
  PERMUTATION_INVALID_POSITION,
  PERMUTATION_TOTAL,
  validatePermutationInputs,
  validatePermutationInputBindings
} from './permutation-inference-kernels';
import {PERMUTATION_RANDOM_WGSL} from '../../analysis-core/kernels/permutation-random';
import {
  getAlternativeMultiplier,
  getExceedanceCountWGSL,
  resolvePermutationAlternative,
  resolveStopAfterExceedances
} from './permutation-alternative';
import {
  getGPUPermutationParameterValues,
  MAXIMUM_PERMUTATION_COUNT,
  type GPUPermutationSettings
} from './permutation-parameters';
import {PHILOX_PURPOSES} from '../../analysis-core/kernels/philox-random';
import {snapshotLocalPermutationProps} from './permutation-construction';
import {getPermutationWeightsLossChecks} from './permutation-weights-loss';
import {getWeightsLossSources} from '../spatial-weights/spatial-weights-loss';
import {PERMUTATION_SIGNIFICANCE_WGSL} from './permutation-significance';
import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import type {GPUFloat32OrUint32Values} from '../spatial-weights/float32-values';
import {
  getGPUSpatialWeightsOrChunksViews,
  getGPUSpatialWeightsChunks,
  type GPUChunkedSpatialWeights
} from '../spatial-weights/gpu-chunked-spatial-weights';

const OPERATION = 'GPULocalPermutationTest';

// Compare the source bits so subnormals remain distinct and signed zeros are equal.
const OBSERVATION_BITS_WGSL = /* wgsl */ `
fn getObservationBits(value: f32) -> u32 {
  let bits = bitcast<u32>(value);
  return select(bits, 0u, (bits & 0x7fffffffu) == 0u);
}`;

// Splitting sqrt(first)*sqrt(second) alone is insufficient: Metal can reassociate
// it into sqrt(first*second). Keep the floating product bounded using frexp and
// combine the integer exponents separately, including negative odd exponents.
const GEOMETRIC_MEAN_WGSL = /* wgsl */ `
fn getPermutationGeometricMean(first: f32, second: f32) -> f32 {
  if (!(first > 0.0) || !(second > 0.0) || !isFiniteFloat(first) || !isFiniteFloat(second)) {
    return 0.0;
  }
  let firstParts = frexp(first);
  let secondParts = frexp(second);
  let exponent = firstParts.exp + secondParts.exp;
  let oddExponent = exponent & 1i;
  let halfExponent = (exponent - oddExponent) / 2i;
  let mantissaProduct = firstParts.fract * secondParts.fract * select(1.0, 2.0, oddExponent != 0i);
  return ldexp(sqrt(mantissaProduct), halfExponent);
}`;

/** Bounds fixed split-column preparation, published scans/sort, classification and status nodes. */
const LOCAL_PERMUTATION_FIXED_COMMAND_NODE_ALLOWANCE = 256;

/** Philox counter word `c` that tags local conditional-permutation draws. @internal */
export const LOCAL_PERMUTATION_RANDOM_TAG = PHILOX_PURPOSES.localPermutationTest.id;

/** `exceedances` value of a row that was not tested. */
export const GPU_LOCAL_PERMUTATION_NOT_TESTED = 0xffffffff;

/** Largest supported compile-time `maximumNeighbors`. */
export const GPU_LOCAL_PERMUTATION_MAXIMUM_NEIGHBORS = 64;

/**
 * Largest `maximumNeighbors` accepted when a caller opts in to a larger compile-time scratch (for
 * distance-band topologies). The per-draw swap lookup is linear in the slot count, so cost grows
 * quadratically with this value; the default tier stays 64.
 */
export const GPU_LOCAL_PERMUTATION_EXTENDED_MAXIMUM_NEIGHBORS = 512;

/**
 * A local statistic tested by {@link GPULocalPermutationTest}.
 *
 * - `'localMoran'`, `'localGeary'`, `'localG'`, `'localGStar'`: univariate (`values`).
 * - `'localBivariateMoran'` (esda `Moran_Local_BV`): `I_i = (n-1) c^x_i sum_j w_ij c^y_j / sqrt(SS_x SS_y)`;
 *   `secondValues` is the permuted variable.
 * - `'localLeeL'` (esda `Spatial_Pearson_Local`): `L_i = n (sum_j w_ij c^x_j)(sum_j w_ij c^y_j) /
 *   sqrt(SS_x SS_y)`; both variables are drawn together (a drawn row supplies its `x` and `y`).
 * - `'localJoinCount'` (esda `Join_Counts_Local`): `LJC_i = x_i sum_j x_j` over binary `values`.
 * - `'localBivariateJoinCount'` (esda `Join_Counts_Local_BV`): the count selected by `joinCase`.
 */
export type GPULocalPermutationStatistic =
  | 'localMoran'
  | 'localGeary'
  | 'localG'
  | 'localGStar'
  | 'localBivariateMoran'
  | 'localLeeL'
  | 'localJoinCount'
  | 'localBivariateJoinCount';

/**
 * Bivariate local join count case (Anselin and Li 2019; esda `Join_Counts_Local_BV`):
 * `'BJC'` (no colocation) counts neighbors `j` with `x_j = 0, y_j = 1` for a focus with `x_i = 1,
 * y_i = 0`; `'CLC'` (co-location) counts neighbors with `x_j = y_j = 1` for a focus with `x_i =
 * y_i = 1`.
 */
export type GPULocalJoinCountCase = 'BJC' | 'CLC';

/**
 * Values of the optional `classes` output for `'localGeary'` (Anselin 2019, esda `Geary_Local`
 * `labs`, with `0` for esda's NaN).
 */
export const GPU_LOCAL_GEARY_CLASS = {
  /** Not tested, not an analysis row, or `c_i`/`x_i` exactly at the mean (esda NaN). */
  undefined: 0,
  /** Positive association (`c_i` below its mean), significant, `x_i` above the mean (esda 1). */
  highHigh: 1,
  /** Positive association, significant, `x_i` below the mean (esda 2). */
  lowLow: 2,
  /** Negative association: significant with `c_i` above its mean (esda 3, "other"). */
  negativeAssociation: 3,
  /** Not significant (esda 4). */
  notSignificant: 4
} as const;

/** Per-statistic WGSL: the per-draw terms, the row term and the data it needs. @internal */
type LocalStatisticSpec = {
  centerX: boolean;
  centerY: boolean;
  /** Needs `secondValues`. */
  bivariate: boolean;
  /** Counts joins: binary weights, rows with a zero count are not tested. */
  joinCount: boolean;
  /** WGSL of the first lag's per-draw term in `fx, fy, dx, dy` (focus and drawn x, y). */
  drawnA: string;
  /** WGSL of the second lag's per-draw term (Lee's L only). */
  drawnB?: string;
  /** WGSL of the row term in `fx, fy, lagA, lagB`; the statistic up to a positive per-row constant (for G only with non-negative data; negative data is rejected). */
  term: string;
};

/** Resolves the WGSL pieces of a statistic. @internal */
export function getLocalStatisticSpec(
  statistic: GPULocalPermutationStatistic,
  joinCase?: GPULocalJoinCountCase
): LocalStatisticSpec {
  const univariate = {bivariate: false, joinCount: false, centerY: true, centerX: false};
  switch (statistic) {
    case 'localMoran':
      return {...univariate, centerX: true, drawnA: 'dx', term: 'fx * lagA'};
    case 'localGeary':
      return {...univariate, centerX: true, drawnA: '(fx - dx) * (fx - dx)', term: 'lagA'};
    case 'localG':
      return {...univariate, drawnA: 'dx', term: 'lagA'};
    case 'localGStar':
      return {...univariate, drawnA: 'dx', term: 'lagA + fx'};
    case 'localBivariateMoran':
      return {
        ...univariate,
        centerX: true,
        bivariate: true,
        drawnA: 'dy',
        term: 'fx * lagA'
      };
    case 'localLeeL':
      return {
        ...univariate,
        centerX: true,
        bivariate: true,
        drawnA: 'dx',
        drawnB: 'dy',
        term: 'lagA * lagB'
      };
    case 'localJoinCount':
      return {
        ...univariate,
        joinCount: true,
        drawnA: 'isOne(dx)',
        term: 'isOne(fx) * lagA'
      };
    case 'localBivariateJoinCount':
      return joinCase === 'BJC'
        ? {
            ...univariate,
            joinCount: true,
            bivariate: true,
            centerY: false,
            drawnA: '(1.0 - isOne(dx)) * isOne(dy)',
            term: 'isOne(fx) * (1.0 - isOne(fy)) * lagA'
          }
        : {
            ...univariate,
            joinCount: true,
            bivariate: true,
            centerY: false,
            drawnA: 'isOne(dx) * isOne(dy)',
            term: 'isOne(fx) * isOne(fy) * lagA'
          };
    default:
      // The constructor rejects unknown statistics before any spec is resolved.
      throw new Error(`local-permutation-test statistic ${String(statistic)} is not supported`);
  }
}

/** Caller-owned outputs of {@link GPULocalPermutationTest}. */
export type GPULocalPermutationTestOutput = {
  /** Exact uint32 number of analyzed rows. */
  analysisCount?: GraphDataView<'uint32'>;
  /**
   * Caller-owned exceedance count `M` per row (numerator of the pseudo p-value; see
   * {@link GPUInferenceAlternative}), or `GPU_LOCAL_PERMUTATION_NOT_TESTED`.
   */
  exceedances: GraphDataView<'uint32'>;
  /** Caller-owned pseudo p-value `min(m (exceedances + 1), P + 1) / (P + 1)` per row (`m` is 2 for `'two-sided'`, else 1), quiet NaN if not tested. These are the unadjusted p-values; `adjustedPValues` holds the multiple-testing adjusted ones. */
  pseudoPValues: GraphDataView<'float32'>;
  /** Optional caller-owned observed local statistic per row (esda scaling), NaN if not tested. */
  observed?: GraphDataView<'float32'>;
  /** Optional caller-owned mask: 1 when the pseudo p-value is significant, else 0. */
  significant?: GraphDataView<'uint32'>;
  /**
   * `'localGeary'` only: optional caller-owned `GPU_LOCAL_GEARY_CLASS` code per row. A row is
   * classified by whether its local Geary value lies below (positive association) or above
   * (negative association) the mean of the local Geary values over the analysis rows, whether it
   * is significant (`p <= level`, or the adjusted p-value for `multipleTesting`) and, for positive
   * association, whether `x_i` is above (high-high) or below (low-low) the mean (esda
   * `Geary_Local(labels=True)`). The chosen `alternative` tests a row's conditional reference
   * distribution, while the association label compares local values across rows. A one-sided
   * tail therefore does not guarantee that any association class is absent.
   */
  classes?: GraphDataView<'uint32'>;
  /**
   * `'localBivariateMoran'` only: optional caller-owned quadrant per row (esda `Moran_Local_BV.q`,
   * PySAL scheme): 1 high-high, 2 low-high, 3 low-low, 4 high-low in (`x_i`, spatial lag of `y`),
   * 0 for rows that are not analyzed. The quadrant is not gated by significance.
   */
  quadrants?: GraphDataView<'uint32'>;
  /**
   * Optional caller-owned adjusted p-value per row for `multipleTesting` (`'none'` copies the
   * pseudo p-value), NaN if not tested. Must not alias `pseudoPValues`.
   */
  adjustedPValues?: GraphDataView<'float32'>;
  /**
   * Optional caller-owned permutation count `L` per row (uint32): the permutations the row used.
   * `P` for a row that did not stop, the stopping index for a row that did (see
   * `stopAfterExceedances`), `GPU_LOCAL_PERMUTATION_NOT_TESTED` for a row that was not tested.
   * Available for fixed-count and early-stopping runs.
   */
  permutationCounts?: GraphDataView<'uint32'>;
  /** Optional caller-owned one-row uint32 output: the number of islands among the included rows. */
  islandCount?: GraphDataView<'uint32'>;
  /** Optional diagnostic scalars and the required final capacity flag. */
  status: GPUPermutationCauseStatus & {
    /** At least one analyzed row exceeded maximumNeighbors; cleared on every submission. */
    neighborOverflow?: GraphDataView<'uint32'>;
    /** One if an analyzed row exceeds `maximumNeighbors`. */
    overflow: NonNullable<GPUPermutationCauseStatus['overflow']>;
    /**
     * One if the analysis population is nonempty, every eligible row was tested, and there was
     * no weights loss, invalid setting, neighbor-capacity loss or rejected value. A nonempty
     * population entirely untested by design is complete when no failure occurred.
     */
    complete?: GPUPermutationCauseStatus['complete'];
    /**
     * Optional caller-owned one-row uint32 output: the number of analysis rows with a negative
     * value, which `'localG'` and `'localGStar'` reject (G is defined for non-negative data).
     * When it is nonzero no row is tested (`exceedances` is `GPU_LOCAL_PERMUTATION_NOT_TESTED`,
     * every p-value and `observed` is NaN). Written as 0 for other statistics.
     */
    invalidCount?: GPUPermutationCauseStatus['invalidCount'];
  };
};

/**
 * Properties for {@link GPULocalPermutationTest}.
 *
 * Per-frame (no rebuild or recompile): the contents of `weights`, `values`, `mask` and
 * `parameters` (seed, permutation count, significance level). Compile-time: the row count, slot
 * capacity, `statistic`, `maximumPermutations`, `maximumNeighbors`, `alternative`, `islands`,
 * `multipleTesting` and which optional views exist.
 */
export type GPULocalPermutationTestProps = {
  /** Prefix for generated node and transient IDs. Defaults to `'local-permutation-test'`. */
  id?: string;
  /**
   * Square spatial weights; each row's slot order assigns the drawn values to weights. Chunked
   * weights (`GPUChunkedSpatialWeights`) run each weights-reading kernel once per row chunk, so no
   * single storage binding has to hold the whole matrix. Not available for lens replay.
   */
  weights: GPUSpatialWeights | GPUChunkedSpatialWeights;
  /**
   * Analysis values, one per row, `float32` or `uint32` (converted to f32 by one node, exact below
   * 2^24). Rows with a non-finite value are excluded.
   */
  values: GPUFloat32OrUint32Values;
  /**
   * Second variable `y`, one per row. Required by `'localBivariateMoran'`, `'localLeeL'` and
   * `'localBivariateJoinCount'` (rows with a non-finite `y` are excluded), rejected otherwise. It is
   * the permuted variable of the bivariate Moran and join counts; Lee's L draws `x` and `y`
   * together. `float32` or `uint32`.
   */
  secondValues?: GPUFloat32OrUint32Values;
  /** Optional row selection: nonzero includes the row. */
  mask?: GraphDataView<'uint32'>;
  /** Local statistic. Compile-time. */
  statistic: GPULocalPermutationStatistic;
  /** Join-count case of `'localBivariateJoinCount'`: `'BJC'` or `'CLC'`. Compile-time; required for it. */
  joinCase?: GPULocalJoinCountCase;
  /**
   * Tail of the pseudo p-value (see {@link GPUInferenceAlternative}). Compile-time. Defaults to
   * `'two-sided'`. `'directed'` is esda's legacy default and is anti-conservative (about twice
   * too small under the null); it is kept for parity with older esda output only.
   */
  alternative?: GPUInferenceAlternative;
  /**
   * Treatment of islands (included rows with no positive-weight included neighbor). Compile-time.
   * `'exclude'` (default) removes them from the analysis: NaN outputs, not counted in `n`, the
   * mean or the variance, and not neighbors of other rows. There is no cascade: a row whose only
   * neighbors were islands stays in `n` but has no neighbor and is not tested. `'keep'` (esda)
   * keeps islands in `n` and the moments; their statistic is the formula value with a zero lag
   * (`observed`), but they are never tested (`exceedances` `GPU_LOCAL_PERMUTATION_NOT_TESTED`,
   * p-value NaN).
   */
  islands?: GPUIslandPolicy;
  /**
   * Per-frame uint32 parameters of at least `GPU_PERMUTATION_PARAMETER_LENGTH` elements written with
   * `getGPUPermutationParameterValues`.
   */
  parameters: GraphDataView<'uint32'>;
  /** Upper bound of the per-frame permutation count, at most 2^20. Compile-time. */
  maximumPermutations: number;
  /**
   * Opt-in Besag-Clifford sequential stopping (Besag and Clifford 1991, Biometrika 78(2)): an
   * integer `h` in `[1, maximumPermutations]`. Each row consumes its permutations in index order
   * and stops at the first `L` whose exceedance count (the count the p-value uses, for the chosen
   * `alternative`) reaches `h`; then `pseudoPValues` is `min(1, m h / L)` with `m` the alternative's
   * multiplier (2 for `'two-sided'`, else 1), `exceedances` is `h` and `L` is reported in
   * `output.permutationCounts`. A row that never reaches `h` runs all `P` permutations and keeps
   * the standard `min(m (M + 1), P + 1) / (P + 1)`, so with `h > P` the result equals the
   * unstopped one bit for bit. The Philox stream of permutation `p` is unchanged, so `L` and the
   * p-value do not depend on the dispatch shape. Saves work for rows that are clearly not
   * extreme; typical use is `h` near 10 to 20 with large `P`. Compile-time; omitted (default) runs
   * every permutation and is unchanged. Not supported with `alternative: 'folded'`, whose
   * statistic needs the mean of the full run first.
   */
  stopAfterExceedances?: number;
  /**
   * Largest neighbor count a tested row may have, in `[1, 64]`. Compile-time. Rows with more
   * included neighbors are not tested and set `overflow`. Defaults to 32.
   */
  maximumNeighbors?: number;
  /**
   * Opt in to `maximumNeighbors` up to {@link GPU_LOCAL_PERMUTATION_EXTENDED_MAXIMUM_NEIGHBORS}.
   * Larger scratch costs private memory and quadratic swap lookups per draw.
   */
  extendedNeighborScratch?: boolean;
  /**
   * Optional number of rows per permutation dispatch. Rows are split into consecutive tiles, one
   * dispatch each, with the tile base passed in a runtime uniform. Draw streams are keyed by the
   * global row index, so results are identical for every tile size. Omitted: one dispatch.
   */
  rowTileSize?: number;
  /**
   * Compile-time multiple-testing correction of the pseudo p-values, default `'none'`. The family
   * is every tested row (finite p-value), never a display mask. With a method other than `'none'`,
   * `significant` is `adjustedPValue <= level` and `adjustedPValues` holds the adjusted values;
   * with `'none'`, `significant` is the exact integer comparison `p <= level`. Needs `significant`
   * or `adjustedPValues`. `'directed'` p-values are not super-uniform, so combining them with a
   * correction does not control the error rate.
   */
  multipleTesting?: GPUMultipleTestingMethod;
  /** Caller-owned outputs. */
  output: GPULocalPermutationTestOutput;
};

/** Shared permutation shader inputs, prepared once by the test. @internal */
type LocalPermutationKernelOptions = {
  constantsWGSL: string;
  accessWGSL: string;
  maximumPermutations: number;
  maximumNeighbors: number;
  stopAfter?: number;
  alternative: ReturnType<typeof resolvePermutationAlternative>;
  spec: LocalStatisticSpec;
  neighborLoopWGSL: (action: string) => string;
  slotWeightWGSL: string;
};

/** Generates both consumers of the exact same Philox/Fisher–Yates draw loop. @internal */
export function getLocalPermutationKernelWGSL(
  options: LocalPermutationKernelOptions,
  mode: 'test' | 'replay' = 'test'
): {declarations: string; body: string} {
  const {
    constantsWGSL,
    accessWGSL,
    maximumPermutations,
    maximumNeighbors,
    stopAfter,
    alternative,
    spec,
    neighborLoopWGSL,
    slotWeightWGSL
  } = options;
  const replay = mode === 'replay';
  const sequential = !replay && stopAfter !== undefined;
  const folded = !replay && alternative === 'folded';
  return {
    declarations: `${constantsWGSL}
${accessWGSL}
${getPermutationParameterWGSL(maximumPermutations)}
${PERMUTATION_RANDOM_WGSL}
${sequential ? `const STOP_AFTER_EXCEEDANCES: u32 = ${stopAfter}u;\n` : ''}const RANDOM_TAG: u32 = ${LOCAL_PERMUTATION_RANDOM_TAG}u;

// Value at a virtual shuffle position: a recorded swap, or the position itself.
fn readSwap(
  swapPositions: ptr<function, array<u32, ${maximumNeighbors}>>,
  swapValues: ptr<function, array<u32, ${maximumNeighbors}>>,
  swapCount: u32,
  position: u32
) -> u32 {
  for (var entry = 0u; entry < swapCount; entry++) {
    if ((*swapPositions)[entry] == position) {
      return (*swapValues)[entry];
    }
  }
  return position;
}`,
    body: `let observed = ${replay ? 'bitcast<f32>(replayInfo[replayInfoOffset])' : 'observedRaw[observedRawOffset + index]'};
  // The permutation count is never clamped: an invalid one leaves every row untested.
  // Join counts test only rows with at least one join (esda sets the other p-values to NaN).
  if (!isFiniteFloat(observed) || !isPermutationCountValid() || !isPermutationSignificanceValid()${spec.joinCount ? ' || observed == 0.0' : ''}) {
    ${replay ? '' : `exceedances[exceedancesOffset + index] = NOT_TESTED;${sequential ? '\n    exceedances[exceedancesOffset + ROWS + index] = NOT_TESTED;' : ''}`}
    return;
  }
  let position = rowPositions[rowPositionsOffset + index];
  let others = rowPositions[rowPositionsOffset + ROWS] - 1u;
  let fx = getX(position);
  let fy = getY(position);
  let permutations = readValidPermutationCount();${sequential ? '\n  var permutationsRun = permutations;' : ''}
  let key = readSeedKey();
  ${
    replay
      ? ''
      : `var greater = 0u;
  var lesser = 0u;
  var folded = 0u;
  var total = 0.0;
  var mean = 0.0;`
  }
  // The row's active neighbor weights in slot order, read once: a permutation only reassigns
  // values to slots, so the per-draw work is the random draw and one value gather, not four
  // CSR gathers (offsets, neighbor, neighbor position, weight) per slot per permutation.
  var slotWeights: array<f32, ${maximumNeighbors}>;
  var neighborTotal = 0u;
  ${neighborLoopWGSL(`if (neighborTotal < MAXIMUM_NEIGHBORS) {
      slotWeights[neighborTotal] = ${slotWeightWGSL};
      neighborTotal++;
    }`)}
  // Islands (kept) and rows that cannot draw k distinct others are not tested.
  if (neighborTotal == 0u || neighborTotal > others) {
    ${replay ? '' : `exceedances[exceedancesOffset + index] = NOT_TESTED;${sequential ? '\n    exceedances[exceedancesOffset + ROWS + index] = NOT_TESTED;' : ''}`}
    return;
  }
  ${
    replay
      ? ''
      : `// 'folded' needs the simulated mean first: sweep 0 sums, sweep 1 counts (same deterministic stream).
  for (var sweep = 0u; sweep < ${folded ? 2 : 1}u; sweep++) {`
  }
  for (var permutation = 0u; permutation < permutations; permutation++) {
    var stream = createPhiloxStream(key, index, permutation, RANDOM_TAG);
    var swapPositions: array<u32, ${maximumNeighbors}>;
    var swapValues: array<u32, ${maximumNeighbors}>;
    var swapCount = 0u;
    var lagA = 0.0;
    var lagB = 0.0;
    for (var drawn = 0u; drawn < neighborTotal; drawn++) {
      // Partial Fisher-Yates over the other analysis rows' virtual positions [0, others).
      let pick = drawn + nextPhiloxBelow(&stream, others - drawn);
      let chosen = readSwap(&swapPositions, &swapValues, swapCount, pick);
      if (pick != drawn) {
        let displaced = readSwap(&swapPositions, &swapValues, swapCount, drawn);
        var entry = 0u;
        loop {
          if (entry == swapCount || swapPositions[entry] == pick) {
            break;
          }
          entry++;
        }
        swapPositions[entry] = pick;
        swapValues[entry] = displaced;
        swapCount = max(swapCount, entry + 1u);
      }
      let drawnPosition = chosen + select(0u, 1u, chosen >= position);
      let dx = getX(drawnPosition);
      let dy = getY(drawnPosition);
      lagA += slotWeights[drawn] * getDrawnA(fx, fy, dx, dy);
      ${spec.drawnB ? 'lagB += slotWeights[drawn] * getDrawnB(fx, fy, dx, dy);' : ''}
    }
    let simulated = getLocalTerm(fx, fy, lagA, lagB);
    ${
      replay
        ? 'nullDistribution[nullDistributionOffset + permutation] = simulated;'
        : folded
          ? `if (sweep == 0u) {
      total += simulated;
    } else {
      folded += select(0u, 1u, abs(simulated - mean) >= abs(observed - mean));
    }`
          : `greater += select(0u, 1u, simulated >= observed);
    lesser += select(0u, 1u, simulated <= observed);${
      sequential
        ? `
    // Besag-Clifford: stop at the first permutation whose exceedance count reaches the target.
    if (${getExceedanceCountWGSL(alternative)} >= STOP_AFTER_EXCEEDANCES) {
      permutationsRun = permutation + 1u;
      break;
    }`
        : ''
    }`
    }
  }
  ${
    replay
      ? 'replayInfo[replayInfoOffset + 1u] = bitcast<u32>(f32(permutations));'
      : `mean = total / f32(permutations);
  }
  exceedances[exceedancesOffset + index] = ${getExceedanceCountWGSL(alternative)};${sequential ? '\n  exceedances[exceedancesOffset + ROWS + index] = permutationsRun;' : ''}`
  }`
  };
}

/** Prepared views borrowed by a recording-only replay; never separately recomputed. @internal */
type LocalPermutationReplayInputs = {
  kernel: LocalPermutationKernelOptions;
  bindings: readonly WGSLKernelBinding[];
  observedRaw: GraphDataView<'float32'>;
  /** One-row count of negative analysis values, set for `'localG'` and `'localGStar'`: the replay of a rejected test is unavailable, like the live test. */
  negativeCount?: GraphDataView<'uint32'>;
};

const localPermutationReplayInputs = new WeakMap<object, LocalPermutationReplayInputs>();

/** Recording-only state shared with the replay implementation; not a public barrel export. @internal */
export function getLocalPermutationReplayInputs(
  test: object
): LocalPermutationReplayInputs | undefined {
  return localPermutationReplayInputs.get(test);
}

/** Checks compile-time inference settings before a parent reserves scratch. @internal */
export function validateLocalPermutationSettings(
  id: string,
  props: {
    maximumPermutations: number;
    maximumNeighbors?: number;
    extendedNeighborScratch?: boolean;
  }
): void {
  validateCapacity(
    id,
    'maximumPermutations',
    props.maximumPermutations,
    1,
    MAXIMUM_PERMUTATION_COUNT
  );
  validateCapacity(
    id,
    'maximumNeighbors',
    props.maximumNeighbors ?? 32,
    1,
    props.extendedNeighborScratch
      ? GPU_LOCAL_PERMUTATION_EXTENDED_MAXIMUM_NEIGHBORS
      : GPU_LOCAL_PERMUTATION_MAXIMUM_NEIGHBORS
  );
}

/**
 * Conditional-permutation (pseudo p-value) inference for local Moran's I, local Geary (with the
 * optional `classes` output), local Getis-Ord G / G*, local bivariate Moran, Lee's local L and the
 * univariate and bivariate local join counts, all with the same conditional-randomization scheme.
 *
 * Definitions, over the `n` analysis rows:
 * - A row is *included* when its mask is nonzero and its value is finite. An *active slot* of
 *   row `i` has a valid neighbor other than `i`, a positive weight and an included neighbor;
 *   `k_i` is their count (zero-weight slots are not neighbors, are not counted and are never
 *   drawn). An *island* is an included row with `k_i = 0`. Under `islands: 'exclude'` (default)
 *   islands are not analysis rows and every later definition ignores them; under `'keep'` they
 *   stay in `n` and the moments but are never tested. Rows with `k_i > maximumNeighbors` are not
 *   tested and set `overflow`.
 * - Row-standardized weights (`weights.information.transform === 'row'`) are re-standardized over each
 *   row's active slots, so masked, missing or excluded neighbors drop out of the lag instead of
 *   shrinking it toward 0 (identical to the given weights when nothing is dropped). Other
 *   transforms are used as given.
 * - Statistics: local Moran `I_i = (n-1) c_i sum_s w_s c_s / sum c^2` with `c = x - mean`; local
 *   Geary `c_i = n sum_s w_s (c_i - c_s)^2 / sum c^2`; `G_i = sum_s w_s x_s / (sum x - x_i)`;
 *   `G*_i = (x_i + sum_s w_s x_s) / sum x`, that is, a self weight of 1 (esda's `star=True` with
 *   binary weights). The mean is a tree sum with a second-pass correction and `n` is an exact
 *   uint32. The bivariate Moran, Lee's L and the (bivariate) join counts are defined at
 *   {@link GPULocalPermutationStatistic}; join counts use binary weights, test only rows with a
 *   nonzero count and draw the pair `(x, y)` of each drawn row together.
 * - Each permutation draws an ordered sample of `k_i` distinct analysis rows uniformly from the
 *   other `n - 1` (a partial Fisher-Yates shuffle of their compacted positions) and assigns them
 *   to the row's slots in slot order, as esda does. Draws come from Philox 4x32-10 streams keyed
 *   by the seed with counter `(block, row, permutation, tag)`, so they do not depend on the
 *   dispatch shape or on other rows.
 * - Tail counts `g = #{simulated >= observed}`, `l = #{simulated <= observed}` and the
 *   `alternative` define `M` and `p = min(m (M + 1), P + 1) / (P + 1)`; see
 *   {@link GPUInferenceAlternative}. The default `'two-sided'` is `m = 2, M = min(g, l)`, so a
 *   row whose simulations all tie the observed value has `p = 1`. The observed and simulated terms
 *   use the same f32 expression, and positive constant factors are dropped, so the counts are
 *   exact integers, bitwise reproducible for a seed.
 * - The permutation count is never clamped. A per-frame count outside `[1, maximumPermutations]`
 *   leaves every row untested (NaN p-values). An out-of-range count or invalid significance
 *   cutoff sets `invalidInput` if supplied.
 * - `significant`: `p <= level` (exact cross-multiplied integer comparison, no division) for
 *   `multipleTesting: 'none'`, else `adjustedPValue <= level` over the family of all tested rows.
 *
 * - With `stopAfterExceedances` (Besag-Clifford sequential stopping) a row leaves the loop at the
 *   first permutation whose exceedance count reaches the target; see the prop.
 *
 * Cost is `P * sum_i k_i` draws (less with `stopAfterExceedances`). Each row is one invocation looping
 * over the permutations.
 * Root/chunk nonzero overflow or candidateOverflow, or a supplied zero complete certificate,
 * suppresses the whole analysis; separate cause ports retain final/candidate diagnostics.
 * Construction rejects an estimated graph above 32,768 command nodes. The bound is
 * 256 + 3*C + T + 2*L + F + N + K: C chunks, T row tiles, L polarity-aware loss checks,
 * F requested scalar cause-fold passes (seven same-cause inputs per pass, at least one clear),
 * N=C+1 when neighborOverflow is requested, otherwise zero. K is zero without complete and
 * ineligibleCount. Otherwise K=C+2 for clear, chunk classification and publication, plus one
 * for a completeness check when complete is supplied. Add two for centered statistics' exact
 * constant-population check, or one for Getis–Ord's exact nonzero count.
 * Compile-time maximumPermutations is at most MAXIMUM_PERMUTATION_COUNT = 1,048,576 draws per submission.
 */
export class GPULocalPermutationTest implements GPUCommandNodeProducer {
  /** Prefix for every node and transient ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: GPULocalPermutationTestProps;
  /** Conservative bound including published primitives and all row tiles. */
  readonly estimatedCommandNodeCount: number;

  constructor(props: GPULocalPermutationTestProps) {
    props = snapshotLocalPermutationProps(props, [
      'id',
      'weights',
      'values',
      'secondValues',
      'mask',
      'statistic',
      'joinCase',
      'alternative',
      'islands',
      'parameters',
      'maximumPermutations',
      'stopAfterExceedances',
      'maximumNeighbors',
      'extendedNeighborScratch',
      'rowTileSize',
      'multipleTesting',
      'output'
    ]);
    const id = props.id ?? 'local-permutation-test';
    this.id = id;
    this.props = props;
    const rows = validatePermutationInputs({
      ...props,
      analysisCount: props.output.analysisCount,
      islandCount: props.output.islandCount,
      id,
      operation: OPERATION
    });
    if (
      ![
        'localMoran',
        'localGeary',
        'localG',
        'localGStar',
        'localBivariateMoran',
        'localLeeL',
        'localJoinCount',
        'localBivariateJoinCount'
      ].includes(props.statistic)
    ) {
      throw new Error(`${id} unknown statistic ${props.statistic}`);
    }
    if (props.statistic === 'localBivariateJoinCount') {
      if (props.joinCase !== 'BJC' && props.joinCase !== 'CLC') {
        throw new Error(`${id} localBivariateJoinCount requires joinCase 'BJC' or 'CLC'`);
      }
    } else if (props.joinCase !== undefined) {
      throw new Error(`${id} joinCase applies to localBivariateJoinCount only`);
    }
    const {bivariate, centerX, joinCount} = getLocalStatisticSpec(props.statistic, props.joinCase);
    if (bivariate && !props.secondValues) {
      throw new Error(`${id} ${props.statistic} requires secondValues`);
    }
    if (!bivariate && props.secondValues) {
      throw new Error(`${id} ${props.statistic} does not take secondValues`);
    }
    if (props.output.classes) {
      if (props.statistic !== 'localGeary') {
        throw new Error(`${id} classes applies to localGeary only`);
      }
      validateAnalysisIndexView(props.output.classes, `${id} classes`);
    }
    if (props.output.quadrants) {
      if (props.statistic !== 'localBivariateMoran') {
        throw new Error(`${id} quadrants applies to localBivariateMoran only`);
      }
      validateAnalysisIndexView(props.output.quadrants, `${id} quadrants`);
    }
    resolveStopAfterExceedances(
      id,
      props.stopAfterExceedances,
      resolvePermutationAlternative(id, props.alternative),
      props.maximumPermutations
    );
    if (props.output.permutationCounts) {
      validateAnalysisIndexView(props.output.permutationCounts, `${id} permutationCounts`);
    }
    resolveGPUIslandPolicy(id, props.islands);
    if (props.rowTileSize !== undefined) validateCapacity(id, 'rowTileSize', props.rowTileSize);
    const chunks = getGPUSpatialWeightsChunks(props.weights);
    const tileCount = chunks.reduce(
      (total, chunk) =>
        total +
        Math.ceil(chunk.rowCount / Math.min(props.rowTileSize ?? chunk.rowCount, chunk.rowCount)),
      0
    );
    // Each polarity-aware check adds preparation and aggregate-status passes. Cause
    // writers fold seven same-cause inputs per pass, including a clear for no inputs.
    const lossViewCount = getPermutationWeightsLossChecks(props.weights).length;
    const causeSources = getWeightsLossSources([props.weights], id, true);
    const causeNodeCount =
      (props.output.status.weightsOverflow
        ? Math.max(1, Math.ceil(causeSources.overflow.length / 7))
        : 0) +
      (props.output.status.candidateOverflow
        ? Math.max(1, Math.ceil(causeSources.candidateOverflow.length / 7))
        : 0) +
      (props.output.status.invalidInput ? 1 : 0);
    const {complete, ineligibleCount} = props.output.status;
    const eligibilityNodeCount =
      complete || ineligibleCount
        ? chunks.length + 2 + Number(Boolean(complete)) + (centerX ? 2 : joinCount ? 0 : 1)
        : 0;
    this.estimatedCommandNodeCount =
      LOCAL_PERMUTATION_FIXED_COMMAND_NODE_ALLOWANCE +
      3 * chunks.length +
      tileCount +
      2 * lossViewCount +
      causeNodeCount +
      (props.output.status.neighborOverflow ? chunks.length + 1 : 0) +
      eligibilityNodeCount;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);

    validateLocalPermutationSettings(id, props);
    validateAnalysisIndexView(props.output.exceedances, `${id} exceedances`);
    validateSinglePackedView(props.output.pseudoPValues, ['float32'], `${id} pseudoPValues`);
    if (props.output.observed) {
      validateSinglePackedView(props.output.observed, ['float32'], `${id} observed`);
    }
    if (props.output.significant) {
      validateAnalysisIndexView(props.output.significant, `${id} significant`);
    }
    if (props.output.adjustedPValues) {
      validateSinglePackedView(props.output.adjustedPValues, ['float32'], `${id} adjustedPValues`);
    }
    for (const [name, view] of [
      ['exceedances', props.output.exceedances],
      ['permutationCounts', props.output.permutationCounts],
      ['pseudoPValues', props.output.pseudoPValues],
      ['observed', props.output.observed],
      ['significant', props.output.significant],
      ['adjustedPValues', props.output.adjustedPValues],
      ['classes', props.output.classes],
      ['quadrants', props.output.quadrants]
    ] as const) {
      if (view && view.length !== rows) {
        throw new Error(`${id} ${name} length must equal the weights row count`);
      }
    }
    const method = resolveGPUMultipleTestingMethod(id, props.multipleTesting);
    const {significant, adjustedPValues, classes} = props.output;
    if (method !== 'none' && !significant && !adjustedPValues && !classes) {
      throw new Error(`${id} multipleTesting requires significant or adjustedPValues`);
    }
    validateRequirement(
      id,
      Boolean(props.output.status.overflow),
      'output.status.overflow is required'
    );
    validatePermutationCauseStatus(id, props.output.status);
    validateDisjointWritableViews(id, {...props.output, status: undefined, ...props.output.status});
    validateGraphOutputsDisjointFromInputs(
      id,
      [
        props.output.exceedances,
        props.output.analysisCount,
        props.output.permutationCounts,
        props.output.pseudoPValues,
        props.output.observed,
        props.output.significant,
        props.output.adjustedPValues,
        props.output.classes,
        props.output.quadrants,
        props.output.islandCount,
        ...Object.values(props.output.status)
      ],
      [
        ...getGPUSpatialWeightsOrChunksViews(props.weights, true),
        props.values,
        props.secondValues,
        props.mask,
        props.parameters,
        props.weights.status?.overflow
      ]
    );
  }

  /**
   * Packs and validates per-frame settings against this test's `maximumPermutations`; throws
   * when `permutationCount` exceeds it. The kernels never clamp the count.
   */
  getParameterValues(settings: GPUPermutationSettings): Uint32Array {
    return getGPUPermutationParameterValues(settings, {
      maximumPermutations: this.props.maximumPermutations
    });
  }

  /** Describes how the p-values of a run with `settings` were produced, for legends. */
  getInferenceMetadata(settings: GPUPermutationSettings): GPUPermutationInferenceMetadata {
    // Validates the seed, the permutation count and the significance level.
    const packed = this.getParameterValues(settings);
    const keep = resolveGPUIslandPolicy(this.id, this.props.islands) === 'keep';
    const maximumNeighbors = this.props.maximumNeighbors ?? 32;
    return {
      alternative: resolvePermutationAlternative(this.id, this.props.alternative),
      requestedPermutationCount: packed[2],
      stoppingRule:
        this.props.stopAfterExceedances === undefined
          ? {method: 'fixed-count'}
          : {method: 'besag-clifford', stopAfterExceedances: this.props.stopAfterExceedances},
      pValueConstruction:
        resolvePermutationAlternative(this.id, this.props.alternative) === 'two-sided'
          ? 'doubled-minimum-tail'
          : 'upper-tail-count',
      seed: packed[0] + packed[1] * 2 ** 32,
      multipleTesting: resolveGPUMultipleTestingMethod(this.id, this.props.multipleTesting),
      significanceLevel: new Float32Array(packed.buffer, packed.byteOffset + 12, 1)[0],
      testedRowsDefinition:
        `included rows with finite observed statistics and 1 to ${maximumNeighbors} ` +
        'positive-weight neighbors among the analysis rows, with enough distinct other rows to draw for every neighbor slot' +
        (getLocalStatisticSpec(this.props.statistic, this.props.joinCase).joinCount
          ? ', and a positive observed join count'
          : ', and a finite positive normalization denominator') +
        (keep ? ' (islands are kept in n but untested)' : ' (initial islands are excluded)')
    };
  }

  /** Returns the permutation-test nodes in dependency order. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {weights, parameters, statistic, maximumPermutations} = props;
    validateGraphViewsBelongToGraph(id, graph, [
      ...getGPUSpatialWeightsOrChunksViews(weights, true),
      weights.status?.overflow,
      props.values,
      props.secondValues,
      props.mask,
      parameters,
      props.output.exceedances,
      props.output.analysisCount,
      props.output.permutationCounts,
      props.output.pseudoPValues,
      props.output.observed,
      props.output.significant,
      props.output.adjustedPValues,
      props.output.classes,
      props.output.quadrants,
      props.output.islandCount,
      ...Object.values(props.output.status)
    ]);
    validatePermutationInputBindings(graph, {...props, id, operation: OPERATION}, [
      props.output.exceedances,
      props.output.analysisCount,
      props.output.permutationCounts,
      props.output.pseudoPValues,
      props.output.observed,
      props.output.significant,
      props.output.adjustedPValues,
      props.output.classes,
      props.output.quadrants,
      props.output.islandCount,
      ...Object.values(props.output.status)
    ]);
    if (
      getLocalStatisticSpec(statistic, props.joinCase).bivariate ||
      props.stopAfterExceedances !== undefined
    ) {
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        'two-column local inference scratch',
        props.values.length * 8,
        'reduce rows or request larger device bindings'
      );
    }
    const rows = props.values.length;
    const alternative = resolvePermutationAlternative(id, props.alternative);
    const multiplier = getAlternativeMultiplier(alternative);
    const stopAfter = props.stopAfterExceedances;
    const sequential = stopAfter !== undefined;
    const keepIslands = resolveGPUIslandPolicy(id, props.islands) === 'keep';
    const method = resolveGPUMultipleTestingMethod(id, props.multipleTesting);
    const maximumNeighbors = props.maximumNeighbors ?? 32;
    const spec = getLocalStatisticSpec(statistic, props.joinCase);
    const bivariate = spec.bivariate;
    const inputs = getPermutationInputNodes<Parameters>(graph, {
      ...props,
      analysisCount: props.output.analysisCount,
      islandCount: props.output.islandCount,
      id: `${id}-inputs`,
      operation: OPERATION,
      centerX: spec.centerX,
      centerY: spec.centerY
    });
    const nodes = inputs.nodes;
    const {rowPositions, compactX, compactY, totals} = inputs;
    const chunkWeights = inputs.chunks;
    const isWholeWeights = chunkWeights.length === 1 && chunkWeights[0].rowCount === rows;
    const effectiveWeights = inputs.weights;
    const observedRaw = createTransientView(graph, `${id}-observed-raw`, 'float32', rows);
    // Bivariate statistics read (x, y) pairs from one interleaved view: the permutation kernel
    // would otherwise exceed the eight storage buffers of a compute stage.
    const pairs = bivariate
      ? createTransientView(graph, `${id}-pairs`, 'float32', 2 * rows)
      : undefined;
    const dataBinding: WGSLKernelBinding = pairs
      ? {name: 'pairs', view: pairs, type: 'f32', access: 'read'}
      : {name: 'compactX', view: compactX, type: 'f32', access: 'read'};
    const getConstantsWGSL = (capacity?: number) => `const ROWS: u32 = ${rows}u;
${capacity === undefined ? '' : `const CAPACITY: u32 = ${capacity}u;\n`}const INVALID_POSITION: u32 = ${PERMUTATION_INVALID_POSITION}u;
const MAXIMUM_NEIGHBORS: u32 = ${maximumNeighbors}u;
const NOT_TESTED: u32 = ${GPU_LOCAL_PERMUTATION_NOT_TESTED}u;
${PERMUTATION_FLOAT_WGSL}
// A binary join-count variable: exactly 1 is a join, anything else is 0.
fn isOne(value: f32) -> f32 {
  return select(0.0, 1.0, value == 1.0);
}
// The statistic up to a positive per-row constant; identical for observed and simulated terms.
fn getLocalTerm(fx: f32, fy: f32, lagA: f32, lagB: f32) -> f32 {
  return ${spec.term};
}
// Per-draw terms of the weighted lags, from the focus (fx, fy) and the drawn row (dx, dy).
fn getDrawnA(fx: f32, fy: f32, dx: f32, dy: f32) -> f32 {
  return ${spec.drawnA};
}
fn getDrawnB(fx: f32, fy: f32, dx: f32, dy: f32) -> f32 {
  return ${spec.drawnB ?? '0.0'};
}`;
    const constantsWGSL = getConstantsWGSL(chunkWeights[0].weights.neighbors.length);
    const rowConstantsWGSL = getConstantsWGSL();
    // Reads the compacted x and y of a position (y is 0 for univariate statistics).
    const accessWGSL = pairs
      ? `fn getX(position: u32) -> f32 { return pairs[pairsOffset + 2u * position]; }
fn getY(position: u32) -> f32 { return pairs[pairsOffset + 2u * position + 1u]; }`
      : `fn getX(position: u32) -> f32 { return compactX[compactXOffset + position]; }
fn getY(position: u32) -> f32 { return 0.0 * f32(position); }`;
    // Join counts are counts of neighbors: binary weights, as esda.
    const slotWeightWGSL = spec.joinCount ? '1.0' : 'weight';
    // Active slots of row `index` whose neighbor is an analysis row (the shared neighbor definition).
    const getNeighborLoopWGSL = (rowStart?: string) => (action: string) =>
      getGPUSpatialWeightsNeighborLoopWGSL(
        'rowPositions[rowPositionsOffset + neighbor] != INVALID_POSITION',
        action,
        'index',
        rowStart
      );
    const neighborLoopWGSL = getNeighborLoopWGSL();
    const kernelOptions = {
      constantsWGSL,
      accessWGSL,
      maximumPermutations,
      maximumNeighbors,
      stopAfter,
      alternative,
      spec,
      neighborLoopWGSL,
      slotWeightWGSL
    };
    if (isWholeWeights) {
      localPermutationReplayInputs.set(this, {
        kernel: kernelOptions,
        bindings: [
          {name: 'offsets', view: chunkWeights[0].weights.offsets, type: 'u32', access: 'read'},
          {name: 'neighbors', view: chunkWeights[0].weights.neighbors, type: 'u32', access: 'read'},
          {name: 'weights', view: effectiveWeights, type: 'f32', access: 'read'},
          {name: 'rowPositions', view: rowPositions, type: 'u32', access: 'read'},
          dataBinding,
          {name: 'parameters', view: parameters, type: 'u32', access: 'read'}
        ],
        observedRaw
      });
    }
    const weightsLosses = getPermutationWeightsLossChecks(weights);
    const weightsIncomplete = weightsLosses.length
      ? createTransientView(graph, `${id}-weights-incomplete`, 'uint32', 1)
      : undefined;
    // Sequential stopping: the permute kernel already binds eight storage buffers, so it writes the
    // exceedance count and the permutation count into one transient (count at `index`, permutation
    // count at `ROWS + index`) that a following node splits into the two per-row views.
    const permuteResults = sequential
      ? createTransientView(graph, `${id}-permute-results`, 'uint32', 2 * rows)
      : undefined;
    const permutationCounts = sequential
      ? (props.output.permutationCounts ??
        createTransientView(graph, `${id}-permutation-counts`, 'uint32', rows))
      : undefined;

    nodes.push(
      createFillNode<Parameters>(graph, {
        id: `${id}-overflow-clear`,
        operation: OPERATION,
        view: props.output.status.overflow,
        type: 'u32',
        value: '0u',
        componentCount: 1
      })
    );
    for (const [lossIndex, {view: weightsOverflow, incompleteWhen}] of weightsLosses.entries()) {
      // Fold provided flags and certificates separately from this test's capacity status.
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-weights-overflow${lossIndex === 0 ? '' : `-${lossIndex}`}`,
          operation: OPERATION,
          variant: 'weights-overflow',
          bindings: [
            {name: 'weightsOverflow', view: weightsOverflow, type: 'u32', access: 'read'},
            {
              name: 'overflow',
              view: weightsIncomplete!,
              type: 'atomic<u32>',
              access: 'read_write'
            }
          ],
          invocationCount: 1,
          body:
            lossIndex === 0
              ? `atomicStore(&overflow[overflowOffset], u32(weightsOverflow[weightsOverflowOffset] ${incompleteWhen} 0u));`
              : `if (weightsOverflow[weightsOverflowOffset] ${incompleteWhen} 0u) {
    atomicMax(&overflow[overflowOffset], 1u);
  }`
        })
      );
    }
    if (pairs) {
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-pairs`,
          operation: OPERATION,
          variant: 'pairs',
          bindings: [
            {name: 'compactX', view: compactX, type: 'f32', access: 'read'},
            {name: 'compactY', view: compactY, type: 'f32', access: 'read'},
            {name: 'pairs', view: pairs, type: 'f32', access: 'read_write'}
          ],
          invocationCount: rows,
          body: `pairs[pairsOffset + 2u * index] = compactX[compactXOffset + index];
  pairs[pairsOffset + 2u * index + 1u] = compactY[compactYOffset + index];`
        })
      );
    }
    nodes.push(
      createPermutationOverflowResetNode(graph, {
        id,
        operation: OPERATION,
        overflow: props.output.status.overflow
      }),
      ...chunkWeights.map((chunk, chunkIndex) => {
        const chunkIdSuffix = isWholeWeights ? '' : `-${chunkIndex}`;
        const chunkRowStart = 'WEIGHTS_ROW_START';
        const chunkConstantsWGSL = rowConstantsWGSL;
        const chunkNeighborLoopWGSL = getNeighborLoopWGSL(chunkRowStart);
        const wrapChunkBody = (body: string) => body;
        return createSpatialStatisticsRowNode<Parameters>(graph, {
          rowBase: chunk.rowStart,
          id: `${id}-observed${chunkIdSuffix}`,
          operation: OPERATION,
          variant: 'observed',
          bindings: [
            {name: 'offsets', view: chunk.weights.offsets, type: 'u32', access: 'read'},
            {name: 'neighbors', view: chunk.weights.neighbors, type: 'u32', access: 'read'},
            {name: 'weights', view: chunk.effective, type: 'f32', access: 'read'},
            {name: 'rowPositions', view: rowPositions, type: 'u32', access: 'read'},
            dataBinding,
            {name: 'observedRaw', view: observedRaw, type: 'f32', access: 'read_write'},
            {
              name: 'overflow',
              view: props.output.status.overflow,
              type: 'atomic<u32>',
              access: 'read_write'
            },
            ...(props.output.quadrants
              ? [
                  {
                    name: 'quadrants',
                    view: props.output.quadrants,
                    type: 'u32' as const,
                    access: 'read_write' as const
                  }
                ]
              : [])
          ],
          invocationCount: isWholeWeights ? rows : chunk.rowCount,
          declarations: `${chunkConstantsWGSL}
${accessWGSL}`,
          body: wrapChunkBody(`var raw = getQuietNaN(index);
  var quadrant = 0u;
  let position = rowPositions[rowPositionsOffset + index];
  if (position != INVALID_POSITION) {
    let fx = getX(position);
    let fy = getY(position);
    var lagA = 0.0;
    var lagB = 0.0;
    var neighborCount = 0u;
    ${chunkNeighborLoopWGSL(`let neighborPosition = rowPositions[rowPositionsOffset + neighbor];
    let dx = getX(neighborPosition);
    let dy = getY(neighborPosition);
    lagA += ${slotWeightWGSL} * getDrawnA(fx, fy, dx, dy);
    ${spec.drawnB ? `lagB += ${slotWeightWGSL} * getDrawnB(fx, fy, dx, dy);` : ''}
    neighborCount++;`)}
    if (neighborCount > MAXIMUM_NEIGHBORS) {
      atomicMax(&overflow[overflowOffset], 1u);
    } else if (neighborCount > 0u || ${keepIslands}) {
      // A kept island has a zero lag: the formula value, never tested.
      raw = getLocalTerm(fx, fy, lagA, lagB);
      // esda Moran_Local_BV.q (PySAL scheme): 1 HH, 2 LH, 3 LL, 4 HL in (x_i, lag of y).
      quadrant = select(select(3u, 4u, fx > 0.0), select(2u, 1u, fx > 0.0), lagA > 0.0);
    }
  }
  ${props.output.quadrants ? 'quadrants[quadrantsOffset + index] = quadrant;' : ''}
  observedRaw[observedRawOffset + index] = raw;`)
        });
      })
    );
    const normalization = spec.joinCount
      ? undefined
      : createTransientView(graph, `${id}-normalization`, 'float32', rows);
    if (normalization) {
      const denominator = {
        localMoran: `totals[totalsOffset + ${PERMUTATION_TOTAL.sumSquares}u]`,
        localGeary: `totals[totalsOffset + ${PERMUTATION_TOTAL.sumSquares}u]`,
        localBivariateMoran: `getPermutationGeometricMean(totals[totalsOffset + ${PERMUTATION_TOTAL.sumSquares}u], totals[totalsOffset + ${PERMUTATION_TOTAL.sumSquaresY}u])`,
        localLeeL: `getPermutationGeometricMean(totals[totalsOffset + ${PERMUTATION_TOTAL.sumSquares}u], totals[totalsOffset + ${PERMUTATION_TOTAL.sumSquaresY}u])`,
        localG: `totals[totalsOffset + 1u] - compactX[compactXOffset + position]`,
        localGStar: 'totals[totalsOffset + 1u]',
        localJoinCount: '1.0',
        localBivariateJoinCount: '1.0'
      }[statistic];
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-statistic-validity`,
          operation: OPERATION,
          variant: 'statistic-validity',
          bindings: [
            {name: 'totals', view: totals, type: 'f32', access: 'read'},
            ...(statistic === 'localG'
              ? [
                  {name: 'compactX', view: compactX, type: 'f32' as const, access: 'read' as const},
                  {
                    name: 'rowPositions',
                    view: rowPositions,
                    type: 'u32' as const,
                    access: 'read' as const
                  }
                ]
              : []),
            {name: 'observedRaw', view: observedRaw, type: 'f32', access: 'read_write'},
            {name: 'normalization', view: normalization, type: 'f32', access: 'read_write'}
          ],
          invocationCount: rows,
          declarations: `${constantsWGSL}
${statistic === 'localG' ? ADDITION_ROUNDING_ERROR_WGSL : ''}
${statistic === 'localBivariateMoran' || statistic === 'localLeeL' ? GEOMETRIC_MEAN_WGSL : ''}`,
          body: `${statistic === 'localG' ? 'let position = min(rowPositions[rowPositionsOffset + index], ROWS - 1u);' : ''}
  var denominator = ${denominator};
  ${
    statistic === 'localG'
      ? `let focus = compactX[compactXOffset + position];
  let total = totals[totalsOffset + 1u];
  // For nonnegative inputs only a dominant focus can lose its complement in
  // total-focus. For a finite total at most two foci trigger this direct sum.
  // Sum the other raw values directly so [2^24,1] keeps its complement of one.
  if (focus > 0.0 && (focus >= 0.5 * total || !isFiniteFloat(total))) {
    denominator = 0.0;
    var correction = 0.0;
    let analysisCount = rowPositions[rowPositionsOffset + ROWS];
    for (var other = 0u; other < analysisCount; other++) {
      if (other != position) {
        let value = compactX[compactXOffset + other];
        let next = denominator + value;
        let error = correction + getAdditionRoundingError(denominator, value, next);
        // Keep the correction small: it must not become an ordinary long sum
        // of tiny observations beside a main value whose ulp is much larger.
        let normalized = next + error;
        correction = getAdditionRoundingError(next, error, normalized);
        denominator = normalized;
      }
    }
    denominator += correction;
  }`
      : ''
  }
  normalization[normalizationOffset + index] = denominator;
  if (!(denominator > 0.0) || !isFiniteFloat(denominator)) {
    observedRaw[observedRawOffset + index] = getQuietNaN(index);
  }`
        })
      );
    }
    for (const [chunkIndex, chunk] of chunkWeights.entries()) {
      const chunkKernelOptions = {
        ...kernelOptions,
        constantsWGSL: rowConstantsWGSL,
        neighborLoopWGSL: getNeighborLoopWGSL('WEIGHTS_ROW_START')
      };
      const permuteKernel = getLocalPermutationKernelWGSL(chunkKernelOptions);
      const chunkRows = chunk.rowCount;
      const tileRowCount = Math.max(1, Math.min(props.rowTileSize ?? chunkRows, chunkRows));
      for (let tileBase = 0; tileBase < chunkRows; tileBase += tileRowCount) {
        const tileRows = Math.min(tileRowCount, chunkRows - tileBase);
        const globalBase = chunk.rowStart + tileBase;
        const idSuffix = `${isWholeWeights ? '' : `-chunk${chunkIndex}`}${tileRowCount < chunkRows ? `-${tileBase}` : ''}`;
        nodes.push(
          createSpatialStatisticsRowNode<Parameters>(graph, {
            rowBase: globalBase,
            weightsRowStart: chunk.rowStart,
            id: `${id}-permute${idSuffix}`,
            operation: OPERATION,
            variant: 'permute',
            bindings: [
              {name: 'offsets', view: chunk.weights.offsets, type: 'u32', access: 'read'},
              {name: 'neighbors', view: chunk.weights.neighbors, type: 'u32', access: 'read'},
              {name: 'weights', view: chunk.effective, type: 'f32', access: 'read'},
              {name: 'rowPositions', view: rowPositions, type: 'u32', access: 'read'},
              dataBinding,
              {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
              {name: 'observedRaw', view: observedRaw, type: 'f32', access: 'read'},
              {
                name: 'exceedances',
                view: permuteResults ?? props.output.exceedances,
                type: 'u32',
                access: 'read_write'
              }
            ],
            invocationCount: tileRows,
            ...permuteKernel
          })
        );
      }
    }

    if (permuteResults && permutationCounts) {
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-split-counts`,
          operation: OPERATION,
          variant: 'split-counts',
          bindings: [
            {name: 'permuteResults', view: permuteResults, type: 'u32', access: 'read'},
            {
              name: 'exceedances',
              view: props.output.exceedances,
              type: 'u32',
              access: 'read_write'
            },
            {name: 'permutationCounts', view: permutationCounts, type: 'u32', access: 'read_write'}
          ],
          invocationCount: rows,
          declarations: `const ROWS: u32 = ${rows}u;`,
          body: `exceedances[exceedancesOffset + index] = permuteResults[permuteResultsOffset + index];
  permutationCounts[permutationCountsOffset + index] = permuteResults[permuteResultsOffset + ROWS + index];`
        })
      );
    }

    // The classification needs the scaled local Geary values even when the caller wants none.
    const observedView =
      props.output.observed ??
      (props.output.classes
        ? createTransientView(graph, `${id}-observed-geary`, 'float32', rows)
        : undefined);
    if (observedView) {
      const count = 'rowPositions[rowPositionsOffset + ROWS]';
      const observedWGSL = {
        localMoran: `multiplyBySpatialCount(raw, max(${count}, 1u) - 1u) / denominator`,
        localGeary: `multiplyBySpatialCount(raw, ${count}) / denominator`,
        localG: 'raw / denominator',
        localGStar: 'raw / denominator',
        localBivariateMoran: `multiplyBySpatialCount(raw, max(${count}, 1u) - 1u) / denominator`,
        localLeeL: `multiplyBySpatialCount(raw, ${count}) / denominator`,
        localJoinCount: 'raw',
        localBivariateJoinCount: 'raw'
      }[statistic];
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-observed-statistic`,
          operation: OPERATION,
          variant: 'observed-statistic',
          bindings: [
            {name: 'observedRaw', view: observedRaw, type: 'f32', access: 'read'},
            {name: 'rowPositions', view: rowPositions, type: 'u32', access: 'read'},
            ...(normalization
              ? [
                  {
                    name: 'normalization',
                    view: normalization,
                    type: 'f32' as const,
                    access: 'read' as const
                  }
                ]
              : []),
            {name: 'observed', view: observedView, type: 'f32', access: 'read_write'}
          ],
          invocationCount: rows,
          declarations: constantsWGSL,
          body: `let raw = observedRaw[observedRawOffset + index];
  ${normalization ? 'let denominator = normalization[normalizationOffset + index];' : ''}
  let scaled = ${observedWGSL};
  // Canonical +0: a zero lag times a negative deviation is -0. Tested on the bits because a
  // floating-point compare may be folded by the shader compiler, which treats -0 as 0.
  let scaledBits = bitcast<u32>(scaled);
  let canonical = bitcast<f32>(select(scaledBits, 0u, (scaledBits & 0x7fffffffu) == 0u));
  observed[observedOffset + index] = select(getQuietNaN(index), canonical, isFiniteFloat(raw));`
        })
      );
    }

    // G is defined for non-negative data: with a negative value the dropped denominator is not a
    // positive constant and the ranking would be of the wrong tail, so no row is tested.
    let negativeCount: GraphDataView<'uint32'> | undefined;
    if (statistic === 'localG' || statistic === 'localGStar') {
      const negative = getNegativeValueCountNodes<Parameters>(graph, {
        id,
        operation: OPERATION,
        rows,
        compactX,
        rowPositions
      });
      negativeCount = negative.negativeCount;
      const replayInputs = localPermutationReplayInputs.get(this);
      if (replayInputs) {
        replayInputs.negativeCount = negative.negativeCount;
      }
      const invalidBindings: WGSLKernelBinding[] = [
        {name: 'negativeCount', view: negative.negativeCount, type: 'u32', access: 'read'},
        {name: 'exceedances', view: props.output.exceedances, type: 'u32', access: 'read_write'}
      ];
      if (permutationCounts) {
        invalidBindings.push({
          name: 'permutationCounts',
          view: permutationCounts,
          type: 'u32',
          access: 'read_write'
        });
      }
      if (props.output.observed) {
        invalidBindings.push({
          name: 'observed',
          view: props.output.observed,
          type: 'f32',
          access: 'read_write'
        });
      }
      if (props.output.status.invalidCount) {
        invalidBindings.push({
          name: 'invalidCount',
          view: props.output.status.invalidCount,
          type: 'u32',
          access: 'read_write'
        });
      }
      nodes.push(
        ...negative.nodes,
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-negative-values`,
          operation: OPERATION,
          variant: 'negative-values',
          bindings: invalidBindings,
          invocationCount: rows,
          declarations: `const NOT_TESTED: u32 = ${GPU_LOCAL_PERMUTATION_NOT_TESTED}u;
${PERMUTATION_FLOAT_WGSL}`,
          body: `let invalid = negativeCount[negativeCountOffset] > 0u;
  if (invalid) {
    exceedances[exceedancesOffset + index] = NOT_TESTED;
    ${permutationCounts ? 'permutationCounts[permutationCountsOffset + index] = NOT_TESTED;' : ''}
    ${props.output.observed ? 'observed[observedOffset + index] = getQuietNaN(index);' : ''}
  }
  ${props.output.status.invalidCount ? 'if (index == 0u) { invalidCount[invalidCountOffset] = negativeCount[negativeCountOffset]; }' : ''}`
        })
      );
    } else if (props.output.status.invalidCount) {
      nodes.push(
        createFillNode<Parameters>(graph, {
          id: `${id}-invalid-clear`,
          operation: OPERATION,
          view: props.output.status.invalidCount,
          type: 'u32',
          value: '0u',
          componentCount: 1
        })
      );
    }

    const wantsAdjustment = method !== 'none' || props.output.adjustedPValues !== undefined;
    const classifyBindings: WGSLKernelBinding[] = [
      {name: 'exceedances', view: props.output.exceedances, type: 'u32', access: 'read'},
      {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
      {name: 'pseudoPValues', view: props.output.pseudoPValues, type: 'f32', access: 'read_write'}
    ];
    if (permutationCounts) {
      classifyBindings.push({
        name: 'permutationCounts',
        view: permutationCounts,
        type: 'u32',
        access: 'read'
      });
    }
    // A stopped row (exceedance count equal to the target) has p = min(m h, L) / L; the others keep
    // min(m (M + 1), P + 1) / (P + 1). Both are f32 division of exact small integers.
    const numeratorWGSL = sequential
      ? `select(min(${multiplier}u * (count + 1u), readValidPermutationCount() + 1u), min(${multiplier}u * STOP_AFTER_EXCEEDANCES, permutationCounts[permutationCountsOffset + index]), count == STOP_AFTER_EXCEEDANCES)`
      : `min(${multiplier}u * (count + 1u), readValidPermutationCount() + 1u)`;
    const denominatorWGSL = sequential
      ? 'select(readValidPermutationCount() + 1u, permutationCounts[permutationCountsOffset + index], count == STOP_AFTER_EXCEEDANCES)'
      : 'readValidPermutationCount() + 1u';
    const exactSignificantWGSL = `significant[significantOffset + index] = select(0u, 1u, tested && isPermutationRatioSignificant(${numeratorWGSL}, ${denominatorWGSL}, readSignificanceLevel()));`;
    if (props.output.significant && method === 'none') {
      classifyBindings.push({
        name: 'significant',
        view: props.output.significant,
        type: 'u32',
        access: 'read_write'
      });
    }
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-classify`,
        operation: OPERATION,
        variant: 'classify',
        bindings: classifyBindings,
        invocationCount: rows,
        declarations: `${getPermutationParameterWGSL(maximumPermutations)}
${props.output.significant && method === 'none' ? PERMUTATION_SIGNIFICANCE_WGSL : ''}
const NOT_TESTED: u32 = ${GPU_LOCAL_PERMUTATION_NOT_TESTED}u;${sequential ? `\nconst STOP_AFTER_EXCEEDANCES: u32 = ${stopAfter}u;` : ''}`,
        body: `let count = exceedances[exceedancesOffset + index];
  let tested = count != NOT_TESTED;
  let pValue = f32(${numeratorWGSL}) / f32(${denominatorWGSL});
  pseudoPValues[pseudoPValuesOffset + index] = select(bitcast<f32>(0x7fc00000u | (index & 0u)), pValue, tested);
  ${props.output.significant && method === 'none' ? exactSignificantWGSL : ''}`
      })
    );

    let adjustedForClasses: GraphDataView<'float32'> | undefined;
    if (wantsAdjustment) {
      const adjustedPValues =
        props.output.adjustedPValues ??
        createTransientView(graph, `${id}-adjusted-p`, 'float32', rows);
      adjustedForClasses = method === 'none' ? undefined : adjustedPValues;
      nodes.push(
        ...new GPUMultipleTestingAdjustment({
          id: `${id}-multiple-testing`,
          pValues: props.output.pseudoPValues,
          method,
          output: {adjustedPValues}
        }).getCommandNodes(graph)
      );
      if (props.output.significant && method !== 'none') {
        nodes.push(
          createWGSLKernelNode<Parameters>(graph, {
            id: `${id}-significant`,
            operation: OPERATION,
            variant: 'significant',
            bindings: [
              {name: 'adjustedPValues', view: adjustedPValues, type: 'f32', access: 'read'},
              {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
              {
                name: 'significant',
                view: props.output.significant,
                type: 'u32',
                access: 'read_write'
              }
            ],
            invocationCount: rows,
            declarations: getPermutationParameterWGSL(maximumPermutations),
            // Adjusted p-values are NaN where a row was not tested, and NaN compares false.
            body: `let adjusted = adjustedPValues[adjustedPValuesOffset + index];
  significant[significantOffset + index] = select(0u, 1u, adjusted <= readSignificanceLevel());`
          })
        );
      }
    }
    if (props.output.classes && observedView) {
      nodes.push(
        ...this.getGearyClassificationNodes(
          graph,
          observedView,
          adjustedForClasses,
          compactX,
          rowPositions,
          permutationCounts
        )
      );
    }
    if (!sequential && props.output.permutationCounts)
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-record-counts`,
          operation: OPERATION,
          invocationCount: rows,
          bindings: [
            {name: 'exceedances', view: props.output.exceedances, type: 'u32', access: 'read'},
            {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
            {
              name: 'counts',
              view: props.output.permutationCounts,
              type: 'u32',
              access: 'read_write'
            }
          ],
          body: 'counts[countsOffset + index] = select(parameters[parametersOffset + 2u], 0xffffffffu, exceedances[exceedancesOffset + index] == 0xffffffffu);'
        })
      );
    nodes.push(
      ...getPermutationCauseStatusNodes(graph, {
        id,
        operation: OPERATION,
        weights,
        parameters,
        maximumPermutations,
        status: props.output.status,
        rowPositions,
        maximumNeighbors,
        usesSignificanceLevel: true
      })
    );
    const {complete, ineligibleCount, overflow} = props.output.status;
    if (complete || ineligibleCount) {
      // Word 0 counts design exclusions. Word 1 flags eligible rows with a missing test,
      // then holds the completeness decision. Words 2 and 3 record population evidence.
      const eligibility = createTransientView(graph, `${id}-eligibility-status`, 'uint32', 4);
      nodes.push(
        createFillNode(graph, {
          id: `${id}-eligibility-clear`,
          operation: OPERATION,
          view: eligibility,
          type: 'u32',
          value: '0u'
        })
      );
      const bindOriginal = (name: string, view: GPUFloat32OrUint32Values): WGSLKernelBinding => ({
        name,
        view,
        type: view.format === 'uint32' ? 'u32' : 'f32',
        access: 'read'
      });
      const getInputBits = ({name, type}: WGSLKernelBinding) => {
        const value = `${name}[${name}Offset + index]`;
        return type === 'u32' ? value : `getObservationBits(${value})`;
      };
      const originalX = bindOriginal('originalX', props.values);
      const originalY = props.secondValues && bindOriginal('originalY', props.secondValues);
      const xBits = getInputBits(originalX);
      const yBits = originalY && getInputBits(originalY);
      const rowPositionsBinding: WGSLKernelBinding = {
        name: 'rowPositions',
        view: rowPositions,
        type: 'u32',
        access: 'read'
      };
      const eligibilityAtomic: WGSLKernelBinding = {
        name: 'eligibility',
        view: eligibility,
        type: 'atomic<u32>',
        access: 'read_write'
      };
      if (spec.centerX) {
        const witness = createTransientView(graph, `${id}-eligibility-witness`, 'uint32', 2);
        const originalValues = originalY ? [originalX, originalY] : [originalX];
        nodes.push(
          createWGSLKernelNode(graph, {
            id: `${id}-eligibility-anchor`,
            operation: OPERATION,
            invocationCount: rows,
            bindings: [
              rowPositionsBinding,
              ...originalValues,
              {name: 'witness', view: witness, type: 'u32', access: 'read_write'}
            ],
            declarations: OBSERVATION_BITS_WGSL,
            body: `if (rowPositions[rowPositionsOffset + index] == 0u) {
    witness[witnessOffset] = ${xBits};
    ${yBits ? `witness[witnessOffset + 1u] = ${yBits};` : ''}
  }`
          }),
          createWGSLKernelNode(graph, {
            id: `${id}-eligibility-constant`,
            operation: OPERATION,
            invocationCount: rows,
            bindings: [
              rowPositionsBinding,
              ...originalValues,
              {name: 'witness', view: witness, type: 'u32', access: 'read'},
              eligibilityAtomic
            ],
            declarations: OBSERVATION_BITS_WGSL,
            body: `if (rowPositions[rowPositionsOffset + index] != ${PERMUTATION_INVALID_POSITION}u) {
    if (${xBits} != witness[witnessOffset]) {
      atomicStore(&eligibility[eligibilityOffset + 2u], 1u);
    }
    ${
      yBits
        ? `if (${yBits} != witness[witnessOffset + 1u]) {
      atomicStore(&eligibility[eligibilityOffset + 3u], 1u);
    }`
        : ''
    }
  }`
          })
        );
      } else if (!spec.joinCount) {
        // For G and G*, the denominator is structurally zero only when its population is all
        // zero. G excludes the focus, so retain an exact nonzero count instead of a rounded sum.
        nodes.push(
          createWGSLKernelNode(graph, {
            id: `${id}-eligibility-nonzero`,
            operation: OPERATION,
            invocationCount: rows,
            bindings: [rowPositionsBinding, originalX, eligibilityAtomic],
            declarations: OBSERVATION_BITS_WGSL,
            body: `if (rowPositions[rowPositionsOffset + index] != ${PERMUTATION_INVALID_POSITION}u &&
    ${xBits} != 0u) {
    atomicAdd(&eligibility[eligibilityOffset + 2u], 1u);
  }`
          })
        );
      }
      const undefinedStatistic = spec.joinCount
        ? 'observedRaw[observedRawOffset + index] == 0.0'
        : spec.centerX
          ? `atomicLoad(&eligibility[eligibilityOffset + 2u]) == 0u${bivariate ? ' || atomicLoad(&eligibility[eligibilityOffset + 3u]) == 0u' : ''}`
          : `negativeCount[negativeCountOffset] == 0u && atomicLoad(&eligibility[eligibilityOffset + 2u]) == ${
              statistic === 'localG' ? `u32(${xBits} != 0u)` : '0u'
            }`;
      for (const [chunkIndex, chunk] of chunkWeights.entries()) {
        nodes.push(
          createSpatialStatisticsRowNode(graph, {
            id: `${id}-eligibility-rows-${chunkIndex}`,
            operation: OPERATION,
            rowBase: chunk.rowStart,
            invocationCount: chunk.rowCount,
            bindings: [
              {name: 'offsets', view: chunk.weights.offsets, type: 'u32', access: 'read'},
              {name: 'neighbors', view: chunk.weights.neighbors, type: 'u32', access: 'read'},
              {name: 'weights', view: chunk.effective, type: 'f32', access: 'read'},
              rowPositionsBinding,
              {name: 'exceedances', view: props.output.exceedances, type: 'u32', access: 'read'},
              ...(spec.joinCount
                ? [{name: 'observedRaw', view: observedRaw, type: 'f32', access: 'read'} as const]
                : []),
              ...(statistic === 'localG' ? [originalX] : []),
              ...(negativeCount
                ? [
                    {
                      name: 'negativeCount',
                      view: negativeCount,
                      type: 'u32',
                      access: 'read'
                    } as const
                  ]
                : []),
              eligibilityAtomic
            ],
            declarations: `const ROWS: u32 = ${rows}u;
const INVALID_POSITION: u32 = ${PERMUTATION_INVALID_POSITION}u;
${statistic === 'localG' ? OBSERVATION_BITS_WGSL : ''}`,
            body: `if (rowPositions[rowPositionsOffset + index] == INVALID_POSITION ||
    exceedances[exceedancesOffset + index] != ${GPU_LOCAL_PERMUTATION_NOT_TESTED}u) {
    return;
  }
  var neighborCount = 0u;
  ${getNeighborLoopWGSL('WEIGHTS_ROW_START')('neighborCount++;')}
  if (neighborCount > ${maximumNeighbors}u) {
    return; // The observed pass already set overflow.
  }
  let others = rowPositions[rowPositionsOffset + ROWS] - 1u;
  if (neighborCount == 0u || neighborCount > others || (${undefinedStatistic})) {
    ${ineligibleCount ? 'atomicAdd(&eligibility[eligibilityOffset], 1u);' : ''}
    return;
  }
  ${complete ? 'atomicStore(&eligibility[eligibilityOffset + 1u], 1u);' : ''}`
          })
        );
      }
      if (complete) {
        // Read the caller's overflow word separately from the writes to caller status views.
        nodes.push(
          createWGSLKernelNode(graph, {
            id: `${id}-eligibility-completeness`,
            operation: OPERATION,
            bindings: [
              {name: 'eligibility', view: eligibility, type: 'u32', access: 'read_write'},
              rowPositionsBinding,
              {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
              {name: 'overflow', view: overflow, type: 'u32', access: 'read'},
              ...(weightsIncomplete
                ? [
                    {
                      name: 'weightsIncomplete',
                      view: weightsIncomplete,
                      type: 'u32',
                      access: 'read'
                    } as const
                  ]
                : []),
              ...(negativeCount
                ? [
                    {
                      name: 'negativeCount',
                      view: negativeCount,
                      type: 'u32',
                      access: 'read'
                    } as const
                  ]
                : [])
            ],
            invocationCount: 1,
            declarations: getPermutationParameterWGSL(maximumPermutations),
            body: `eligibility[eligibilityOffset + 1u] = u32(rowPositions[rowPositionsOffset + ${rows}u] > 0u &&
    overflow[overflowOffset] == 0u &&
    isPermutationCountValid() && isPermutationSignificanceValid() &&
    eligibility[eligibilityOffset + 1u] == 0u${weightsIncomplete ? ' && weightsIncomplete[weightsIncompleteOffset] == 0u' : ''}${negativeCount ? ' && negativeCount[negativeCountOffset] == 0u' : ''});`
          })
        );
      }
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-eligibility-publish`,
          operation: OPERATION,
          bindings: [
            {name: 'eligibility', view: eligibility, type: 'u32', access: 'read'},
            ...(ineligibleCount
              ? [
                  {
                    name: 'ineligibleCount',
                    view: ineligibleCount,
                    type: 'u32',
                    access: 'read_write'
                  } as const
                ]
              : []),
            ...(complete
              ? [{name: 'complete', view: complete, type: 'u32', access: 'read_write'} as const]
              : [])
          ],
          invocationCount: 1,
          body: `${ineligibleCount ? 'ineligibleCount[ineligibleCountOffset] = eligibility[eligibilityOffset];' : ''}
  ${complete ? 'complete[completeOffset] = eligibility[eligibilityOffset + 1u];' : ''}`
        })
      );
    }
    return nodes;
  }

  /**
   * Local Geary classification (esda `Geary_Local` labels): the mean of the scaled local values over
   * the analysis rows, then one class per row.
   */
  private getGearyClassificationNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    observedView: GraphDataView<'float32'>,
    adjustedPValues: GraphDataView<'float32'> | undefined,
    compactX: GraphDataView<'float32'>,
    rowPositions: GraphDataView<'uint32'>,
    permutationCounts: GraphDataView<'uint32'> | undefined
  ): GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const rows = props.values.length;
    const classes = props.output.classes!;
    const multiplier = getAlternativeMultiplier(
      resolvePermutationAlternative(id, props.alternative)
    );
    const matrix = createTransientView(graph, `${id}-geary-mean-matrix`, 'float32', rows);
    const finiteFlags = createTransientView(graph, `${id}-geary-finite`, 'uint32', rows);
    // One binding preserves the float sum bits and the exact integer count for classification.
    const sums = createTransientView(graph, `${id}-geary-mean-sums`, 'uint32', 2);
    const sumValue = graph.createDataView(sums.buffer, {format: 'float32', length: 1});
    const finiteCount = graph.createDataView(sums.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 4
    });
    const stopAfter = props.stopAfterExceedances;
    // Sequential stopping: a stopped row (count equal to the target) is compared as min(m h, L) / L.
    const unadjustedNumeratorWGSL =
      stopAfter !== undefined
        ? `select(min(${multiplier}u * (count + 1u), readValidPermutationCount() + 1u), min(${multiplier}u * ${stopAfter}u, permutationCounts[permutationCountsOffset + index]), count == ${stopAfter}u)`
        : `min(${multiplier}u * (count + 1u), readValidPermutationCount() + 1u)`;
    const unadjustedDenominatorWGSL =
      stopAfter !== undefined
        ? `select(readValidPermutationCount() + 1u, permutationCounts[permutationCountsOffset + index], count == ${stopAfter}u)`
        : 'readValidPermutationCount() + 1u';
    const significantWGSL = adjustedPValues
      ? 'adjustedPValues[adjustedPValuesOffset + index] <= readSignificanceLevel()'
      : `count != NOT_TESTED && isPermutationRatioSignificant(${unadjustedNumeratorWGSL}, ${unadjustedDenominatorWGSL}, readSignificanceLevel())`;
    return [
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-geary-mean-inputs`,
        operation: OPERATION,
        variant: 'geary-mean-inputs',
        bindings: [
          {name: 'observedView', view: observedView, type: 'f32', access: 'read'},
          {name: 'matrix', view: matrix, type: 'f32', access: 'read_write'},
          {name: 'finiteFlags', view: finiteFlags, type: 'u32', access: 'read_write'}
        ],
        invocationCount: rows,
        declarations: `const ROWS: u32 = ${rows}u;
${PERMUTATION_FLOAT_WGSL}`,
        // Finite values and exact indicators are reduced independently, one row-sized binding each.
        body: `let value = observedView[observedViewOffset + index];
  let finite = isFiniteFloat(value);
  matrix[matrixOffset + index] = select(0.0, value, finite);
  finiteFlags[finiteFlagsOffset + index] = u32(finite);`
      }),
      ...getColumnSumNodes<Parameters>(graph, {
        id: `${id}-geary-mean`,
        operation: OPERATION,
        matrix,
        rows,
        blockCount: Math.ceil(rows / BLOCK_ROWS),
        first: 0,
        count: 1,
        totals: sumValue
      }),
      ...new GPUReduction({
        id: `${id}-geary-finite-count`,
        input: finiteFlags,
        output: finiteCount,
        operation: 'sum'
      }).getCommandNodes(graph),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-geary-classes`,
        operation: OPERATION,
        variant: adjustedPValues ? 'geary-classes-adjusted' : 'geary-classes',
        bindings: [
          {name: 'observedView', view: observedView, type: 'f32', access: 'read'},
          {name: 'compactX', view: compactX, type: 'f32', access: 'read'},
          {name: 'rowPositions', view: rowPositions, type: 'u32', access: 'read'},
          {name: 'sums', view: sums, type: 'u32', access: 'read'},
          {name: 'parameters', view: props.parameters, type: 'u32', access: 'read'},
          adjustedPValues
            ? {name: 'adjustedPValues', view: adjustedPValues, type: 'f32', access: 'read'}
            : {name: 'exceedances', view: props.output.exceedances, type: 'u32', access: 'read'},
          ...(!adjustedPValues && permutationCounts
            ? [
                {
                  name: 'permutationCounts',
                  view: permutationCounts,
                  type: 'u32' as const,
                  access: 'read' as const
                }
              ]
            : []),
          {name: 'classes', view: classes, type: 'u32', access: 'read_write'}
        ],
        invocationCount: rows,
        declarations: `${getPermutationParameterWGSL(props.maximumPermutations)}
${adjustedPValues ? '' : PERMUTATION_SIGNIFICANCE_WGSL}
const INVALID_POSITION: u32 = ${PERMUTATION_INVALID_POSITION}u;
const NOT_TESTED: u32 = ${GPU_LOCAL_PERMUTATION_NOT_TESTED}u;
${PERMUTATION_FLOAT_WGSL}`,
        // Codes of GPU_LOCAL_GEARY_CLASS. NaN p-values (rows not tested) compare false and stay 0.
        body: `let value = observedView[observedViewOffset + index];
  let position = rowPositions[rowPositionsOffset + index];
  let mean = divideBySpatialCount(bitcast<f32>(sums[sumsOffset]), sums[sumsOffset + 1u]);
  ${adjustedPValues ? '' : 'let count = exceedances[exceedancesOffset + index];'}
  var code = 0u;
  if (isFiniteFloat(value) && position != INVALID_POSITION && ${adjustedPValues ? 'isFiniteFloat(adjustedPValues[adjustedPValuesOffset + index]) && ' : 'count != NOT_TESTED && '}isFiniteFloat(mean)) {
    if (!(${significantWGSL})) {
      code = ${GPU_LOCAL_GEARY_CLASS.notSignificant}u;
    } else if (value < mean) {
      let focus = compactX[compactXOffset + position];
      code = select(select(0u, ${GPU_LOCAL_GEARY_CLASS.lowLow}u, focus < 0.0), ${GPU_LOCAL_GEARY_CLASS.highHigh}u, focus > 0.0);
    } else if (value > mean) {
      code = ${GPU_LOCAL_GEARY_CLASS.negativeAssociation}u;
    }
  }
  classes[classesOffset + index] = code;`
      })
    ];
  }
}
