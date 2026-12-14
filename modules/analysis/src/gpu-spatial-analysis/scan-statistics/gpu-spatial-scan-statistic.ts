// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createSaturatedCountScanNodes,
  SCAN_TOTAL_WGSL
} from '../../analysis-core/kernels/scan-total';
import {validateSpatialStatisticsBindings} from '../spatial-weights/spatial-statistics-bindings';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {Buffer} from '@luma.gl/core/api';
import {createScanExactPopulationTotalNodes} from './scan-exact-population-total';
import {
  createTransientView,
  type GPUCommandGraphNodeCondition,
  type GPUGraphBufferUse as GraphBufferUse,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {planAnalysisDispatch} from '../../analysis-core/kernels/analysis-dispatch';
import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  createFillNode,
  createWGSLDispatchGate,
  getAutomaticWGSLKernelWorkgroupSize,
  type WGSLDispatchGate,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {createStatisticsKernelNode as createWGSLKernelNode} from '../spatial-weights/statistics-kernel-node';
import {
  validateCapacity,
  validateRequirement,
  validateViewLength,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateSinglePackedView
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUSphereRadius,
  GPU_PLANAR_OR_GREAT_CIRCLE_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {
  getSeparationWGSL,
  type InterpolationSeparation
} from '../spatial-interpolation/separation-wgsl';
import {PERMUTATION_RANDOM_WGSL} from '../../analysis-core/kernels/permutation-random';
import {
  getPermutationShuffleWGSL,
  PERMUTATION_SHUFFLE_FULL_RANGE_ROUNDS
} from '../../analysis-core/kernels/permutation-shuffle';
import type {GPUInferenceMetadata} from '../../analysis-core/contracts/index';
import {
  getGPUSpatialScanStatisticLayout,
  getGPUSpatialScanStatisticParameterValues,
  GPU_SPATIAL_SCAN_STATISTIC_INDEX_WORDS,
  GPU_SPATIAL_SCAN_STATISTIC_MAXIMUM_CLUSTERS,
  GPU_SPATIAL_SCAN_STATISTIC_MAXIMUM_PERMUTATIONS,
  GPU_SPATIAL_SCAN_STATISTIC_MAXIMUM_TIME_BUCKETS,
  GPU_SPATIAL_SCAN_STATISTIC_PARAMETER_LENGTH,
  GPU_SPATIAL_SCAN_STATISTIC_STATISTIC_WORDS,
  GPU_SPATIAL_SCAN_STATISTIC_SUMMARY_LENGTH,
  type GPUSpatialScanModel,
  type GPUSpatialScanStatisticSettings
} from './scan-statistic-parameters';
import {PHILOX_PURPOSES} from '../../analysis-core/kernels/philox-random';
import {POISSON_OBSERVED_TERM_WGSL} from '../../analysis-core/kernels/wgsl-poisson-observed-term';
import {
  createScanNearestZoneNodes,
  getScanNearestZoneSearchPlan,
  SCAN_INDEX_BUILD_COMMAND_NODE_ALLOWANCE,
  type GPUScanNearestZoneSearch
} from './scan-statistic-nearest-index';

import {createScanOrderedPrefixNodes} from './scan-ordered-prefix';
import {SCAN_DRAW_INTERVAL_WGSL} from './scan-draw-interval';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {UINT64_WGSL} from '../../analysis-core/kernels/uint64-wgsl';
import {SCAN_BASELINE_SCALING_WGSL} from './scan-baseline-scaling';
import {
  SCAN_EXACT_POPULATION_ACCUMULATOR_WGSL,
  SCAN_EXACT_POPULATION_LIMIT_WGSL
} from './scan-statistic-nearest-zones';
import {
  captureConstructionFields,
  snapshotConstructionSpatialContext
} from '../../analysis-core/kernels/construction-snapshot';

const OPERATION = 'GPUSpatialScanStatistic';
/** Covers fixed model passes and published count-scan stages at the admitted cell limit. */
const SCAN_MODEL_COMMAND_NODE_ALLOWANCE = 2048;
/** Scan windows measure planar or great-circle distances. */
const SCAN_SPATIAL_CONTEXT_SUPPORT = Object.freeze({
  ...GPU_PLANAR_OR_GREAT_CIRCLE_SPATIAL_CONTEXT_SUPPORT,
  measure: 'distance'
} as const);
/** Fixed-order reduction blocks (at most 256 invocations walk the cells serially). */
const MAXIMUM_BLOCKS = 256;
/** Case-draw blocks per replicate: each owns a Philox stream, so results ignore the dispatch. */
const CASE_BLOCKS = 1024;
/** Workgroups per replicate of the parallel without-replacement draws (`parallelDraws`). */
const PARALLEL_DRAW_BLOCKS = 64;
/** Threads per workgroup of the parallel draws; each loads the shuffle rounds once. */
const PARALLEL_DRAW_WORKGROUP_SIZE = 256;
/** Philox counter tag of the multinomial case draws, apart from the permutation streams. */
const SCAN_STREAM = PHILOX_PURPOSES.spatialScanStatistic.id;
/**
 * Words of one per-center record: LLR bits, zones, first bucket, last bucket, cases, expected,
 * truncated, squared radius bits in the spatial context's squared length unit.
 */
const CENTER_WORDS = 8;
/** Invocations of the evaluate workgroups: each reduces the window maxima of 256 centers of one replicate. */
const EVALUATE_WORKGROUP_SIZE = 256;
/**
 * Largest batch count table, in words: the observed slot plus one batch of replicates (the default
 * storage binding limit is 128 MiB).
 */
const MAXIMUM_REPLICATE_WORDS = 2 ** 25;
/** Largest replicates per batch: more adds no occupancy and only grows the count table. */
const MAXIMUM_BATCH_REPLICATES = 4096;
/** Largest unrolled batch count: each batch adds four graph nodes. */
const MAXIMUM_BATCHES = 1024;
/** Words of the `totals` record: cases, baseline bits, weight total, next batch base, batch base. */
const TOTALS_WORDS = 7;
/** Reserve uint32's largest value as the saturated runtime case/population overflow sentinel. */
export const GPU_SPATIAL_SCAN_STATISTIC_MAXIMUM_COUNT = 0xfffffffe;

/** Caller-owned outputs of {@link GPUSpatialScanStatistic}. */
export type GPUSpatialScanStatisticOutput = {
  /**
   * Caller-owned cluster geometry, `maximumClusters * GPU_SPATIAL_SCAN_STATISTIC_INDEX_WORDS` uint32
   * words, laid out as `GPU_SPATIAL_SCAN_STATISTIC_CLUSTER_INDEX`. Records past `clusterCount` are 0.
   */
  clusterIndices: GraphDataView<'uint32'>;
  /**
   * Caller-owned cluster statistics, `maximumClusters * GPU_SPATIAL_SCAN_STATISTIC_STATISTIC_WORDS`
   * float32 words, laid out as `GPU_SPATIAL_SCAN_STATISTIC_CLUSTER`.
   */
  clusterStatistics: GraphDataView<'float32'>;
  /**
   * Caller-owned float32, `maximumPermutations + 1` rows: element 0 is the largest observed LLR
   * (the most likely cluster), elements `1..P` the largest LLR of each Monte Carlo replicate
   * (rows past `P` are 0). Each batch of replicates folds its window maxima into these rows, so
   * the rows are the running maxima and no per-replicate table is kept.
   */
  statistics: GraphDataView<'float32'>;
  /** Caller-owned `GPU_SPATIAL_SCAN_STATISTIC_SUMMARY_LENGTH` uint32 words, see `GPU_SPATIAL_SCAN_STATISTIC_SUMMARY`. */
  summary: GraphDataView<'uint32'>;
  /** Optional caller-owned float32, one row per zone: the best observed LLR of windows centered there. */
  zoneStatistics?: GraphDataView<'float32'>;
  /**
   * Optional scalar diagnostic: the count of invalid Poisson cells (negative/non-finite baseline,
   * positive cases at zero exposure, or positive exposure lost in normalization), and at least 1
   * for case/population count overflow.
   * Statistics are NaN and no clusters are published, even when this port is absent.
   */
  status?: {invalidCount: GraphDataView<'uint32'>};
};

/**
 * Properties for {@link GPUSpatialScanStatistic}.
 *
 * Per-frame (no recompile): the contents of `cases`, `baseline`, `controls`, `positions` and
 * `parameters` (seed, replicate count, window limits, window shape, rate direction). Compile-time:
 * the zone count, `model`, `timeBuckets`, `maximumWindowZones`, `maximumPermutations`,
 * `maximumClusters`, `nearestZoneSearch`, and `spatialContext`.
 */
export type GPUSpatialScanStatisticProps = {
  /** Prefix for generated node and transient IDs. Defaults to `'scan-statistic'`. */
  id?: string;
  /** Finite zone centroids in the spatial context coordinates, one row per zone. */
  positions: GraphDataView<'float32x2'>;
  /**
   * Omitted means native planar: Euclidean distances in position units, for example meters in a
   * `createGPULocalFrame` azimuthal-equidistant frame. Longitude/latitude degrees require
   * `metric: 'great-circle'`: distances and radii are great-circle in the context's length unit
   * (meters, or kilometers with `units: 'kilometers'`), on `sphereRadius` or the mean Earth radius.
   * Other longitude/latitude metrics throw.
   */
  spatialContext?: GPUSpatialContext;
  /**
   * Probability model, compile-time. `'poisson'` (default): `baseline` is required. `'bernoulli'`:
   * `controls` is required, `baseline` is ignored. `'space-time-permutation'`: neither is used, the
   * expectation comes from the margins of `cases` (needs `timeBuckets > 1` to differ from a
   * purely spatial Poisson scan with population-proportional cases).
   */
  model?: GPUSpatialScanModel;
  /**
   * Observed case counts per (zone, time bucket), indexed `zone * timeBuckets + bucket`, the
   * layout of `GPUTemporalReduction.validCount`. The total must be below 2^32.
   */
  cases: GraphDataView<'uint32'>;
  /**
   * Poisson model: baseline per (zone, time bucket) in the same layout: population at risk or
   * expected counts, finite and non-negative, with any total scale. The null model is a Poisson
   * process with `E[cases_i] = baseline_i * C / sum(baseline)`, `C` the total case count. A frame
   * with a negative or non-finite baseline, or positive cases at zero exposure (`-0` counts as
   * zero), is invalid. `status.invalidCount` counts these cells (or reports at least 1 for count
   * overflow). Positive baseline cells whose binary exponent is more than 126 below the maximum
   * are counted as numerical losses because this route uses normal-float32 scaled exposures.
   * Statistics are NaN, no clusters are published and summary replicates-run is zero for an
   * invalid frame, even without that status port.
   */
  baseline?: GraphDataView<'float32'>;
  /**
   * Bernoulli model: controls (non-cases) per (zone, time bucket) in the same layout. The
   * population of a cell is `cases + controls`; the total population must be below 2^32, and
   * window populations are accumulated in f32 (exact below 2^24).
   */
  controls?: GraphDataView<'uint32'>;
  /** Time buckets per zone: 1 for a purely spatial scan. Compile-time, at most 32. */
  timeBuckets?: number;
  /**
   * Compile-time capacity of the per-center neighbor tables: windows hold at most this many of the
   * center's nearest zones. The default is every zone while `zones * zones <= 2^24` (4096 zones),
   * so the population fraction governs the window size as in SaTScan; for more zones it is the
   * largest capacity that fits in the table budget. A center whose windows reach the capacity
   * while the population fraction and requested per-frame limit allow a larger complete window
   * is counted in `summary.overflow` and
   * flags its clusters with `truncatedByZoneCap`. The per-frame parameter may lower it.
   * Auto neighbor discovery indexes truncated lists of at most 65 rows (including lookahead).
   * Whole-domain or larger lists use full-scan radix selection and sorting. See `nearestZoneSearch` and
   * `estimatedFullScanSeparationCount` for the exhaustive route's work bound.
   */
  maximumWindowZones?: number;
  /** Exact discovery route. Auto indexes truncated lists of at most 65 rows including lookahead; whole-domain or larger lists use full-scan. Compile-time. */
  nearestZoneSearch?: GPUScanNearestZoneSearch;
  /**
   * Compile-time upper bound on the per-frame replicate count, at most 99999. Replicates run in
   * batches of `batchReplicates` (see {@link GPUSpatialScanStatistic}), so the bound no longer
   * depends on `zones * timeBuckets`, only on the unrolled batch count: at most 1024 batches.
   */
  maximumPermutations: number;
  /** Compile-time capacity of the cluster list, at most 64. Defaults to 8. */
  maximumClusters?: number;
  /**
   * Per-frame parameters: `GPU_SPATIAL_SCAN_STATISTIC_PARAMETER_LENGTH` uint32 words written with
   * `getGPUSpatialScanStatisticParameterValues(settings)`.
   */
  parameters: GraphDataView<'uint32'>;
  /** Caller-owned outputs. */
  output: GPUSpatialScanStatisticOutput;
  /**
   * Opt-in parallel without-replacement draws for the `'bernoulli'` and
   * `'space-time-permutation'` models (SA2-03). By default each replicate is drawn by one
   * invocation walking about `C` draws serially, which leaves the GPU almost idle for large `C`
   * and can run for seconds in one dispatch. With `parallelDraws` one invocation handles each
   * draw: a keyed swap-or-not shuffle (the bijection of `analysis-core/kernels/permutation-shuffle`,
   * keyed by the seed and the global replicate index) maps the draw index to the individual it
   * selects, so a replicate is a uniform sample without replacement (the same multivariate
   * hypergeometric law) computed by `64 * 256` threads per replicate with integer `atomicAdd`
   * counts. Results are a pure function of the seed (fixed-seed reproducible, independent of the
   * batch size and the dispatch shape) but differ from the serial stream draw for draw, so
   * p-values move within Monte Carlo error. Cost is about `6 log2(N) + 6` hash rounds per draw
   * instead of one rejection draw, in exchange for full occupancy. The Bernoulli population `N`
   * may be any uint32; the space-time permutation model first builds the cumulative zone and
   * bucket totals with two one-thread scans. Ignored by the `'poisson'` model, whose draws are
   * already block-parallel. Compile-time; defaults to false (the serial draws), to be revisited
   * once measurements on the target devices justify switching the default.
   */
  parallelDraws?: boolean;
  /**
   * Compile-time. `'retrospective'` (default) scans every run of consecutive buckets. `'prospective'`
   * scans only windows that end at the last bucket, as a surveillance analysis does; the Monte Carlo
   * replicates search the same windows. No adjustment for earlier analyses is applied: convert a
   * p-value with `getGPUScanRecurrenceInterval`.
   */
  temporalMode?: 'retrospective' | 'prospective';
};

/**
 * Kulldorff's spatial and space-time scan statistic (SaTScan; CARTO
 * `DETECT_SPACETIME_ANOMALIES`) over zones, which are cells or points, with the Poisson,
 * Bernoulli (Kulldorff 1997) or space-time permutation (Kulldorff et al. 2005) model.
 *
 * Windows: for every center zone, the `k` nearest zones for every `k` (a circle: with the default
 * shape a window never splits zones at equal distance; ties are exact f32 separation-key
 * equality: squared distance for planar, haversine term for great-circle), kept while they hold
 * at most `maximumPopulationFraction` (default 0.5) of the total population (the baseline,
 * the cases plus controls, or, for the space-time permutation model, the
 * expected cases). The population share governs the size of a window: the per-center neighbor
 * tables hold up to `maximumWindowZones` zones, every zone by default, and a window that the
 * capacity cuts short is reported (`summary.overflow`, `truncatedByZoneCap`). With `timeBuckets > 1`
 * each window is a cylinder over every run of at most `maximumTimeBuckets` consecutive buckets,
 * 50% of the study period by default.
 * Floating population totals, prefixes and complete-circle masses accumulate stored float32
 * inputs exactly. Eligibility retains the exact packed-fraction product through comparison;
 * scoring rounds both window and study masses once, so a whole-study window has no rounding signal.
 *
 * Statistic: for a window with `c` cases and null expectation `e` (total cases `C`), the Poisson
 * log-likelihood ratio `c ln(c/e) + (C - c) ln((C - c)/(C - e))`. Bernoulli: with window
 * population `n` of `N`, the sum of `o ln(o/e)` over the four cells (cases, controls inside and
 * outside), `e = n C/N`, which equals Kulldorff's `c ln(c/n) + ... - [C ln(C/N) + ...]`. Space-time
 * permutation: the Poisson form with `e = (sum of the zone totals of the window) * (sum of the
 * bucket totals of the window) / C`, so a purely temporal trend or seasonal cycle shared by every
 * zone is not a cluster. The `rateDirection` parameter selects windows with `c > e` (`'high'`,
 * default), `c < e` (`'low'`) or both; other windows score 0. Windows with no population are
 * skipped. Evaluated in f32, each cell term as `e ((1 + d) ln(1 + d) - d)` with `d = (o - e) / e`
 * (a series for small `d`): the linear parts `o - e` cancel exactly over the cells, so a window with
 * `c` close to `e` keeps its precision instead of losing it to two large opposite logarithm terms;
 * the absolute LLR error is about `|c - e|` times the relative rounding of `e`.
 *
 * Clusters: the most likely cluster is the window with the largest LLR. Secondary clusters are
 * found greedily among one candidate per center, that center's single best window (as SaTScan
 * does): the candidate with the largest LLR that shares no zone with any earlier cluster (time is
 * ignored for overlap), until `maximumClusters` or no positive LLR remains. A center whose best
 * window overlaps an earlier cluster is dropped; its smaller windows are not reconsidered, even
 * if one of them is disjoint and scores higher than another center's best. Ties pick the lowest
 * center zone.
 *
 * Inference: `P` Monte Carlo replicates redistribute the cases and record the largest LLR of
 * each replicate (Philox 4x32-10 streams from `permutation-inference`). Poisson: a multinomial over
 * the zone-buckets with probabilities proportional to the baseline (each case an independent
 * draw from an integer cumulative table). Bernoulli: the case labels are permuted over the fixed
 * population of every cell (conditioning on the total cases), by one invocation per replicate
 * drawing individuals without replacement. Space-time permutation: the case times are permuted
 * over the case locations, so the zone totals and the bucket totals are fixed, again one
 * invocation per replicate (cost about `C * timeBuckets` per replicate). The Bernoulli and
 * space-time permutation draws are sequential per replicate: about `C` draws (at most half the
 * population for Bernoulli). A cluster's p-value is `(1 + #{replicate maxima >= LLR}) /
 * (P + 1)`; secondary clusters use the same maxima distribution, as SaTScan does.
 *
 * Reductions run in fixed order: integer atomic adds for the draws, serial block sums, and
 * argmax with the lowest index winning ties. Results are a pure function of the inputs and seed.
 * Batches: the observed data is evaluated once; the replicates run in `batchCount` batches of
 * `batchReplicates` (`R`) each. A batch draws replicates `b * R + 1 .. b * R + R` into an `R`-slot
 * count table, evaluates them and folds each replicate's largest LLR into its row of `statistics`.
 * `R` is the largest count for which `(R + 1) * zones * timeBuckets` words fit 2^25 words (the
 * 128 MiB binding limit), at most 4096 and at most `maximumPermutations`. Philox streams are keyed
 * by the global replicate index, so results do not depend on `R`; a batch whose first replicate
 * is past the per-frame `P` is disarmed on the GPU (indirect dispatch gate) and launches nothing.
 * Each batch adds four graph nodes (`batch-control`, `batch-clear`, the draw kernel and
 * `batch-evaluate`); the pipeline count does not grow with the batch count.
 *
 * Capacity: one `(R + 1) * zones * timeBuckets` word count table (at most 2^25 words), two
 * neighbor tables of `zones * listLength` entries (at most 2^24 each); bounded distance tables
 * also hold two `zones`-word tails for complete-circle population and membership count; Poisson
 * and Bernoulli add ten exact mass words per center (twelve tail words per center in total). The full
 * distance length is preflighted before allocation. There are also seven
 * `zones`-word coordinate index buffers for short lists or two table-sized sort scratch buffers
 * for full-scan discovery (and the published sorts' own scratch), and
 * `P + 1` window maxima, and for the Poisson model one `zones * timeBuckets` word table of cell
 * weights (at most 2^24 words, since the count table holds at least two slots) that feeds the
 * cumulative table scan; work is about `(P + 1) * zones * windowZones * timeBuckets^2`,
 * `windowZones` the zones of the largest window.
 *
 * P-values come from the Monte Carlo maximum over every window, so they already account for the
 * search over windows; no further multiple-testing correction applies (see
 * {@link GPUSpatialScanStatistic.getInferenceMetadata}).
 */
export class GPUSpatialScanStatistic implements GPUCommandNodeProducer {
  /** Prefix for every node and transient ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props;
  /** Resolved coordinate space, distance metric and length unit of the scan windows. */
  readonly spatialContext: GPUSpatialContext;
  /** Number of zones. */
  readonly zones: number;
  /** Time buckets per zone. */
  readonly timeBuckets: number;
  /** Probability model. */
  readonly model: GPUSpatialScanModel;
  /** Largest window in zones (the compile-time capacity). */
  readonly usableZones: number;
  /** Rows per center in the neighbor tables: `usableZones` plus one look-ahead row when truncating. */
  readonly listLength: number;
  /** Resolved exact neighbor discovery route. */
  readonly nearestZoneSearch: 'indexed' | 'full-scan';
  /** Upper bound on separation evaluations of full-scan discovery per frame, excluding radix sorting. */
  readonly estimatedFullScanSeparationCount: number;
  /** Per-frame worst case: N² candidate separation evaluations. */
  readonly estimatedIndexedCandidateSeparationCount: number;
  /** Per-frame worst case: 2N(N+1) axis separation evaluations. */
  readonly estimatedIndexedAxisSeparationCount: number;
  /** Sum of indexed candidate and axis bounds; excludes sorting. */
  readonly estimatedIndexedSeparationCount: number;
  /** Two coordinate radix sorts per indexed frame. */
  readonly indexedRadixSortCount: number;
  /** Conservative bound including discovery sorts, model preparation, replicate batches and cluster rounds. */
  readonly estimatedCommandNodeCount: number;
  /** Cluster capacity. */
  readonly maximumClusters: number;
  /** Replicates drawn and evaluated per batch (`R`), derived from the count table budget. */
  readonly batchReplicates: number;
  /** Unrolled batches: `ceil(maximumPermutations / batchReplicates)`. */
  readonly batchCount: number;
  /** Whether the without-replacement draws run one invocation per draw (see `props.parallelDraws`). */
  readonly parallelDraws: boolean;
  /** Resolved temporal search mode (see `props.temporalMode`). */
  readonly temporalMode: 'retrospective' | 'prospective';

  constructor(props: GPUSpatialScanStatisticProps);
  constructor(inputProps: GPUSpatialScanStatisticProps, batchReplicates?: number) {
    const construction = captureConstructionFields(inputProps, [
      'id',
      'spatialContext',
      'model',
      'positions',
      'cases',
      'baseline',
      'controls',
      'timeBuckets',
      'maximumWindowZones',
      'nearestZoneSearch',
      'maximumPermutations',
      'maximumClusters',
      'parameters',
      'output',
      'parallelDraws',
      'temporalMode'
    ]);
    const constructionOutput = captureConstructionFields(construction.output, [
      'clusterIndices',
      'clusterStatistics',
      'statistics',
      'summary',
      'zoneStatistics',
      'status'
    ]);
    const props = Object.freeze({
      ...construction,
      ...(construction.spatialContext
        ? {spatialContext: snapshotConstructionSpatialContext(construction.spatialContext)}
        : {}),
      output: Object.freeze({
        ...constructionOutput,
        ...(constructionOutput.status
          ? {status: captureConstructionFields(constructionOutput.status, ['invalidCount'])}
          : {})
      })
    });
    const id = props.id ?? 'scan-statistic';
    this.id = id;
    this.props = props;
    this.spatialContext = resolveGPUSpatialContext(
      id,
      props.spatialContext,
      SCAN_SPATIAL_CONTEXT_SUPPORT
    );
    validateSinglePackedView(props.positions, ['float32x2'], `${id} positions`);
    validateSinglePackedView(props.cases, ['uint32'], `${id} cases`);
    this.model = props.model === undefined ? 'poisson' : props.model;
    validateRequirement(
      id,
      ['poisson', 'bernoulli', 'space-time-permutation'].includes(this.model),
      `model received ${String(this.model)}; expected poisson, bernoulli, space-time-permutation`,
      {
        code: 'INVALID_OPTION',
        path: 'model',
        received: this.model,
        expected: {values: ['poisson', 'bernoulli', 'space-time-permutation']}
      }
    );
    if (this.model === 'poisson') {
      validateRequirement(
        id,
        Boolean(props.baseline),
        `baseline received ${String(props.baseline)}; the poisson model needs a baseline`
      );
      validateSinglePackedView(props.baseline!, ['float32'], `${id} baseline`);
    }
    if (this.model === 'bernoulli') {
      validateRequirement(
        id,
        Boolean(props.controls),
        `controls received ${String(props.controls)}; the bernoulli model needs controls`
      );
      validateSinglePackedView(props.controls!, ['uint32'], `${id} controls`);
    }
    validateSinglePackedView(props.parameters, ['uint32'], `${id} parameters`);
    const {output} = props;
    validateSinglePackedView(output.clusterIndices, ['uint32'], `${id} output.clusterIndices`);
    validateSinglePackedView(
      output.clusterStatistics,
      ['float32'],
      `${id} output.clusterStatistics`
    );
    validateSinglePackedView(output.statistics, ['float32'], `${id} output.statistics`);
    validateSinglePackedView(output.summary, ['uint32'], `${id} output.summary`);
    this.zones = props.positions.length;
    this.timeBuckets = props.timeBuckets ?? 1;
    this.maximumClusters = props.maximumClusters ?? 8;
    const {maximumPermutations} = props;
    if (batchReplicates !== undefined) validateCapacity(id, 'batchReplicates', batchReplicates);
    validateCapacity(id, 'zones', this.zones);
    validateCapacity(
      id,
      'timeBuckets',
      this.timeBuckets,
      1,
      GPU_SPATIAL_SCAN_STATISTIC_MAXIMUM_TIME_BUCKETS
    );
    const layout = getGPUSpatialScanStatisticLayout(this.zones, props.maximumWindowZones, id);
    this.usableZones = layout.usableZones;
    this.listLength = layout.listLength;
    const searchPlan = getScanNearestZoneSearchPlan(
      id,
      this.zones,
      this.listLength,
      props.nearestZoneSearch
    );
    this.nearestZoneSearch = searchPlan.nearestZoneSearch;
    this.estimatedFullScanSeparationCount = searchPlan.estimatedFullScanSeparationCount;
    this.estimatedIndexedCandidateSeparationCount =
      searchPlan.estimatedIndexedCandidateSeparationCount;
    this.estimatedIndexedAxisSeparationCount = searchPlan.estimatedIndexedAxisSeparationCount;
    this.estimatedIndexedSeparationCount = searchPlan.estimatedIndexedSeparationCount;
    this.indexedRadixSortCount = searchPlan.indexedRadixSortCount;
    validateCapacity(
      id,
      'maximumClusters',
      this.maximumClusters,
      1,
      GPU_SPATIAL_SCAN_STATISTIC_MAXIMUM_CLUSTERS
    );
    validateCapacity(
      id,
      'maximumPermutations',
      maximumPermutations,
      1,
      GPU_SPATIAL_SCAN_STATISTIC_MAXIMUM_PERMUTATIONS
    );
    const cells = this.zones * this.timeBuckets;
    validateViewLength(id, 'cases', props.cases, cells);
    if (this.model === 'poisson') validateViewLength(id, 'baseline', props.baseline!, cells);
    if (this.model === 'bernoulli') validateViewLength(id, 'controls', props.controls!, cells);
    // The count table holds the observed slot and one batch of replicates.
    const budgetReplicates = Math.floor(MAXIMUM_REPLICATE_WORDS / cells) - 1;
    validateRequirement(
      id,
      budgetReplicates >= 1,
      `zones * timeBuckets received ${cells}; must be <= ${MAXIMUM_REPLICATE_WORDS / 2}; reduce zones or timeBuckets`
    );
    this.batchReplicates = Math.min(
      maximumPermutations,
      MAXIMUM_BATCH_REPLICATES,
      budgetReplicates,
      batchReplicates ?? Infinity
    );
    this.batchCount = Math.ceil(maximumPermutations / this.batchReplicates);
    this.parallelDraws = (props.parallelDraws ?? false) && this.model !== 'poisson';
    this.temporalMode = props.temporalMode === undefined ? 'retrospective' : props.temporalMode;
    validateRequirement(
      id,
      this.temporalMode === 'retrospective' || this.temporalMode === 'prospective',
      `temporalMode received ${String(this.temporalMode)}; expected retrospective, prospective`,
      {
        code: 'INVALID_OPTION',
        path: 'temporalMode',
        received: this.temporalMode,
        expected: {values: ['retrospective', 'prospective']}
      }
    );
    validateRequirement(
      id,
      this.batchCount <= MAXIMUM_BATCHES,
      `maximumPermutations received ${maximumPermutations}; needs ${this.batchCount} batches of ${this.batchReplicates}, maximum ${MAXIMUM_BATCHES}; reduce maximumPermutations or cells`
    );
    // Covers fixed model preparation and published count scans; indexed discovery adds its
    // separate two-sort allowance. Each batch and each cluster round add four nodes.
    this.estimatedCommandNodeCount =
      SCAN_MODEL_COMMAND_NODE_ALLOWANCE +
      9 + // Exact population blocks plus at most eight pairwise merge levels (256 blocks).
      (this.nearestZoneSearch === 'indexed' ? SCAN_INDEX_BUILD_COMMAND_NODE_ALLOWANCE : 1) +
      4 * this.batchCount +
      4 * this.maximumClusters;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    validateCapacity(
      id,
      'parameters.length',
      props.parameters.length,
      GPU_SPATIAL_SCAN_STATISTIC_PARAMETER_LENGTH
    );
    validateCapacity(
      id,
      'output.clusterIndices.length',
      output.clusterIndices.length,
      this.maximumClusters * GPU_SPATIAL_SCAN_STATISTIC_INDEX_WORDS
    );
    validateCapacity(
      id,
      'output.clusterStatistics.length',
      output.clusterStatistics.length,
      this.maximumClusters * GPU_SPATIAL_SCAN_STATISTIC_STATISTIC_WORDS
    );
    validateCapacity(
      id,
      'output.statistics.length',
      output.statistics.length,
      maximumPermutations + 1
    );
    validateCapacity(
      id,
      'output.summary.length',
      output.summary.length,
      GPU_SPATIAL_SCAN_STATISTIC_SUMMARY_LENGTH
    );
    if (output.zoneStatistics) {
      validateSinglePackedView(output.zoneStatistics, ['float32'], `${id} output.zoneStatistics`);
      validateCapacity(
        id,
        'output.zoneStatistics.length',
        output.zoneStatistics.length,
        this.zones
      );
    }
    const outputs = [
      output.clusterIndices,
      output.clusterStatistics,
      output.statistics,
      output.summary,
      ...(output.zoneStatistics ? [output.zoneStatistics] : [])
    ];
    validateGraphOutputsDisjointFromInputs(id, outputs, [
      props.positions,
      props.cases,
      ...(props.baseline ? [props.baseline] : []),
      ...(props.controls ? [props.controls] : []),
      props.parameters
    ]);
    validateRequirement(
      id,
      new Set(outputs.map(output => output.buffer)).size === outputs.length,
      `outputs must use separate buffers; received ${new Set(outputs.map(output => output.buffer)).size} buffers for ${outputs.length} outputs`
    );
    if (props.output.status) {
      validateSinglePackedView(
        props.output.status.invalidCount,
        ['uint32'],
        `${id} output.status.invalidCount`
      );
      validateCapacity(
        id,
        'output.status.invalidCount.length',
        props.output.status.invalidCount.length,
        1
      );
      validateGraphOutputsDisjointFromInputs(
        id,
        [props.output.status.invalidCount],
        [props.positions, props.cases, props.baseline, props.controls, props.parameters]
      );
    }
    validateDisjointWritableViews(id, {
      clusterIndices: props.output.clusterIndices,
      clusterStatistics: props.output.clusterStatistics,
      statistics: props.output.statistics,
      summary: props.output.summary,
      zoneStatistics: props.output.zoneStatistics,
      invalidCount: props.output.status?.invalidCount
    });
  }

  /**
   * CPU-side description of how the p-values are produced, for legends. P-values are Monte Carlo
   * maximum-statistic: each is `(1 + #{replicate maxima >= LLR}) / (P + 1)` against the maximum of
   * the LLR over every window, so the search over windows is already accounted for and
   * `multipleTesting` is `'none'`.
   *
   * @param settings The per-frame settings packed into `parameters` (validated as the packer
   * does): `rateDirection` selects the alternative (`'high'`: `'greater'`, `'low'`: `'lesser'`,
   * `'both'`: `'two-sided'`; windows of both directions compete in one maximum),
   * `permutationCount` the replicate count (clamped to `maximumPermutations`, as the kernels do)
   * and `seed` the stream seed.
   */
  getInferenceMetadata(settings: GPUSpatialScanStatisticSettings): GPUInferenceMetadata {
    // Same validation as the packed values, so the metadata never describes an unpackable frame.
    getGPUSpatialScanStatisticParameterValues(settings);
    const direction = settings.rateDirection ?? 'high';
    return {
      alternative: direction === 'high' ? 'greater' : direction === 'low' ? 'lesser' : 'two-sided',
      // The kernels clamp the packed count to the compile-time maximum.
      permutationCount: Math.min(settings.permutationCount, this.props.maximumPermutations),
      seed: settings.seed,
      multipleTesting: 'none',
      pValueConstruction: 'upper-tail-count',
      testedRowsDefinition:
        this.temporalMode === 'prospective'
          ? 'every prospective window: a center zone, its nearest zones within maximumPopulationFraction of the population, and a run of consecutive time buckets ending at the last bucket, within maximumTimeBuckets; p-values are Monte Carlo maxima over all those windows; no adjustment for earlier analyses'
          : 'every window: a center zone, its nearest zones within maximumPopulationFraction of the population, and a run of consecutive time buckets within maximumTimeBuckets; p-values are Monte Carlo maxima over all windows'
    };
  }

  /**
   * Returns the nodes in order: `nearest`, the model preparation (`population` for Bernoulli,
   * `margins` and `weights` for the space-time permutation model), `block-totals`, `totals`, for
   * Poisson and Bernoulli the cumulative table (`cell-weights` for Poisson only, the `GPUScan` levels of `cumulative`, and
   * `weight-total`),
   * `init-counts`, `window-limit`, `evaluate` (the observed data), then per replicate batch
   * `batch-control`, `batch-clear`, the draw kernel (`scatter-<batch>`, `draw-labels-<batch>` or
   * `draw-times-<batch>`) and `batch-evaluate`, then `select-init`, then per cluster
   * `round-members`, `round-mask`, `round-partials` and `round-select`, and `summary`. `evaluate`
   * and `batch-evaluate` reduce the per-replicate maxima themselves (workgroup max, one
   * `atomicMax` per workgroup), so there is no per-center candidate table and no separate maximum
   * pass. `batch-control` advances a GPU cursor and arms or disarms the indirect dispatch of its
   * batch's kernels, so batches past the per-frame replicate count launch nothing. The graph has
   * `4 * batchCount + 1` replicate nodes. The round kernels other than `round-select` are gated by
   * a GPU-written indirect dispatch, so once no positive window is left the remaining rounds
   * launch no workgroups.
   */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const context = createSpatialScanCommandContext(this, graph);
    appendScanPreparationNodes(context);
    const createDrawNode = createScanDrawNodeFactory(context);
    const createEvaluateNode = appendScanObservedSearchNodes(context);
    appendScanReplicateNodes(context, createDrawNode, createEvaluateNode);
    appendScanClusterNodes(context);
    appendScanPublicationNodes(context);
    return context.nodes;
  }
}

/** Capture shared graph resources and shader definitions once, before any phase. @internal */
function createSpatialScanCommandContext<Parameters>(
  scan: GPUSpatialScanStatistic,
  graph: GPUCommandGraph<Parameters>
): SpatialScanCommandContext<Parameters> {
  const {id, props, zones, timeBuckets, listLength, usableZones, maximumClusters, model} = scan;
  const distanceTableLength =
    zones * listLength +
    (usableZones < zones ? (model === 'space-time-permutation' ? 2 : 12) * zones : 0);
  validateSpatialStatisticsBindings(graph, id, props, {
    'cell scratch': zones * timeBuckets * 4,
    'neighbor scratch': zones * listLength * 4,
    'distance scratch': distanceTableLength * 4,
    'replicate table': (scan.batchReplicates + 1) * zones * timeBuckets * 4,
    'center records': zones * (CENTER_WORDS + 2) * 4
  });
  const prospective = scan.temporalMode === 'prospective';
  const separation: InterpolationSeparation = {
    context: scan.spatialContext,
    geographic: scan.spatialContext.coordinateSpace === 'longitude-latitude',
    sphereRadius: getGPUSphereRadius(scan.spatialContext)
  };
  const separationWGSL = getSeparationWGSL(separation);
  const {positions, cases, parameters, maximumPermutations} = props;
  const {clusterIndices, clusterStatistics, statistics, summary, zoneStatistics} = props.output;
  validateGraphViewsBelongToGraph(id, graph, [
    positions,
    cases,
    ...(props.baseline ? [props.baseline] : []),
    ...(props.controls ? [props.controls] : []),
    parameters,
    clusterIndices,
    clusterStatistics,
    statistics,
    summary,
    ...(zoneStatistics ? [zoneStatistics] : [])
  ]);
  const cells = zones * timeBuckets;
  const blocks = Math.min(MAXIMUM_BLOCKS, cells);
  const cellsPerBlock = Math.ceil(cells / blocks);
  const zoneBlocks = Math.min(MAXIMUM_BLOCKS, zones);
  const zonesPerBlock = Math.ceil(zones / zoneBlocks);
  const {batchReplicates, batchCount} = scan;
  // Table slot 0 holds the observed data, slots 1..R the replicates of the running batch.
  const tableSlots = batchReplicates + 1;
  const u32 = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', length);
  const f32 = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'float32', length);
  const neighbors = u32('neighbors', zones * listLength);
  // Tails hold rounded population/count and exact floating-population limbs through the
  // lookahead radius, including omitted ties. Integer space-time margins need only two words.
  const distances = f32('distances', distanceTableLength);
  const members = u32('members', zones);
  // Per-cell population of the window sums: the Poisson baseline, cases + controls (Bernoulli) or
  // the expectation z_s * m_b / C of the space-time permutation model.
  // Normalize Poisson baselines before any sum: their finite input scale may overflow a sum.
  const weights = f32('weights', cells);
  // Poisson: word 0 the largest valid baseline magnitude bits, word 1 set when a cell is invalid.
  const baselineMaximum = model === 'poisson' ? u32('baseline-maximum', 2) : null;
  const population = model === 'bernoulli' ? u32('population', cells) : null;
  const zoneTotals = model === 'space-time-permutation' ? u32('zone-totals', zones) : null;
  const bucketTotals =
    model === 'space-time-permutation' ? u32('bucket-totals', timeBuckets) : null;
  // Cumulative case totals per zone and per bucket: the draw index of a case to its zone and the
  // time rank to its bucket (parallel draws of the space-time permutation model).
  const zoneCumulative =
    scan.parallelDraws && model === 'space-time-permutation' ? u32('zone-cumulative', zones) : null;
  const bucketCumulative =
    scan.parallelDraws && model === 'space-time-permutation'
      ? u32('bucket-cumulative', timeBuckets)
      : null;
  const bucketMarginPrefixes =
    model === 'space-time-permutation' ? u32('bucket-margin-prefixes', cells) : null;
  const blockBaseline = f32('block-baseline', blocks);
  const blockCases = u32('block-cases', blocks);
  // Words: cases, baseline bits, weight total, next batch base, running batch base (replicates
  // done before the running batch). The batch control kernels advance the two base words.
  // Floating-population models append ten exact study-mass limbs after the seven legacy words.
  const totals = u32('totals', TOTALS_WORDS + (model === 'space-time-permutation' ? 0 : 10));
  const cumulative = u32('cumulative', cells);
  const counts = u32('counts', tableSlots * cells);
  const evaluateGroups = Math.ceil(zones / EVALUATE_WORKGROUP_SIZE);
  // Per-center best-window records, then (from WINDOW_INFO_START) two words per center written by
  // `window-limit` for `evaluate`: the window slot count and the capacity-truncation flag. They
  // share one buffer to keep `evaluate` within the 8 storage buffers per stage of core devices.
  const centerBest = u32('center-best', zones * CENTER_WORDS + zones * 2);
  const alive = u32('alive', zones);
  const partials = u32('partials', zoneBlocks * 2);
  const state = u32('state', 8);
  // Rule 13: once no positive window is left, the remaining cluster rounds launch nothing.
  // `select-init` arms one indirect dispatch per gated round kernel (`round-members`,
  // `round-mask`, `round-partials`) and `round-select` disarms them all; `round-select` itself
  // stays ungated because it writes the gate (a buffer is never both an indirect argument and
  // storage-written in one dispatch).
  const gatedInvocationCounts = [listLength, zones, zoneBlocks];
  const gatedWorkgroupSizes = gatedInvocationCounts.map(getAutomaticWGSLKernelWorkgroupSize);
  const gateLayouts = gatedInvocationCounts.map((count, slot) =>
    planAnalysisDispatch(
      OPERATION,
      Math.max(count, 1),
      gatedWorkgroupSizes[slot],
      graph.device.limits.maxComputeWorkgroupsPerDimension
    )
  );
  const roundGate = createTransientView(
    graph,
    `${id}-round-dispatch`,
    'uint32',
    3 * gateLayouts.length,
    Buffer.STORAGE | Buffer.INDIRECT
  );
  const getRoundGate = (
    slot: number
  ): {
    workgroupSize: number;
    condition: GPUCommandGraphNodeCondition<Parameters>;
    extraResources: GraphBufferUse[];
  } => ({
    workgroupSize: gatedWorkgroupSizes[slot],
    condition: {
      id: `${id}-round-gate-${slot}`,
      source: 'gpu',
      mode: 'indirect',
      buffer: roundGate.buffer,
      byteOffset: roundGate.byteOffset + slot * 12
    },
    extraResources: [{buffer: roundGate, usage: 'indirect'}]
  });
  const armRoundGateWGSL = gateLayouts
    .map(
      (layout, slot) => `roundDispatch[roundDispatchOffset + ${3 * slot}u] = ${layout.x}u;
    roundDispatch[roundDispatchOffset + ${3 * slot + 1}u] = ${layout.y}u;
    roundDispatch[roundDispatchOffset + ${3 * slot + 2}u] = ${layout.z}u;`
    )
    .join('\n    ');
  const disarmRoundGateWGSL = gateLayouts
    .map((_, slot) => `roundDispatch[roundDispatchOffset + ${3 * slot}u] = 0u;`)
    .join(' ');

  // Rule 13: a batch whose first replicate is past the per-frame count launches nothing. The
  // cursor is the GPU word `totals[3]`, so the batch index never reaches the WGSL text (rule 12).
  // `batch-control` is ungated because it writes the gate.
  const parallelDraws = scan.parallelDraws;
  const drawInvocationCount = parallelDraws
    ? batchReplicates * PARALLEL_DRAW_BLOCKS * PARALLEL_DRAW_WORKGROUP_SIZE
    : model === 'poisson'
      ? batchReplicates * CASE_BLOCKS
      : batchReplicates;
  const batchGate = createWGSLDispatchGate<Parameters>(graph, {
    id: `${id}-batch-dispatch`,
    operation: OPERATION,
    shapes: [
      [batchReplicates * cells],
      parallelDraws
        ? ([drawInvocationCount, PARALLEL_DRAW_WORKGROUP_SIZE] as const)
        : ([drawInvocationCount] as const),
      [batchReplicates * evaluateGroups * EVALUATE_WORKGROUP_SIZE, EVALUATE_WORKGROUP_SIZE]
    ]
  });

  const common = /* wgsl */ `${SCAN_TOTAL_WGSL}
const MAXIMUM_COUNT: u32 = ${GPU_SPATIAL_SCAN_STATISTIC_MAXIMUM_COUNT}u;

const ZONES: u32 = ${zones}u;
const LIST: u32 = ${listLength}u;
const USABLE: u32 = ${usableZones}u;
const BUCKETS: u32 = ${timeBuckets}u;
const CELLS: u32 = ${cells}u;
const BLOCKS: u32 = ${blocks}u;
const CELLS_PER_BLOCK: u32 = ${cellsPerBlock}u;
const ZONE_BLOCKS: u32 = ${zoneBlocks}u;
const ZONES_PER_BLOCK: u32 = ${zonesPerBlock}u;
const MAXIMUM_PERMUTATIONS: u32 = ${maximumPermutations}u;
const BATCH_REPLICATES: u32 = ${batchReplicates}u;
const CENTER_WORDS: u32 = ${CENTER_WORDS}u;
const WINDOW_INFO_START: u32 = ${zones * CENTER_WORDS}u;
const NO_CENTER: u32 = 0xffffffffu;
// Weight of one cell in the integer cumulative table: its baseline share of 2^31, rounded to nearest.
fn getCellWeight(cellBaseline: f32, totalBaseline: f32) -> u32 {
  if (!(totalBaseline > 0.0) || !(cellBaseline > 0.0)) {
    return 0u;
  }
  return u32(floor(cellBaseline / totalBaseline * 2147483648.0 + 0.5));
}`;
  const readers = /* wgsl */ `
fn readSeedKey() -> vec2<u32> {
  return vec2<u32>(parameters[parametersOffset], parameters[parametersOffset + 1u]);
}
fn readPermutations() -> u32 {
  return clamp(parameters[parametersOffset + 2u], 1u, MAXIMUM_PERMUTATIONS);
}
fn readMaximumFraction() -> f32 {
  return bitcast<f32>(parameters[parametersOffset + 3u]);
}
fn readMaximumZones() -> u32 {
  return clamp(parameters[parametersOffset + 4u], 1u, USABLE);
}
// 0 selects the default, 50% of the study period.
fn readMaximumBuckets() -> u32 {
  let requested = parameters[parametersOffset + 5u];
  if (requested == 0u) {
    return max(1u, BUCKETS / 2u);
  }
  return clamp(requested, 1u, BUCKETS);
}
fn readWindowShape() -> u32 {
  return parameters[parametersOffset + 6u];
}
fn readRateDirection() -> u32 {
  return parameters[parametersOffset + 7u];
}`;
  const withParameters = `${common}${readers}`;
  const direction = /* wgsl */ `${POISSON_OBSERVED_TERM_WGSL}
fn isDirected(observed: f32, expected: f32, direction: u32) -> bool {
  if (direction == 0u) {
    return observed > expected;
  }
  if (direction == 1u) {
    return observed < expected;
  }
  return observed != expected;
}
// Poisson divides to a bounded baseline fraction before multiplying by the case total.
fn getExpectedCases(windowWeight: f32, totalCases: f32, totalWeight: f32) -> f32 {
  if (windowWeight == totalWeight) { return totalCases; }
  return ${model === 'poisson' ? '(windowWeight / totalWeight) * totalCases' : 'windowWeight * totalCases / totalWeight'};
}`;
  const likelihood =
    model === 'bernoulli'
      ? /* wgsl */ `${direction}
// Kulldorff (1997) Bernoulli LLR as the sum of o ln(o/e) over the 2x2 table of
// (cases, controls) x (inside, outside), with e = row total * column total / N.
fn getLogLikelihoodRatio(observed: f32, windowWeight: f32, totalCases: f32, totalWeight: f32, direction: u32) -> f32 {
  let outside = totalWeight - windowWeight;
  if (!(windowWeight > 0.0) || !(outside > 0.0)) {
    return 0.0;
  }
  let expectedInside = getExpectedCases(windowWeight, totalCases, totalWeight);
  if (!isDirected(observed, expectedInside, direction)) {
    return 0.0;
  }
  let totalControls = totalWeight - totalCases;
  let ratio = getObservedTerm(observed, expectedInside) +
    getObservedTerm(max(windowWeight - observed, 0.0), windowWeight * totalControls / totalWeight) +
    getObservedTerm(totalCases - observed, outside * totalCases / totalWeight) +
    getObservedTerm(max(totalControls - windowWeight + observed, 0.0), outside * totalControls / totalWeight);
  return max(ratio, 0.0);
}`
      : /* wgsl */ `${direction}
// Poisson LLR c ln(c/e) + (C - c) ln((C - c)/(C - e)); the space-time permutation model passes the
// window's e = (zone totals * bucket totals / C) as the window weight of a total weight C.
fn getLogLikelihoodRatio(observed: f32, windowWeight: f32, totalCases: f32, totalWeight: f32, direction: u32) -> f32 {
  let expected = getExpectedCases(windowWeight, totalCases, totalWeight);
  if (!(expected > 0.0) || !isDirected(observed, expected, direction)) {
    return 0.0;
  }
  // A window holding the whole expectation leaves no outside cell; its LLR is never positive.
  if (!(totalCases - expected > 0.0)) {
    return 0.0;
  }
  let ratio = getObservedTerm(observed, expected) +
    getObservedTerm(max(totalCases - observed, 0.0), totalCases - expected);
  return max(ratio, 0.0);
}`;
  const cellWeight = (cell: string) =>
    model === 'bernoulli'
      ? `population[populationOffset + ${cell}]`
      : `getCellWeight(baseline[baselineOffset + ${cell}], totalBaseline)`;
  const cellWeightBinding = population
    ? {name: 'population', view: population, type: 'u32' as const, access: 'read' as const}
    : {name: 'baseline', view: weights, type: 'f32' as const, access: 'read' as const};

  const createNearestNodes = () =>
    createScanNearestZoneNodes<Parameters>(graph, {
      id: `${id}-nearest`,
      operation: OPERATION,
      positions,
      neighbors,
      distances,
      zones,
      listLength,
      separationWGSL,
      geographic: scan.spatialContext.coordinateSpace === 'longitude-latitude',
      nearestZoneSearch: scan.nearestZoneSearch,
      ...(usableZones < zones
        ? {
            boundaryPopulation: {
              view: zoneTotals ?? weights,
              integer: model === 'space-time-permutation',
              exact: model !== 'space-time-permutation',
              buckets: model === 'space-time-permutation' ? 1 : timeBuckets
            }
          }
        : {})
    });
  const nodes: GPUCommandNode<Parameters>[] = usableZones < zones ? [] : createNearestNodes();

  return {
    graph,
    id,
    props,
    zones,
    timeBuckets,
    listLength,
    usableZones,
    maximumClusters,
    model,
    prospective,
    separationWGSL,
    cases,
    parameters,
    clusterIndices,
    clusterStatistics,
    statistics,
    summary,
    zoneStatistics,
    cells,
    blocks,
    zoneBlocks,
    batchReplicates,
    batchCount,
    u32,
    neighbors,
    distances,
    members,
    weights,
    baselineMaximum,
    population,
    zoneTotals,
    bucketTotals,
    zoneCumulative,
    bucketCumulative,
    bucketMarginPrefixes,
    blockBaseline,
    blockCases,
    totals,
    cumulative,
    counts,
    evaluateGroups,
    centerBest,
    alive,
    partials,
    state,
    roundGate,
    getRoundGate,
    armRoundGateWGSL,
    disarmRoundGateWGSL,
    parallelDraws,
    drawInvocationCount,
    batchGate,
    common,
    withParameters,
    likelihood,
    cellWeight,
    cellWeightBinding,
    createNearestNodes,
    nodes
  };
}
/** Shared resources and captured configuration used by the scan phases. */
type SpatialScanCommandContext<Parameters> = {
  graph: GPUCommandGraph<Parameters>;
  id: string;
  props: GPUSpatialScanStatisticProps;
  zones: number;
  timeBuckets: number;
  model: GPUSpatialScanModel;
  cases: GraphDataView<'uint32'>;
  cells: number;
  blocks: number;
  u32: (name: string, length: number) => GraphDataView<'uint32'>;
  weights: GraphDataView<'float32'>;
  baselineMaximum: GraphDataView<'uint32'> | null;
  population: GraphDataView<'uint32'> | null;
  zoneTotals: GraphDataView<'uint32'> | null;
  bucketTotals: GraphDataView<'uint32'> | null;
  zoneCumulative: GraphDataView<'uint32'> | null;
  bucketCumulative: GraphDataView<'uint32'> | null;
  bucketMarginPrefixes: GraphDataView<'uint32'> | null;
  blockBaseline: GraphDataView<'float32'>;
  blockCases: GraphDataView<'uint32'>;
  totals: GraphDataView<'uint32'>;
  cumulative: GraphDataView<'uint32'>;
  common: string;
  cellWeight: (cell: string) => string;
  cellWeightBinding: WGSLKernelBinding;
  nodes: GPUCommandNode<Parameters>[];
  parameters: GraphDataView<'uint32'>;
  counts: GraphDataView<'uint32'>;
  parallelDraws: boolean;
  drawInvocationCount: number;
  batchGate: WGSLDispatchGate<Parameters>;
  withParameters: string;
  usableZones: number;
  prospective: boolean;
  separationWGSL: string;
  statistics: GraphDataView<'float32'>;
  batchReplicates: number;
  neighbors: GraphDataView<'uint32'>;
  distances: GraphDataView<'float32'>;
  evaluateGroups: number;
  centerBest: GraphDataView<'uint32'>;
  likelihood: string;
  createNearestNodes: () => GPUCommandNode<Parameters>[];
  batchCount: number;
  listLength: number;
  maximumClusters: number;
  clusterIndices: GraphDataView<'uint32'>;
  clusterStatistics: GraphDataView<'float32'>;
  zoneStatistics: GraphDataView<'float32'> | undefined;
  zoneBlocks: number;
  members: GraphDataView<'uint32'>;
  alive: GraphDataView<'uint32'>;
  partials: GraphDataView<'uint32'>;
  state: GraphDataView<'uint32'>;
  roundGate: GraphDataView<'uint32'>;
  getRoundGate: (slot: number) => {
    workgroupSize: number;
    condition: GPUCommandGraphNodeCondition<Parameters>;
    extraResources: GraphBufferUse[];
  };
  armRoundGateWGSL: string;
  disarmRoundGateWGSL: string;
  summary: GraphDataView<'uint32'>;
};

/** append Scan Preparation Nodes. @internal */
function appendScanPreparationNodes<Parameters>(context: SpatialScanCommandContext<Parameters>) {
  const {
    graph,
    id,
    props,
    zones,
    timeBuckets,
    model,
    cases,
    cells,
    blocks,
    u32,
    weights,
    baselineMaximum,
    population,
    zoneTotals,
    bucketTotals,
    zoneCumulative,
    bucketCumulative,
    bucketMarginPrefixes,
    blockBaseline,
    blockCases,
    totals,
    cumulative,
    common,
    cellWeight,
    cellWeightBinding,
    nodes
  } = context;
  if (model === 'poisson') {
    nodes.push(
      createFillNode(graph, {
        id: `${id}-baseline-maximum-clear`,
        operation: OPERATION,
        view: baselineMaximum!,
        type: 'u32',
        value: '0u'
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-baseline-block-maximum`,
        operation: OPERATION,
        variant: 'baseline-block-maximum',
        bindings: [
          {name: 'rawBaseline', view: props.baseline!, type: 'u32', access: 'read'},
          {name: 'cases', view: cases, type: 'u32', access: 'read'},
          {
            name: 'baselineMaximum',
            view: baselineMaximum!,
            type: 'atomic<u32>',
            access: 'read_write'
          }
        ],
        invocationCount: blocks,
        declarations: `${common}\n${SCAN_BASELINE_SCALING_WGSL}`,
        body: `var maximum = 0u;
  var invalid = 0u;
  let first = index * CELLS_PER_BLOCK;
  for (var cell = first; cell < min(first + CELLS_PER_BLOCK, CELLS); cell++) {
    let bits = rawBaseline[rawBaselineOffset + cell];
    if (isScanBaselineValid(bits)) {
      maximum = max(maximum, bits & 0x7fffffffu);
    } else {
      invalid++;
    }
    // A positive observation at exactly zero exposure is impossible under the conditional null.
    // Test raw magnitude bits so a positive subnormal is never mistaken for zero by Metal.
    if ((bits & 0x7fffffffu) == 0u && cases[casesOffset + cell] > 0u) { invalid++; }
  }
  // Nonnegative float32 bits have the same order as uint32; at most 256 blocks contend.
  atomicMax(&baselineMaximum[baselineMaximumOffset], maximum);
  if (invalid != 0u) {
    atomicAdd(&baselineMaximum[baselineMaximumOffset + 1u], invalid);
  }`
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-baseline-normalize`,
        operation: OPERATION,
        variant: 'baseline-normalize',
        bindings: [
          {name: 'rawBaseline', view: props.baseline!, type: 'u32', access: 'read'},
          {name: 'baselineMaximum', view: baselineMaximum!, type: 'u32', access: 'read'},
          {name: 'normalizedBaseline', view: weights, type: 'f32', access: 'read_write'}
        ],
        invocationCount: cells,
        declarations: `${common}\n${SCAN_BASELINE_SCALING_WGSL}`,
        body: `let bits = rawBaseline[rawBaselineOffset + index];
  // An invalid cell is left out of the normaliser and the sums; the frame is reported invalid.
  normalizedBaseline[normalizedBaselineOffset + index] = select(0.0, getScaledScanBaseline(
    bits & 0x7fffffffu, baselineMaximum[baselineMaximumOffset]), isScanBaselineValid(bits));`
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-baseline-scaling-loss`,
        operation: OPERATION,
        variant: 'baseline-scaling-loss',
        invocationCount: cells,
        bindings: [
          {name: 'rawBaseline', view: props.baseline!, type: 'u32', access: 'read'},
          {
            name: 'baselineMaximum',
            view: baselineMaximum!,
            type: 'atomic<u32>',
            access: 'read_write'
          }
        ],
        declarations: SCAN_BASELINE_SCALING_WGSL,
        body: `if (hasScanBaselineScalingLoss(rawBaseline[rawBaselineOffset + index], atomicLoad(&baselineMaximum[baselineMaximumOffset]))) {
    atomicAdd(&baselineMaximum[baselineMaximumOffset + 1u], 1u);
  }`
      })
    );
  }

  if (model === 'bernoulli') {
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-population`,
        operation: OPERATION,
        variant: 'population',
        bindings: [
          {name: 'cases', view: cases, type: 'u32', access: 'read'},
          {name: 'controls', view: props.controls!, type: 'u32', access: 'read'},
          {name: 'population', view: population!, type: 'u32', access: 'read_write'},
          {name: 'weights', view: weights, type: 'f32', access: 'read_write'}
        ],
        invocationCount: cells,
        declarations: common,
        body: `let cellPopulation = getSaturatedScanSum(cases[casesOffset + index], controls[controlsOffset + index]);
  population[populationOffset + index] = cellPopulation;
  weights[weightsOffset + index] = f32(cellPopulation);`
      })
    );
  }
  if (model === 'space-time-permutation') {
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-margins`,
        operation: OPERATION,
        variant: 'margins',
        bindings: [
          {name: 'cases', view: cases, type: 'u32', access: 'read'},
          {name: 'zoneTotals', view: zoneTotals!, type: 'u32', access: 'read_write'}
        ],
        invocationCount: zones,
        declarations: common,
        body: `if (index < ZONES) {
    var zoneSum = 0u;
    for (var bucket = 0u; bucket < BUCKETS; bucket++) {
      zoneSum = getSaturatedScanSum(zoneSum, cases[casesOffset + index * BUCKETS + bucket]);
    }
    zoneTotals[zoneTotalsOffset + index] = zoneSum;
  }
`
      }),
      ...createScanOrderedPrefixNodes(graph, {
        id: `${id}-bucket-margin-prefix`,
        operation: OPERATION,
        input: cases,
        output: bucketMarginPrefixes!,
        rowCount: zones,
        laneCount: timeBuckets
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-bucket-margins`,
        operation: OPERATION,
        variant: 'bucket-margins',
        invocationCount: timeBuckets,
        bindings: [
          {name: 'prefixes', view: bucketMarginPrefixes!, type: 'u32', access: 'read'},
          {name: 'bucketTotals', view: bucketTotals!, type: 'u32', access: 'read_write'}
        ],
        body: `bucketTotals[bucketTotalsOffset + index] = prefixes[prefixesOffset + ${(zones - 1) * timeBuckets}u + index];`
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-weights`,
        operation: OPERATION,
        variant: 'weights',
        bindings: [
          {name: 'zoneTotals', view: zoneTotals!, type: 'u32', access: 'read'},
          {name: 'bucketTotals', view: bucketTotals!, type: 'u32', access: 'read'},
          {name: 'weights', view: weights, type: 'f32', access: 'read_write'}
        ],
        invocationCount: cells,
        declarations: common,
        // Expected cases of the cell under fixed margins: zone total * bucket total / C.
        body: `let zone = index / BUCKETS;
  let bucket = index - zone * BUCKETS;
  var total = 0u;
  for (var other = 0u; other < BUCKETS; other++) {
    total = getSaturatedScanSum(total, bucketTotals[bucketTotalsOffset + other]);
  }
  weights[weightsOffset + index] = select(
    0.0,
    f32(zoneTotals[zoneTotalsOffset + zone]) * f32(bucketTotals[bucketTotalsOffset + bucket]) / f32(total),
    total > 0u
  );`
      })
    );
    if (zoneCumulative && bucketCumulative) {
      nodes.push(
        ...createScanOrderedPrefixNodes(graph, {
          id: `${id}-zone-cumulative`,
          operation: OPERATION,
          input: zoneTotals!,
          output: zoneCumulative,
          rowCount: zones
        }),
        ...createScanOrderedPrefixNodes(graph, {
          id: `${id}-bucket-cumulative`,
          operation: OPERATION,
          input: bucketTotals!,
          output: bucketCumulative,
          rowCount: timeBuckets
        })
      );
    }
  }

  nodes.push(
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-block-totals`,
      operation: OPERATION,
      variant: 'block-totals',
      bindings: [
        {name: 'baseline', view: weights, type: 'f32', access: 'read'},
        {name: 'cases', view: cases, type: 'u32', access: 'read'},
        {name: 'blockBaseline', view: blockBaseline, type: 'f32', access: 'read_write'},
        {name: 'blockCases', view: blockCases, type: 'u32', access: 'read_write'}
      ],
      invocationCount: blocks,
      declarations: common,
      body: `var baselineSum = 0.0;
  var caseSum = 0u;
  let first = index * CELLS_PER_BLOCK;
  for (var cell = first; cell < min(first + CELLS_PER_BLOCK, CELLS); cell++) {
    baselineSum += baseline[baselineOffset + cell];
    caseSum = getSaturatedScanSum(caseSum, cases[casesOffset + cell]);
  }
  blockBaseline[blockBaselineOffset + index] = baselineSum;
  blockCases[blockCasesOffset + index] = caseSum;`
    }),
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-totals`,
      operation: OPERATION,
      variant: 'totals',
      bindings: [
        {name: 'blockBaseline', view: blockBaseline, type: 'f32', access: 'read'},
        {name: 'blockCases', view: blockCases, type: 'u32', access: 'read'},
        {name: 'totals', view: totals, type: 'u32', access: 'read_write'}
      ],
      // MAXIMUM_BLOCKS = 256 bounds the fixed-order totals merge.
      // contract-allow: single-invocation
      invocationCount: 1,
      declarations: common,
      body: `var baselineSum = 0.0;
  var caseSum = 0u;
  for (var blockIndex = 0u; blockIndex < BLOCKS; blockIndex++) {
    baselineSum += blockBaseline[blockBaselineOffset + blockIndex];
    caseSum = getSaturatedScanSum(caseSum, blockCases[blockCasesOffset + blockIndex]);
  }
  totals[totalsOffset + 5u] = u32(caseSum > MAXIMUM_COUNT);
  totals[totalsOffset + 6u] = caseSum;
  totals[totalsOffset] = select(caseSum, 0u, caseSum > MAXIMUM_COUNT);
  totals[totalsOffset + 1u] = bitcast<u32>(baselineSum);
  totals[totalsOffset + 2u] = 0u;
  totals[totalsOffset + 3u] = 0u;
  totals[totalsOffset + 4u] = 0u;`
    })
  );

  // Preserve integer/status publication; replace only the population word with a total rounded
  // once from exact limbs, matching complete-circle accumulation regardless of traversal order.
  if (model !== 'space-time-permutation') {
    nodes.push(
      ...createScanExactPopulationTotalNodes(graph, {
        id,
        operation: OPERATION,
        baseline: weights,
        totals,
        cells,
        blocks
      })
    );
  }

  if (model !== 'space-time-permutation') {
    // The integer cumulative table is the inclusive prefix sum of the cell weights. Bernoulli
    // scans its population directly; Poisson first writes each cell's share of 2^31.
    let cellWeights = population;
    if (!cellWeights) {
      cellWeights = u32('cell-weights', cells);
      nodes.push(
        createWGSLKernelNode<Parameters>(graph, {
          id: `${id}-cell-weights`,
          operation: OPERATION,
          variant: 'cell-weights',
          bindings: [
            cellWeightBinding,
            {name: 'totals', view: totals, type: 'u32', access: 'read'},
            {name: 'cellWeights', view: cellWeights, type: 'u32', access: 'read_write'}
          ],
          invocationCount: cells,
          declarations: common,
          body: `let totalBaseline = bitcast<f32>(totals[totalsOffset + 1u]);
  cellWeights[cellWeightsOffset + index] = ${cellWeight('index')};`
        })
      );
    }
    nodes.push(
      ...createSaturatedCountScanNodes(graph, {
        id: `${id}-cumulative`,
        operation: OPERATION,
        counts: cellWeights,
        offsets: cumulative,
        total: totals,
        totalRow: 2,
        rowCount: cells
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-cumulative-inclusive`,
        operation: OPERATION,
        variant: 'cumulative-inclusive',
        invocationCount: cells,
        bindings: [
          {name: 'cumulative', view: cumulative, type: 'u32', access: 'read_write'},
          {name: 'cellWeights', view: cellWeights, type: 'u32', access: 'read'}
        ],
        declarations: SCAN_TOTAL_WGSL,
        body: 'cumulative[cumulativeOffset + index] = getSaturatedScanSum(cumulative[cumulativeOffset + index], cellWeights[cellWeightsOffset + index]);'
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-weight-total`,
        operation: OPERATION,
        variant: 'weight-total',
        bindings: [
          {name: 'cumulative', view: cumulative, type: 'u32', access: 'read'},
          ...(baselineMaximum
            ? [
                {
                  name: 'baselineMaximum',
                  view: baselineMaximum,
                  type: 'u32' as const,
                  access: 'read' as const
                }
              ]
            : []),
          {name: 'totals', view: totals, type: 'u32', access: 'read_write'}
        ],
        invocationCount: 1,
        declarations: common,
        // Invalid frame: the weight total overflows, or (Poisson) a baseline cell is negative or
        // not finite (word 1 of baselineMaximum, set by the block-maximum pass).
        body: `let weightTotal = cumulative[cumulativeOffset + ${cells - 1}u];
  totals[totalsOffset + 2u] = weightTotal;
  totals[totalsOffset + 5u] = max(totals[totalsOffset + 5u], max(u32(weightTotal > MAXIMUM_COUNT), ${baselineMaximum ? 'baselineMaximum[baselineMaximumOffset + 1u]' : '0u'}));
  if (totals[totalsOffset + 5u] != 0u) { totals[totalsOffset] = 0u; }`
      })
    );
  }
}

/** create Scan Draw Node Factory. @internal */
function createScanDrawNodeFactory<Parameters>(context: SpatialScanCommandContext<Parameters>) {
  const {
    graph,
    id,
    model,
    parameters,
    population,
    zoneTotals,
    bucketTotals,
    zoneCumulative,
    bucketCumulative,
    totals,
    cumulative,
    counts,
    parallelDraws,
    drawInvocationCount,
    batchGate,
    withParameters
  } = context;
  // Draws the replicates of the running batch into table slots 1..R. A replicate is identified by
  // its global index `totals[4] + local`, which keys its Philox stream, so the draws do not depend
  // on the batch size.
  let createDrawNode: (batch: number) => GPUCommandNode<Parameters>;
  if (model === 'poisson') {
    createDrawNode = batch =>
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-scatter-${batch}`,
        ...batchGate.getGate(1),
        operation: OPERATION,
        variant: 'scatter',
        bindings: [
          {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
          {name: 'totals', view: totals, type: 'u32', access: 'read'},
          {name: 'cumulative', view: cumulative, type: 'u32', access: 'read'},
          {name: 'counts', view: counts, type: 'atomic<u32>', access: 'read_write'}
        ],
        invocationCount: drawInvocationCount,
        declarations: `${PERMUTATION_RANDOM_WGSL}
${SCAN_DRAW_INTERVAL_WGSL}
${withParameters}
const CASE_BLOCKS: u32 = ${CASE_BLOCKS}u;
const SCAN_STREAM: u32 = ${SCAN_STREAM}u;`,
        body: `let localReplicate = index / CASE_BLOCKS;
  let replicate = totals[totalsOffset + 4u] + localReplicate;
  let blockIndex = index - localReplicate * CASE_BLOCKS;
  let totalCases = totals[totalsOffset];
  let totalWeight = totals[totalsOffset + 2u];
  if (replicate >= readPermutations() || totalWeight == 0u) {
    return;
  }
  let interval = getScanDrawInterval(totalCases, CASE_BLOCKS, blockIndex);
  let first = interval.first;
  let stop = interval.stop;
  var stream = createPhiloxStream(readSeedKey(), replicate, blockIndex, SCAN_STREAM);
  for (var draw = first; draw < stop; draw++) {
    // Multiply-high without rejection on purpose: the f32 weight total differs by an ulp between
    // devices, and a rejection test would turn that into a different stream. The bias is below one
    // part in the smallest cell weight (cells hold at least hundreds of units of 2^31).
    let drawTarget = getPhiloxMultiplyHigh(nextPhiloxUint32(&stream), totalWeight);
    var low = 0u;
    var high = CELLS;
    while (low < high) {
      let middle = low + (high - low) / 2u;
      if (cumulative[cumulativeOffset + middle] > drawTarget) {
        high = middle;
      } else {
        low = middle + 1u;
      }
    }
    atomicAdd(&counts[countsOffset + (localReplicate + 1u) * CELLS + low], 1u);
  }`
      });
  } else if (parallelDraws && model === 'bernoulli') {
    createDrawNode = batch =>
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-draw-labels-parallel-${batch}`,
        ...batchGate.getGate(1),
        operation: OPERATION,
        variant: 'draw-labels-parallel',
        bindings: [
          {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
          {name: 'totals', view: totals, type: 'u32', access: 'read'},
          {name: 'cumulative', view: cumulative, type: 'u32', access: 'read'},
          {name: 'counts', view: counts, type: 'atomic<u32>', access: 'read_write'}
        ],
        workgroupSize: PARALLEL_DRAW_WORKGROUP_SIZE,
        invocationCount: drawInvocationCount,
        guardIndex: false,
        declarations: `${PERMUTATION_RANDOM_WGSL}
${getPermutationShuffleWGSL(SCAN_STREAM, PERMUTATION_SHUFFLE_FULL_RANGE_ROUNDS)}
${SCAN_DRAW_INTERVAL_WGSL}
${withParameters}
const DRAW_BLOCKS: u32 = ${PARALLEL_DRAW_BLOCKS}u;
const DRAW_SIZE: u32 = ${PARALLEL_DRAW_WORKGROUP_SIZE}u;`,
        // One invocation per draw: draw `d` of a replicate selects individual shuffle(d) of the
        // fixed population (a uniform sample without replacement of C individuals, the
        // multivariate hypergeometric law) and adds one to the cell that owns it. A workgroup
        // owns a contiguous chunk of the C draws of one replicate and loads the replicate's
        // shuffle rounds once.
        body: `let workgroup = index / DRAW_SIZE;
  let localReplicate = workgroup / DRAW_BLOCKS;
  let block = workgroup - localReplicate * DRAW_BLOCKS;
  let replicate = totals[totalsOffset + 4u] + localReplicate;
  let totalCases = totals[totalsOffset];
  let totalPopulation = totals[totalsOffset + 2u];
  let isLive = index < INVOCATION_COUNT && replicate < readPermutations() && totalPopulation > 0u;
  if (isLive) {
    loadSwapOrNotRounds(readSeedKey(), replicate, totalPopulation, localInvocationIndex, DRAW_SIZE);
  }
  workgroupBarrier();
  if (!isLive) {
    return;
  }
  let interval = getScanDrawInterval(totalCases, DRAW_BLOCKS, block);
  // Iterate relative positions: adding a lane or incrementing an absolute draw can wrap at uint32.
  for (var position = localInvocationIndex; position < interval.stop - interval.first; position += DRAW_SIZE) {
    let draw = interval.first + position;
    let individual = getSwapOrNotPermutationIndex(draw, totalPopulation);
    var low = 0u;
    var high = CELLS;
    while (low < high) {
      let middle = low + (high - low) / 2u;
      if (cumulative[cumulativeOffset + middle] > individual) {
        high = middle;
      } else {
        low = middle + 1u;
      }
    }
    atomicAdd(&counts[countsOffset + (localReplicate + 1u) * CELLS + low], 1u);
  }`
      });
  } else if (parallelDraws) {
    createDrawNode = batch =>
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-draw-times-parallel-${batch}`,
        ...batchGate.getGate(1),
        operation: OPERATION,
        variant: 'draw-times-parallel',
        bindings: [
          {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
          {name: 'totals', view: totals, type: 'u32', access: 'read'},
          {name: 'zoneCumulative', view: zoneCumulative!, type: 'u32', access: 'read'},
          {name: 'bucketCumulative', view: bucketCumulative!, type: 'u32', access: 'read'},
          {name: 'counts', view: counts, type: 'atomic<u32>', access: 'read_write'}
        ],
        workgroupSize: PARALLEL_DRAW_WORKGROUP_SIZE,
        invocationCount: drawInvocationCount,
        guardIndex: false,
        declarations: `${PERMUTATION_RANDOM_WGSL}
${getPermutationShuffleWGSL(SCAN_STREAM, PERMUTATION_SHUFFLE_FULL_RANGE_ROUNDS)}
${SCAN_DRAW_INTERVAL_WGSL}
${withParameters}
const DRAW_BLOCKS: u32 = ${PARALLEL_DRAW_BLOCKS}u;
const DRAW_SIZE: u32 = ${PARALLEL_DRAW_WORKGROUP_SIZE}u;`,
        // One invocation per case: case `d` (cases are ordered by zone) takes the time of rank
        // shuffle(d) in the ordered multiset of case times, which permutes the times over the
        // case locations with both margins fixed.
        body: `let workgroup = index / DRAW_SIZE;
  let localReplicate = workgroup / DRAW_BLOCKS;
  let block = workgroup - localReplicate * DRAW_BLOCKS;
  let replicate = totals[totalsOffset + 4u] + localReplicate;
  let totalCases = totals[totalsOffset];
  let isLive = index < INVOCATION_COUNT && replicate < readPermutations() && totalCases > 0u;
  if (isLive) {
    loadSwapOrNotRounds(readSeedKey(), replicate, totalCases, localInvocationIndex, DRAW_SIZE);
  }
  workgroupBarrier();
  if (!isLive) {
    return;
  }
  let interval = getScanDrawInterval(totalCases, DRAW_BLOCKS, block);
  // Iterate relative positions: adding a lane or incrementing an absolute draw can wrap at uint32.
  for (var position = localInvocationIndex; position < interval.stop - interval.first; position += DRAW_SIZE) {
    let draw = interval.first + position;
    var zoneLow = 0u;
    var zoneHigh = ZONES;
    while (zoneLow < zoneHigh) {
      let middle = zoneLow + (zoneHigh - zoneLow) / 2u;
      if (zoneCumulative[zoneCumulativeOffset + middle] > draw) {
        zoneHigh = middle;
      } else {
        zoneLow = middle + 1u;
      }
    }
    let rank = getSwapOrNotPermutationIndex(draw, totalCases);
    var bucketLow = 0u;
    var bucketHigh = BUCKETS;
    while (bucketLow < bucketHigh) {
      let middle = bucketLow + (bucketHigh - bucketLow) / 2u;
      if (bucketCumulative[bucketCumulativeOffset + middle] > rank) {
        bucketHigh = middle;
      } else {
        bucketLow = middle + 1u;
      }
    }
    atomicAdd(&counts[countsOffset + (localReplicate + 1u) * CELLS + zoneLow * BUCKETS + bucketLow], 1u);
  }`
      });
  } else if (model === 'bernoulli') {
    createDrawNode = batch =>
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-draw-labels-${batch}`,
        ...batchGate.getGate(1),
        operation: OPERATION,
        variant: 'draw-labels',
        bindings: [
          {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
          {name: 'totals', view: totals, type: 'u32', access: 'read'},
          {name: 'cumulative', view: cumulative, type: 'u32', access: 'read'},
          {name: 'population', view: population!, type: 'u32', access: 'read'},
          {name: 'counts', view: counts, type: 'u32', access: 'read_write'}
        ],
        invocationCount: drawInvocationCount,
        declarations: `${PERMUTATION_RANDOM_WGSL}
${withParameters}
const SCAN_STREAM: u32 = ${SCAN_STREAM}u;`,
        // One replicate per invocation: a random permutation of the case labels over the fixed
        // population is a uniform draw of C individuals without replacement. A draw picks a cell
        // in proportion to its population and accepts it with the share of its individuals not
        // yet chosen, which makes the cell probabilities proportional to the remaining
        // individuals (multivariate hypergeometric). When more than half the individuals are
        // cases the controls are drawn instead and the counts complemented, so at least half of
        // the draws are accepted.
        body: `let localReplicate = index;
  let replicate = totals[totalsOffset + 4u] + localReplicate;
  let totalCases = totals[totalsOffset];
  let totalPopulation = totals[totalsOffset + 2u];
  if (replicate >= readPermutations() || totalPopulation == 0u) {
    return;
  }
  let complement = totalCases > totalPopulation - totalCases;
  let drawCount = select(totalCases, totalPopulation - totalCases, complement);
  var stream = createPhiloxStream(readSeedKey(), replicate, 0u, SCAN_STREAM);
  let row = countsOffset + (localReplicate + 1u) * CELLS;
  var drawn = 0u;
  while (drawn < drawCount) {
    let drawTarget = nextPhiloxBelow(&stream, totalPopulation);
    var low = 0u;
    var high = CELLS;
    while (low < high) {
      let middle = low + (high - low) / 2u;
      if (cumulative[cumulativeOffset + middle] > drawTarget) {
        high = middle;
      } else {
        low = middle + 1u;
      }
    }
    let cellPopulation = population[populationOffset + low];
    let unchosen = cellPopulation - counts[row + low];
    if (nextPhiloxBelow(&stream, max(cellPopulation, 1u)) < unchosen) {
      counts[row + low] += 1u;
      drawn++;
    }
  }
  if (complement) {
    for (var cell = 0u; cell < CELLS; cell++) {
      counts[row + cell] = population[populationOffset + cell] - counts[row + cell];
    }
  }`
      });
  } else {
    createDrawNode = batch =>
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-draw-times-${batch}`,
        ...batchGate.getGate(1),
        operation: OPERATION,
        variant: 'draw-times',
        bindings: [
          {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
          {name: 'totals', view: totals, type: 'u32', access: 'read'},
          {name: 'zoneTotals', view: zoneTotals!, type: 'u32', access: 'read'},
          {name: 'bucketTotals', view: bucketTotals!, type: 'u32', access: 'read'},
          {name: 'counts', view: counts, type: 'u32', access: 'read_write'}
        ],
        invocationCount: drawInvocationCount,
        declarations: `${PERMUTATION_RANDOM_WGSL}
${withParameters}
const SCAN_STREAM: u32 = ${SCAN_STREAM}u;`,
        // One replicate per invocation: the case times are permuted over the case locations. Each
        // zone in index order takes its cases' times without replacement from the times left, so
        // both margins stay fixed and the table is a multivariate hypergeometric draw.
        body: `let localReplicate = index;
  let replicate = totals[totalsOffset + 4u] + localReplicate;
  if (replicate >= readPermutations()) {
    return;
  }
  var remaining: array<u32, BUCKETS>;
  for (var bucket = 0u; bucket < BUCKETS; bucket++) {
    remaining[bucket] = bucketTotals[bucketTotalsOffset + bucket];
  }
  var left = totals[totalsOffset];
  var stream = createPhiloxStream(readSeedKey(), replicate, 0u, SCAN_STREAM);
  let row = countsOffset + (localReplicate + 1u) * CELLS;
  for (var zone = 0u; zone < ZONES; zone++) {
    let zoneCases = zoneTotals[zoneTotalsOffset + zone];
    for (var draw = 0u; draw < zoneCases; draw++) {
      let drawTarget = nextPhiloxBelow(&stream, left);
      var accumulated = 0u;
      var chosen = BUCKETS - 1u;
      for (var bucket = 0u; bucket < BUCKETS; bucket++) {
        accumulated += remaining[bucket];
        if (drawTarget < accumulated) {
          chosen = bucket;
          break;
        }
      }
      counts[row + zone * BUCKETS + chosen] += 1u;
      remaining[chosen] -= 1u;
      left -= 1u;
    }
  }`
      });
  }

  return createDrawNode;
}

/** append Scan Observed Search Nodes. @internal */
function appendScanObservedSearchNodes<Parameters>(context: SpatialScanCommandContext<Parameters>) {
  const {
    graph,
    id,
    zones,
    usableZones,
    model,
    prospective,
    separationWGSL,
    cases,
    parameters,
    statistics,
    cells,
    batchReplicates,
    neighbors,
    distances,
    weights,
    zoneTotals,
    totals,
    counts,
    evaluateGroups,
    centerBest,
    batchGate,
    common,
    withParameters,
    likelihood,
    createNearestNodes,
    nodes
  } = context;
  // Slot 0 of the count table is the observed data; each batch clears and refills slots 1..R.
  nodes.push(
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-init-counts`,
      operation: OPERATION,
      variant: 'init-counts',
      bindings: [
        {name: 'cases', view: cases, type: 'u32', access: 'read'},
        {name: 'counts', view: counts, type: 'u32', access: 'read_write'},
        {name: 'statistics', view: statistics, type: 'u32', access: 'read_write'},
        {name: 'centerBest', view: centerBest, type: 'u32', access: 'read_write'}
      ],
      invocationCount: Math.max(cells, statistics.length, zones * CENTER_WORDS),
      declarations: `${common}
const STATISTIC_WORDS: u32 = ${statistics.length}u;`,
      // The same pass zeroes `statistics` (0 bits are 0.0), the target of the evaluate maxima.
      body: `// Clear observed records on every encoding, including invalid frames.
  if (index < ZONES * CENTER_WORDS) { centerBest[centerBestOffset + index] = 0u; }
  if (index < CELLS) {
    counts[countsOffset + index] = cases[casesOffset + index];
  }
  if (index < STATISTIC_WORDS) {
    statistics[statisticsOffset + index] = 0u;
  }`
    })
  );

  if (usableZones < zones) nodes.push(...createNearestNodes());
  nodes.push(
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-window-limit`,
      operation: OPERATION,
      variant: 'window-limit',
      bindings: [
        {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
        {name: 'neighbors', view: neighbors, type: 'u32', access: 'read'},
        ...(usableZones < zones
          ? [{name: 'distances', view: distances, type: 'u32' as const, access: 'read' as const}]
          : []),
        ...(model === 'space-time-permutation'
          ? [
              {
                name: 'zoneTotals',
                view: zoneTotals!,
                type: 'u32' as const,
                access: 'read' as const
              }
            ]
          : [{name: 'baseline', view: weights, type: 'f32' as const, access: 'read' as const}]),
        {name: 'totals', view: totals, type: 'u32', access: 'read'},
        {name: 'centerBest', view: centerBest, type: 'u32', access: 'read_write'}
      ],
      invocationCount: zones,
      declarations: `${withParameters}
${UINT64_WGSL}
${model === 'space-time-permutation' ? '' : SCAN_EXACT_POPULATION_ACCUMULATOR_WGSL + SCAN_EXACT_POPULATION_LIMIT_WGSL}`,
      // Word 0: the number of nearest zones whose cumulative population stays within the limit
      // (the population share governs; the per-frame zone limit may lower it). Word 1: 1 when the
      // compile-time capacity ended the list while the next zone would still have fit.
      body: `${
        model === 'space-time-permutation'
          ? `// floor(C * fraction), exactly for the packed float32 fraction and uint32 margins.
  let fractionBits = bitcast<u32>(readMaximumFraction());
  let exponent = (fractionBits >> 23u) & 255u;
  let significand = (fractionBits & 0x7fffffu) | 0x800000u;
  let product = multiplyUint32Wide(totals[totalsOffset], significand);
  let scaled = shiftRightUint64(product, 150u - exponent);
  let limit = scaled.y;`
          : 'preparePopulationLimit(readMaximumFraction());'
      }
  let maximumZones = readMaximumZones();
  let requestedMaximumZones = max(1u, parameters[parametersOffset + 4u]);
  let wholePopulation = readMaximumFraction() == 1.0;
  var populated = ${model === 'space-time-permutation' ? '0u' : '0.0'};${model === 'space-time-permutation' ? '' : '\n  resetBoundaryPopulation();'}
  var slots = 0u;
  var exceeded = false;
  for (var slot = 0u; slot < maximumZones; slot++) {
    let zone = neighbors[neighborsOffset + index * LIST + slot];
    ${
      model === 'space-time-permutation'
        ? 'populated += zoneTotals[zoneTotalsOffset + zone];'
        : `for (var bucket = 0u; bucket < BUCKETS; bucket++) {
      addBoundaryPopulationBits(bitcast<u32>(baseline[baselineOffset + zone * BUCKETS + bucket]));
    }
    populated = readBoundaryPopulation();`
    }
    if (!wholePopulation && ${model === 'space-time-permutation' ? 'populated > limit' : '!isBoundaryPopulationEligible()'}) {
      exceeded = true;
      break;
    }
    slots = slot + 1u;
  }
  var truncated = 0u;
  if (!exceeded && USABLE < ZONES && slots == USABLE && maximumZones == USABLE) {
    var nextZoneCount = USABLE + 1u;
    let zone = neighbors[neighborsOffset + index * LIST + USABLE];
    ${
      model === 'space-time-permutation'
        ? 'populated += zoneTotals[zoneTotalsOffset + zone];'
        : `for (var bucket = 0u; bucket < BUCKETS; bucket++) {
      addBoundaryPopulationBits(bitcast<u32>(baseline[baselineOffset + zone * BUCKETS + bucket]));
    }
    populated = readBoundaryPopulation();`
    }
    ${
      usableZones < zones
        ? `if (readWindowShape() == 0u) {
      // Discovery includes every member of the lookahead distance tie in this population.
      populated = ${model === 'space-time-permutation' ? '' : 'bitcast<f32>'}(distances[distancesOffset + ZONES * LIST + index]);
      nextZoneCount = distances[distancesOffset + ZONES * (LIST + 1u) + index];
      ${
        model === 'space-time-permutation'
          ? ''
          : `for (var word = 0u; word < 10u; word++) {
        boundaryPopulationWords[word] = distances[distancesOffset + ZONES * (LIST + 2u) + index * 10u + word];
      }`
      }
    }`
        : ''
    }
    truncated = select(0u, 1u, (wholePopulation || ${model === 'space-time-permutation' ? 'populated <= limit' : 'isBoundaryPopulationEligible()'}) && nextZoneCount <= requestedMaximumZones);
  }
  centerBest[centerBestOffset + WINDOW_INFO_START + index * 2u] = slots;
  centerBest[centerBestOffset + WINDOW_INFO_START + index * 2u + 1u] = truncated;`
    })
  );

  // The observed slot is evaluated once and records each center's best window; a batch evaluates
  // its replicates (global index `totals[4] + local`) and folds each replicate's maximum into
  // its row of `statistics`. The window loops and the maximum are the same for both, and the
  // maximum is order independent, so a replicate's value does not depend on the batch layout.
  const createEvaluateNode = (observed: boolean, batch: number) =>
    createWGSLKernelNode<Parameters>(graph, {
      id: observed ? `${id}-evaluate` : `${id}-batch-evaluate-${batch}`,
      operation: OPERATION,
      variant: observed ? 'evaluate' : 'batch-evaluate',
      ...(observed ? {} : batchGate.getGate(2)),
      bindings: [
        {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
        {name: 'neighbors', view: neighbors, type: 'u32', access: 'read'},
        {name: 'distances', view: distances, type: 'f32', access: 'read'},
        {name: 'counts', view: counts, type: 'u32', access: 'read'},
        {name: 'baseline', view: weights, type: 'f32', access: 'read'},
        {name: 'totals', view: totals, type: 'u32', access: 'read'},
        {name: 'statistics', view: statistics, type: 'atomic<u32>', access: 'read_write'},
        {
          name: 'centerBest',
          view: centerBest,
          type: 'u32',
          access: observed ? 'read_write' : 'read'
        }
      ],
      // One workgroup per (replicate, 256 consecutive centers); every invocation reaches the
      // barriers, so the body is unguarded.
      invocationCount: (observed ? 1 : batchReplicates) * evaluateGroups * EVALUATE_WORKGROUP_SIZE,
      workgroupSize: EVALUATE_WORKGROUP_SIZE,
      guardIndex: false,
      declarations: `${withParameters}
${likelihood}
${model === 'space-time-permutation' ? '' : SCAN_EXACT_POPULATION_ACCUMULATOR_WGSL}
${observed ? separationWGSL : ''}
const EVALUATE_GROUPS: u32 = ${evaluateGroups}u;
const EVALUATE_SIZE: u32 = ${EVALUATE_WORKGROUP_SIZE}u;
var<workgroup> maxima: array<f32, ${EVALUATE_WORKGROUP_SIZE}>;`,
      body: `let group = index / EVALUATE_SIZE;
  let localReplicate = group / EVALUATE_GROUPS;
  let center = (group - localReplicate * EVALUATE_GROUPS) * EVALUATE_SIZE + localInvocationIndex;
  ${
    observed
      ? `let slot = 0u;
  let statisticRow = 0u;
  let isLive = true;`
      : `let replicate = totals[totalsOffset + 4u] + localReplicate;
  let slot = localReplicate + 1u;
  let statisticRow = replicate + 1u;
  let isLive = replicate < readPermutations();`
  }
  var best = 0.0;
  if (isLive && center < ZONES && totals[totalsOffset + 5u] == 0u) {
  let totalCases = f32(totals[totalsOffset]);
  let totalBaseline = bitcast<f32>(totals[totalsOffset + 1u]);
  let maximumBuckets = readMaximumBuckets();
  let direction = readRateDirection();
  let nearestShape = readWindowShape() == 1u;
  let windowSlots = centerBest[centerBestOffset + WINDOW_INFO_START + center * 2u];
  let slotStart = slot * CELLS;
  var caseSums: array<u32, BUCKETS>;
  var baselineSums: ${model === 'space-time-permutation' ? 'array<f32, BUCKETS>' : 'array<array<u32, 10>, BUCKETS>'};
  var bestZones = 0u;
  var bestFirst = 0u;
  var bestLast = 0u;
  var bestCases = 0.0;
  var bestExpected = 0.0;
  for (var slotIndex = 0u; slotIndex < windowSlots; slotIndex++) {
    let zone = neighbors[neighborsOffset + center * LIST + slotIndex];
    for (var bucket = 0u; bucket < BUCKETS; bucket++) {
      caseSums[bucket] = getSaturatedScanSum(caseSums[bucket], counts[countsOffset + slotStart + zone * BUCKETS + bucket]);
      ${
        model === 'space-time-permutation'
          ? 'baselineSums[bucket] += baseline[baselineOffset + zone * BUCKETS + bucket];'
          : `for (var word = 0u; word < 10u; word++) { boundaryPopulationWords[word] = baselineSums[bucket][word]; }
      addBoundaryPopulationBits(bitcast<u32>(baseline[baselineOffset + zone * BUCKETS + bucket]));
      for (var word = 0u; word < 10u; word++) { baselineSums[bucket][word] = boundaryPopulationWords[word]; }`
      }
    }
    // A circle never ends between two zones at the same distance.
    let separated = nearestShape || slotIndex + 1u >= ZONES ||
      distances[distancesOffset + center * LIST + slotIndex] < distances[distancesOffset + center * LIST + slotIndex + 1u];
    if (!separated) {
      continue;
    }
    for (var first = ${prospective ? 'BUCKETS - min(maximumBuckets, BUCKETS)' : '0u'}; first < BUCKETS; first++) {
      var windowCases = 0u;
      var windowBaseline = 0.0;
      ${model === 'space-time-permutation' ? '' : 'resetBoundaryPopulation();'}
      for (var last = first; last < min(first + maximumBuckets, BUCKETS); last++) {
        windowCases = getSaturatedScanSum(windowCases, caseSums[last]);
        ${
          model === 'space-time-permutation'
            ? 'windowBaseline += baselineSums[last];'
            : `for (var word = 0u; word < 10u; word++) { addBoundaryPopulationWord(word, baselineSums[last][word]); }
        windowBaseline = readBoundaryPopulation();`
        }
        ${prospective ? 'if (last != BUCKETS - 1u) { continue; }' : ''}
        let ratio = getLogLikelihoodRatio(f32(windowCases), windowBaseline, totalCases, totalBaseline, direction);
        if (ratio > best) {
          best = ratio;
          bestZones = slotIndex + 1u;
          bestFirst = first;
          bestLast = last;
          bestCases = f32(windowCases);
          bestExpected = getExpectedCases(windowBaseline, totalCases, totalBaseline);
        }
      }
    }
  }
  ${
    observed
      ? `  if (slot == 0u) {
    let record = centerBestOffset + center * CENTER_WORDS;
    centerBest[record] = bitcast<u32>(best);
    centerBest[record + 1u] = bestZones;
    centerBest[record + 2u] = bestFirst;
    centerBest[record + 3u] = bestLast;
    centerBest[record + 4u] = bitcast<u32>(bestCases);
    centerBest[record + 5u] = bitcast<u32>(bestExpected);
    centerBest[record + 6u] = centerBest[centerBestOffset + WINDOW_INFO_START + center * 2u + 1u];
    // Squared radius in context units: decode the key of the farthest zone.
    centerBest[record + 7u] = select(
      0u,
      bitcast<u32>(getSquaredMeters(distances[distancesOffset + center * LIST + max(bestZones, 1u) - 1u])),
      bestZones > 0u
    );
  }
`
      : ''
  }
  }
  // Workgroup max of the window maxima, then one atomicMax per workgroup: LLRs are
  // non-negative, so their f32 bits order as u32, and max is order independent (deterministic).
  maxima[localInvocationIndex] = best;
  workgroupBarrier();
  for (var stride = EVALUATE_SIZE / 2u; stride > 0u; stride = stride / 2u) {
    if (localInvocationIndex < stride) {
      maxima[localInvocationIndex] = max(maxima[localInvocationIndex], maxima[localInvocationIndex + stride]);
    }
    workgroupBarrier();
  }
  if (localInvocationIndex == 0u && maxima[0] > 0.0) {
    atomicMax(&statistics[statisticsOffset + statisticRow], bitcast<u32>(maxima[0]));
  }`
    });

  nodes.push(createEvaluateNode(true, 0));

  return createEvaluateNode;
}

/** append Scan Replicate Nodes. @internal */
function appendScanReplicateNodes<Parameters>(
  context: SpatialScanCommandContext<Parameters>,
  createDrawNode: (batch: number) => GPUCommandNode<Parameters>,
  createEvaluateNode: (observed: boolean, batch: number) => GPUCommandNode<Parameters>
) {
  const {
    graph,
    id,
    parameters,
    cells,
    batchReplicates,
    batchCount,
    totals,
    counts,
    batchGate,
    common,
    withParameters,
    nodes
  } = context;
  for (let batch = 0; batch < batchCount; batch++) {
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-batch-control-${batch}`,
        operation: OPERATION,
        variant: 'batch-control',
        bindings: [
          {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
          {name: 'totals', view: totals, type: 'u32', access: 'read_write'},
          batchGate.binding
        ],
        invocationCount: 1,
        declarations: withParameters,
        // Replicates before scan batch: the cursor advances on the GPU, so every batch shares one
        // pipeline. A batch starting at or past the per-frame count is disarmed.
        body: `let base = totals[totalsOffset + 3u];
  totals[totalsOffset + 4u] = base;
  totals[totalsOffset + 3u] = base + BATCH_REPLICATES;
  if (base < readPermutations() && totals[totalsOffset + 5u] == 0u) {
    ${batchGate.armWGSL}
  } else {
    ${batchGate.disarmWGSL}
  }`
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-batch-clear-${batch}`,
        operation: OPERATION,
        variant: 'batch-clear',
        ...batchGate.getGate(0),
        bindings: [{name: 'counts', view: counts, type: 'u32', access: 'read_write'}],
        invocationCount: batchReplicates * cells,
        declarations: common,
        // Slots 1..R; slot 0 keeps the observed counts.
        body: `counts[countsOffset + CELLS + index] = 0u;`
      }),
      createDrawNode(batch),
      createEvaluateNode(false, batch)
    );
  }
}

/** append Scan Cluster Nodes. @internal */
function appendScanClusterNodes<Parameters>(context: SpatialScanCommandContext<Parameters>) {
  const {
    graph,
    id,
    zones,
    listLength,
    maximumClusters,
    parameters,
    clusterIndices,
    clusterStatistics,
    statistics,
    zoneStatistics,
    zoneBlocks,
    neighbors,
    members,
    totals,
    centerBest,
    alive,
    partials,
    state,
    roundGate,
    getRoundGate,
    armRoundGateWGSL,
    disarmRoundGateWGSL,
    common,
    withParameters,
    nodes
  } = context;
  nodes.push(
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-select-init`,
      operation: OPERATION,
      variant: 'select-init',
      bindings: [
        {name: 'centerBest', view: centerBest, type: 'u32', access: 'read'},
        {name: 'alive', view: alive, type: 'u32', access: 'read_write'},
        {name: 'members', view: members, type: 'u32', access: 'read_write'},
        {name: 'state', view: state, type: 'u32', access: 'read_write'},
        {name: 'clusterIndices', view: clusterIndices, type: 'u32', access: 'read_write'},
        {name: 'clusterStatistics', view: clusterStatistics, type: 'f32', access: 'read_write'},
        {name: 'roundDispatch', view: roundGate, type: 'u32', access: 'read_write'},
        ...(zoneStatistics
          ? [
              {
                name: 'zoneStatistics',
                view: zoneStatistics,
                type: 'f32' as const,
                access: 'read_write' as const
              }
            ]
          : [])
      ],
      invocationCount: Math.max(zones, maximumClusters, 8),
      declarations: `${common}
const CLUSTERS: u32 = ${maximumClusters}u;`,
      body: `if (index < ZONES) {
    let best = bitcast<f32>(centerBest[centerBestOffset + index * CENTER_WORDS]);
    alive[aliveOffset + index] = select(0u, 1u, best > 0.0);
    members[membersOffset + index] = 0u;
    ${zoneStatistics ? 'zoneStatistics[zoneStatisticsOffset + index] = best;' : ''}
  }
  if (index < 8u) {
    state[stateOffset + index] = 0u;
  }
  if (index == 0u) {
    ${armRoundGateWGSL}
  }
  if (index < CLUSTERS) {
    for (var word = 0u; word < ${GPU_SPATIAL_SCAN_STATISTIC_INDEX_WORDS}u; word++) {
      clusterIndices[clusterIndicesOffset + index * ${GPU_SPATIAL_SCAN_STATISTIC_INDEX_WORDS}u + word] = 0u;
    }
    for (var word = 0u; word < ${GPU_SPATIAL_SCAN_STATISTIC_STATISTIC_WORDS}u; word++) {
      clusterStatistics[clusterStatisticsOffset + index * ${GPU_SPATIAL_SCAN_STATISTIC_STATISTIC_WORDS}u + word] = 0.0;
    }
  }`
    })
  );

  // Invalid totals cannot arm selection, even if a previous encoding found a cluster.
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-select-validity`,
      operation: OPERATION,
      variant: 'select-validity',
      invocationCount: zones,
      bindings: [
        {name: 'totals', view: totals, type: 'u32', access: 'read'},
        {name: 'alive', view: alive, type: 'u32', access: 'read_write'},
        {name: 'state', view: state, type: 'u32', access: 'read_write'},
        {name: 'roundDispatch', view: roundGate, type: 'u32', access: 'read_write'}
      ],
      body: `if (totals[totalsOffset + 5u] != 0u) {
        alive[aliveOffset + index] = 0u;
        if (index == 0u) { state[stateOffset + 4u] = 1u; ${disarmRoundGateWGSL} }
      }`
    })
  );

  for (let round = 0; round < maximumClusters; round++) {
    nodes.push(
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-round-members-${round}`,
        operation: OPERATION,
        variant: 'round-members',
        ...getRoundGate(0),
        bindings: [
          {name: 'state', view: state, type: 'u32', access: 'read'},
          {name: 'neighbors', view: neighbors, type: 'u32', access: 'read'},
          {name: 'members', view: members, type: 'u32', access: 'read_write'}
        ],
        invocationCount: listLength,
        declarations: common,
        // Marks the zones of the cluster selected last (clusters never overlap, so the marks of
        // earlier clusters stay valid).
        body: `if (state[stateOffset + 3u] == 0u || index >= state[stateOffset + 2u]) {
    return;
  }
  let zone = neighbors[neighborsOffset + state[stateOffset + 1u] * LIST + index];
  members[membersOffset + zone] = 1u;`
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-round-mask-${round}`,
        operation: OPERATION,
        variant: 'round-mask',
        ...getRoundGate(1),
        bindings: [
          {name: 'state', view: state, type: 'u32', access: 'read'},
          {name: 'neighbors', view: neighbors, type: 'u32', access: 'read'},
          {name: 'centerBest', view: centerBest, type: 'u32', access: 'read'},
          {name: 'members', view: members, type: 'u32', access: 'read'},
          {name: 'alive', view: alive, type: 'u32', access: 'read_write'}
        ],
        invocationCount: zones,
        declarations: common,
        // A cluster blocks every later window sharing a zone with it.
        body: `if (state[stateOffset + 3u] == 0u || alive[aliveOffset + index] == 0u) {
    return;
  }
  let ownZones = centerBest[centerBestOffset + index * CENTER_WORDS + 1u];
  for (var own = 0u; own < ownZones; own++) {
    if (members[membersOffset + neighbors[neighborsOffset + index * LIST + own]] == 1u) {
      alive[aliveOffset + index] = 0u;
      return;
    }
  }`
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-round-partials-${round}`,
        operation: OPERATION,
        variant: 'round-partials',
        ...getRoundGate(2),
        bindings: [
          {name: 'centerBest', view: centerBest, type: 'u32', access: 'read'},
          {name: 'alive', view: alive, type: 'u32', access: 'read'},
          {name: 'partials', view: partials, type: 'u32', access: 'read_write'}
        ],
        invocationCount: zoneBlocks,
        declarations: common,
        body: `var best = 0.0;
  var bestCenter = NO_CENTER;
  let first = index * ZONES_PER_BLOCK;
  for (var center = first; center < min(first + ZONES_PER_BLOCK, ZONES); center++) {
    let ratio = bitcast<f32>(centerBest[centerBestOffset + center * CENTER_WORDS]);
    if (alive[aliveOffset + center] == 1u && ratio > best) {
      best = ratio;
      bestCenter = center;
    }
  }
  partials[partialsOffset + index * 2u] = bitcast<u32>(best);
  partials[partialsOffset + index * 2u + 1u] = bestCenter;`
      }),
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-round-select-${round}`,
        operation: OPERATION,
        variant: 'round-select',
        bindings: [
          {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
          {name: 'partials', view: partials, type: 'u32', access: 'read'},
          {name: 'centerBest', view: centerBest, type: 'u32', access: 'read'},
          {name: 'roundDispatch', view: roundGate, type: 'u32', access: 'read_write'},
          {name: 'statistics', view: statistics, type: 'f32', access: 'read'},
          {name: 'state', view: state, type: 'u32', access: 'read_write'},
          {name: 'clusterIndices', view: clusterIndices, type: 'u32', access: 'read_write'},
          {name: 'clusterStatistics', view: clusterStatistics, type: 'f32', access: 'read_write'}
        ],
        // MAXIMUM_BLOCKS = 256 bounds zone partials;
        // GPU_SPATIAL_SCAN_STATISTIC_MAXIMUM_PERMUTATIONS = 99999 bounds replicate maxima.
        // contract-allow: single-invocation
        invocationCount: 1,
        declarations: withParameters,
        body: `if (state[stateOffset + 4u] == 1u) {
    return;
  }
  var best = 0.0;
  var bestCenter = NO_CENTER;
  for (var blockIndex = 0u; blockIndex < ZONE_BLOCKS; blockIndex++) {
    let ratio = bitcast<f32>(partials[partialsOffset + blockIndex * 2u]);
    let center = partials[partialsOffset + blockIndex * 2u + 1u];
    if (center != NO_CENTER && ratio > best) {
      best = ratio;
      bestCenter = center;
    }
  }
  if (bestCenter == NO_CENTER) {
    state[stateOffset + 3u] = 0u;
    state[stateOffset + 4u] = 1u;
    ${disarmRoundGateWGSL}
    return;
  }
  let count = state[stateOffset];
  let record = centerBestOffset + bestCenter * CENTER_WORDS;
  let zoneCount = centerBest[record + 1u];
  let observed = bitcast<f32>(centerBest[record + 4u]);
  let expected = bitcast<f32>(centerBest[record + 5u]);
  var exceeding = 0u;
  let permutations = readPermutations();
  for (var replicate = 1u; replicate <= permutations; replicate++) {
    if (statistics[statisticsOffset + replicate] >= best) {
      exceeding++;
    }
  }
  clusterIndices[clusterIndicesOffset + count * ${GPU_SPATIAL_SCAN_STATISTIC_INDEX_WORDS}u] = bestCenter;
  clusterIndices[clusterIndicesOffset + count * ${GPU_SPATIAL_SCAN_STATISTIC_INDEX_WORDS}u + 1u] = zoneCount;
  clusterIndices[clusterIndicesOffset + count * ${GPU_SPATIAL_SCAN_STATISTIC_INDEX_WORDS}u + 2u] = centerBest[record + 2u];
  clusterIndices[clusterIndicesOffset + count * ${GPU_SPATIAL_SCAN_STATISTIC_INDEX_WORDS}u + 3u] = centerBest[record + 3u];
  let statisticStart = clusterStatisticsOffset + count * ${GPU_SPATIAL_SCAN_STATISTIC_STATISTIC_WORDS}u;
  clusterStatistics[statisticStart] = best;
  clusterStatistics[statisticStart + 1u] = observed;
  clusterStatistics[statisticStart + 2u] = expected;
  clusterStatistics[statisticStart + 3u] = f32(exceeding + 1u) / f32(permutations + 1u);
  // Word 7 already holds squared distance in the context unit, not a separation key.
  clusterStatistics[statisticStart + 4u] = sqrt(bitcast<f32>(centerBest[record + 7u]));
  clusterStatistics[statisticStart + 5u] = observed / expected;
  clusterStatistics[statisticStart + 6u] = f32(centerBest[record + 6u]);
  state[stateOffset] = count + 1u;
  state[stateOffset + 1u] = bestCenter;
  state[stateOffset + 2u] = zoneCount;
  state[stateOffset + 3u] = 1u;`
      })
    );
  }
}

/** append Scan Publication Nodes. @internal */
function appendScanPublicationNodes<Parameters>(context: SpatialScanCommandContext<Parameters>) {
  const {
    graph,
    id,
    props,
    zones,
    parameters,
    clusterStatistics,
    statistics,
    summary,
    zoneStatistics,
    u32,
    totals,
    centerBest,
    state,
    withParameters,
    nodes
  } = context;
  const centerOverflow = u32('center-overflow', zones);
  const overflowPrefixes = u32('center-overflow-prefix', zones);
  nodes.push(
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-center-overflow`,
      operation: OPERATION,
      variant: 'center-overflow',
      invocationCount: zones,
      bindings: [
        {name: 'centerBest', view: centerBest, type: 'u32', access: 'read'},
        {name: 'centerOverflow', view: centerOverflow, type: 'u32', access: 'read_write'}
      ],
      body: `centerOverflow[centerOverflowOffset + index] = centerBest[centerBestOffset + index * ${CENTER_WORDS}u + 6u];`
    }),
    ...createScanOrderedPrefixNodes(graph, {
      id: `${id}-overflow-prefix`,
      operation: OPERATION,
      input: centerOverflow,
      output: overflowPrefixes,
      rowCount: zones
    })
  );
  nodes.push(
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-summary`,
      operation: OPERATION,
      variant: 'summary',
      bindings: [
        {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
        {name: 'state', view: state, type: 'u32', access: 'read'},
        {name: 'totals', view: totals, type: 'u32', access: 'read'},
        {name: 'overflowPrefixes', view: overflowPrefixes, type: 'u32', access: 'read'},
        {name: 'summary', view: summary, type: 'u32', access: 'read_write'}
      ],
      invocationCount: 1,
      declarations: withParameters,
      body: `summary[summaryOffset] = state[stateOffset];
  summary[summaryOffset + 1u] = totals[totalsOffset + 6u];
  summary[summaryOffset + 2u] = select(readPermutations(), 0u, totals[totalsOffset + 5u] != 0u);
  summary[summaryOffset + 3u] = overflowPrefixes[overflowPrefixesOffset + ZONES - 1u];`
    })
  );
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-invalid-count-status`,
      operation: OPERATION,
      variant: 'invalid-count-status',
      declarations: GET_NAN_WGSL,
      invocationCount: Math.max(
        statistics.length,
        clusterStatistics.length,
        zoneStatistics?.length ?? 0
      ),
      bindings: [
        {name: 'totals', view: totals, type: 'u32', access: 'read'},
        {name: 'statistics', view: statistics, type: 'f32', access: 'read_write'},
        {name: 'clusterStatistics', view: clusterStatistics, type: 'f32', access: 'read_write'},
        ...(zoneStatistics
          ? [
              {
                name: 'zoneStatistics',
                view: zoneStatistics,
                type: 'f32' as const,
                access: 'read_write' as const
              }
            ]
          : []),
        ...(props.output.status
          ? [
              {
                name: 'invalidCount',
                view: props.output.status.invalidCount,
                type: 'u32' as const,
                access: 'read_write' as const
              }
            ]
          : [])
      ],
      body: `let invalid = totals[totalsOffset + 5u] != 0u;
${props.output.status ? 'if (index == 0u) { invalidCount[invalidCountOffset] = totals[totalsOffset + 5u]; }' : ''}
if (invalid) {
 let missing = getNaN();
 if (index < ${statistics.length}u) { statistics[statisticsOffset + index] = missing; }
 if (index < ${clusterStatistics.length}u) { clusterStatistics[clusterStatisticsOffset + index] = missing; }
 ${zoneStatistics ? `if (index < ${zoneStatistics.length}u) { zoneStatistics[zoneStatisticsOffset + index] = missing; }` : ''}
}`
    })
  );
}

/** Overrides batch size for deterministic batch-independence tests. @internal */
export function createSpatialScanStatisticForTesting(
  props: GPUSpatialScanStatisticProps & {batchReplicates?: number}
): GPUSpatialScanStatistic {
  const {batchReplicates, ...publicProps} = props;
  return Reflect.construct(GPUSpatialScanStatistic, [
    publicProps,
    batchReplicates
  ]) as GPUSpatialScanStatistic;
}
