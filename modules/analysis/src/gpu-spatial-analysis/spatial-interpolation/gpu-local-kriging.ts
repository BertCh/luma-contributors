// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateInterpolationPorts} from './interpolation-view-validation';
import {
  createInterpolationNeighborhoodLossNodes,
  getInterpolationNeighborhoodLossViews,
  decodeInterpolationPredictionStatus,
  type InterpolationNeighborhoodWeights
} from './interpolation-neighborhood-loss';

import {snapshotInterpolationConstructionProps} from './interpolation-construction-snapshot';
import {validateOption} from '../../analysis-core/kernels/analysis-validation-error';

import {validateInterpolationOutputsDisjointFromInputs} from './interpolation-view-validation';

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphVectorView as GraphVectorView,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {SCALED_PLANAR_DISTANCE_WGSL} from '../../analysis-core/kernels/scaled-planar-distance-wgsl';
import {
  validateCapacity,
  validateFiniteNumber,
  validateNonZeroFiniteNumber,
  validateGPUStorageBindingByteLength,
  validateGraphViewsBelongToGraph,
  validateCommandNodeBudget,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPU_NEIGHBOR_SEARCH_MAXIMUM_K} from '../neighbor-search/gpu-neighbor-search';
import {getPackedPredictionAccessors} from '../../analysis-core/kernels/gpu-prediction-utils';
import {
  planGraphChunkGroups,
  createGraphChunkGroupKernelNode,
  GRAPH_CHUNK_GROUP_EXTRA_PARAMETER_OFFSET,
  validateGraphChunkGroupKernelSupport,
  sliceGraphChunkGroupView
} from '../../analysis-core/kernels/graph-chunk-groups';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges,
  type GraphChunkDispatchPlan
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  getNeighborSearchLatticeWGSL,
  getNearestNeighborSearchWGSL,
  getInsertNeighborWGSL
} from '../neighbor-search/neighbor-search-kernels';
import {getEquilibratedSolveWGSL} from './equilibrated-solve-wgsl';
import {createConditionalSimulationBlockNode} from './conditional-simulation-block-kernel';
import {
  getTiledEquilibratedSolveStorageBytes,
  getTiledEquilibratedSolveWGSL,
  INTERPOLATION_SOLVE_WORKGROUP_SIZE
} from './tiled-equilibrated-solve-wgsl';
import {
  createInterpolationSampleIndex,
  INTERPOLATION_GRID_COMMAND_NODE_ALLOWANCE,
  INTERPOLATION_GRID_LATTICE_WGSL,
  INTERPOLATION_GRID_RESCAN_WGSL,
  INTERPOLATION_GRID_TIE_TOLERANCE,
  type InterpolationSampleIndex
} from './interpolation-sample-index';
import {
  GPU_LOCAL_KRIGING_EXTENDED_MAXIMUM_STRUCTURE_COUNT,
  GPU_LOCAL_KRIGING_EXTENDED_MAXIMUM_VARIABLE_COUNT,
  LOCAL_KRIGING_LAYOUTS,
  getGPULocalKrigingParameterLength,
  getGPULocalKrigingParameterValues,
  getPerFramePredictionCovarianceWGSL,
  getPredictionCovarianceWGSL,
  validatePredictionCovariance,
  type GPUPredictionCovariance,
  type GPULocalKrigingSettings
} from './prediction-covariance';
import {
  createLocalKrigingParameterNodes,
  type LocalKrigingParameterState
} from './local-kriging-parameters';
import {
  createLocalKrigingFitParameterNode,
  snapshotLocalKrigingCoregionalizationFit,
  type LocalKrigingCoregionalizationFit
} from './local-kriging-fit-parameters';

export {getPredictionCovarianceWGSL, validatePredictionCovariance};
export type {GPUPredictionCovariance};

/** Bounds the private augmented dense system (up to eight drift columns) and cubic solve work. */
export const GPU_LOCAL_KRIGING_MAXIMUM_NEIGHBOR_COUNT = 32;
/** The 48 + 8 augmented system fits below WebGPU's 16 KiB minimum workgroup storage. */
export const GPU_LOCAL_KRIGING_TILED_MAXIMUM_NEIGHBOR_COUNT = 48;
/** Bounds cooperative workgroups per dispatch and the shared index candidate tile. */
const LOCAL_KRIGING_TILED_QUERY_COUNT = 2048;
/** The cooperative family dispatch uniform holds eight storage view offsets. */
const LOCAL_KRIGING_TILED_MAXIMUM_STORAGE_BINDINGS = 8;
/** Bounds the private quadrature weights and the quadratic within-support covariance evaluation. */
export const GPU_LOCAL_KRIGING_MAXIMUM_SUPPORT_COUNT = 64;

/**
 * Largest sample count that {@link GPULocalKrigingProps.sampleIndex} `'auto'` scans exhaustively.
 * Above it the candidates come from a `GPUNeighborSearch` grid. The value follows the brute-force
 * cut-over of the other indexed contributors (`URBAN_BRUTE_FORCE_MAXIMUM_SEGMENT_COUNT`).
 */
export const GPU_LOCAL_KRIGING_BRUTE_FORCE_MAXIMUM_SAMPLE_COUNT = 4096;

/**
 * Largest `samples * queries` distance tests of an explicit `sampleIndex: 'brute-force'`. One query
 * thread scans every sample, so the dispatch grows with the product; the value is the
 * exhaustive-scan ceiling of the point-cloud contributors (`GPU_POINT_CLOUD_MAXIMUM_BRUTE_FORCE_WORK`).
 */
export const GPU_LOCAL_KRIGING_MAXIMUM_BRUTE_FORCE_WORK = 2 ** 32;

/**
 * Smallest number of extra nearest candidates the grid index returns beyond `neighborCount`; the
 * index returns `neighborCount + max(neighborCount, 8)`. The index orders targets by float32
 * `dx^2 + dy^2` and the kriging kernel, like the scan, by `distance()` with ties to the lower row.
 * The extra candidates keep a distance tie at the `neighborCount`-th neighbor inside the list for
 * lattice-like inputs (rings of 4, 8 or 12 equidistant samples), so the per-query rescan below
 * stays rare.
 */
const LOCAL_KRIGING_INDEX_MINIMUM_CANDIDATE_MARGIN = 8;

/** Local dense systems retain the packed route's 32-thread workgroup size. */
const LOCAL_KRIGING_QUERY_WORKGROUP_SIZE = 32;

/** Below this radius, squared separations can lose their order in the float32 subnormal range. */
const LOCAL_KRIGING_SCALED_RADIUS_THRESHOLD_EXPONENT = -62;
const LOCAL_KRIGING_SCALED_RADIUS_THRESHOLD = 2 ** LOCAL_KRIGING_SCALED_RADIUS_THRESHOLD_EXPONENT;
/** Scaling by this power keeps even the smallest nonzero float32 separation normal. */
const LOCAL_KRIGING_RADIUS_SCALE_EXPONENT = 96;
const LOCAL_KRIGING_RADIUS_SCALE = 2 ** LOCAL_KRIGING_RADIUS_SCALE_EXPONENT;

// Compare represented coordinates even on devices that flush subnormal arithmetic. Both zeros
// denote the same position.
const SAME_SUPPORT_COORDINATE_WGSL = `fn sameSupportCoordinate(first: f32, second: f32) -> bool {
  let firstBits = bitcast<u32>(first);
  let secondBits = bitcast<u32>(second);
  return firstBits == secondBits || ((firstBits | secondBits) & 0x7fffffffu) == 0u;
}`;

const SCALED_KRIGING_SEARCH_DISTANCE_WGSL = `${SCALED_PLANAR_DISTANCE_WGSL}
fn getKrigingDistanceCoordinate(value: f32) -> PlanarDistanceValue {
  let bits = bitcast<u32>(value);
  let magnitude = bits & 0x7fffffffu;
  if (magnitude < 0x00800000u) {
    // Decode the subnormal before performing any float arithmetic on it.
    let mantissa = f32(magnitude);
    return getPlanarDistanceValue(select(mantissa, -mantissa, (bits & 0x80000000u) != 0u), -149i);
  }
  return getPlanarDistanceValue(value, 0i);
}
fn getKrigingDistanceDifference(first: f32, second: f32) -> PlanarDistanceValue {
  return addPlanarDistanceValues(getKrigingDistanceCoordinate(first),
    negatePlanarDistanceValue(getKrigingDistanceCoordinate(second)));
}
fn getKrigingSearchDistance(first: vec2<f32>, second: vec2<f32>, scaled: bool) -> f32 {
  if (!scaled) { return distance(first, second); }
  if (sameSupportCoordinate(first.x, second.x) && sameSupportCoordinate(first.y, second.y)) { return 0.0; }
  let displacement = PlanarDistanceVector(getKrigingDistanceDifference(first.x, second.x),
    getKrigingDistanceDifference(first.y, second.y));
  let separation = getPlanarDistanceVectorLength(displacement);
  // Saturate distant candidates above every radius that uses this comparison.
  if (separation.exponent > ${LOCAL_KRIGING_SCALED_RADIUS_THRESHOLD_EXPONENT}i) { return ${getWGSLFloatLiteral(LOCAL_KRIGING_SCALED_RADIUS_THRESHOLD * LOCAL_KRIGING_RADIUS_SCALE)}; }
  return ldexp(separation.significand, separation.exponent + ${LOCAL_KRIGING_RADIUS_SCALE_EXPONENT}i);
}`;

const COINCIDENT_SUPPORT_LOCALS_WGSL = `var hasPositiveSupport = false;
var supportsCoincide = true;
var coincidentPosition = vec2<f32>(0.0);`;

// Each support has already passed the finite position and weight checks when this runs.
const TRACK_COINCIDENT_SUPPORT_WGSL = `let weightBits = bitcast<u32>(weight);
if (weightBits > 0u && weightBits < 0x80000000u) {
  if (!hasPositiveSupport) { coincidentPosition = point; }
  supportsCoincide = supportsCoincide && sameSupportCoordinate(point.x, coincidentPosition.x) &&
    sameSupportCoordinate(point.y, coincidentPosition.y);
  hasPositiveSupport = true;
}`;

/** Candidates per query that the grid index lists. */
function getSampleIndexCandidateCount(neighborCount: number): number {
  return Math.min(
    neighborCount + Math.max(neighborCount, LOCAL_KRIGING_INDEX_MINIMUM_CANDIDATE_MARGIN),
    GPU_NEIGHBOR_SEARCH_MAXIMUM_K
  );
}

/**
 * Queries per grid-index chunk: each chunk's candidate rows share one binding with a copy of the
 * sample positions, which must fit `bindingByteLimit`. Returns 0 when not even one query fits.
 */
function getSampleIndexChunkQueryCount(
  bindingByteLimit: number,
  sampleCount: number,
  candidateCount: number
): number {
  return Math.max(0, Math.floor((bindingByteLimit - sampleCount * 8) / (candidateCount * 4)));
}

/** Local kriging measures planar Euclidean distances only. */
const LOCAL_KRIGING_SPATIAL_CONTEXT_SUPPORT = Object.freeze({
  ...GPU_PLANAR_SPATIAL_CONTEXT_SUPPORT,
  measure: 'distance' as const
});

/**
 * How {@link GPULocalKriging} finds the neighbor candidates of each query when no `neighborhoods`
 * are supplied: `'brute-force'` scans every sample, `'grid'` takes the nearest candidates from a
 * `GPUNeighborSearch` grid built over the usable samples, `'auto'` scans up to
 * {@link GPU_LOCAL_KRIGING_BRUTE_FORCE_MAXIMUM_SAMPLE_COUNT} samples and uses the grid above it.
 */
export type GPULocalKrigingSampleIndex = 'auto' | 'brute-force' | 'grid';
export type GPULocalKrigingSolver = 'private' | 'tiled';

/**
 * Explicit local, planar prediction contract. Counts specialize the graph. Covariance parameters
 * always use a runtime buffer, supplied by the caller or initialized from the convenience props.
 */
export type GPULocalKrigingProps<
  SupportRows extends
    | GraphDataView<'float32x2' | 'float32x4'>
    | GraphVectorView<'float32x2' | 'float32x4'> = GraphDataView<'float32x2' | 'float32x4'>,
  ValueRows extends
    | GraphDataView<'float32x4'>
    | GraphVectorView<'float32x4'> = GraphDataView<'float32x4'>,
  StatusRows extends GraphDataView<'uint32'> | GraphVectorView<'uint32'> = GraphDataView<'uint32'>,
  WeightRows extends
    | GraphDataView<'float32'>
    | GraphVectorView<'float32'> = GraphDataView<'float32'>,
  DriftRows extends
    | GraphDataView<'float32' | 'float32x4'>
    | GraphVectorView<'float32' | 'float32x4'> = GraphDataView<'float32' | 'float32x4'>
> = {
  id?: string;
  /**
   * Coordinate space of `positions` and `supports`. Compile-time. Omitted means native planar
   * coordinates with Euclidean distance (unchanged behavior). Only planar coordinates with the
   * native metric are accepted; longitude/latitude throws, so project to a planar frame first.
   */
  spatialContext?: GPUSpatialContext;
  positions: GraphDataView<'float32x2'>;
  /** Rows [value, observationErrorVariance, variableIndex (0..variableCount-1), validity (> 0 includes; zero, negative and NaN skip)]. */
  observations: GraphDataView<'float32x4'>;
  /** Query-major quadrature: float32x2 has equal weights; float32x4 stores [x,y,weight,reserved]. */
  supports: SupportRows;
  supportCount?: number;
  mode: 'simple' | 'ordinary' | 'universal' | 'external-drift' | 'co-kriging';
  /**
   * Compile-time. 'standard' (default) supports up to four variables and structures.
   * 'extended' is co-kriging only and supports up to eight of each.
   */
  layout?: GPULocalKrigingSettings['layout'];
  /**
   * Initial covariance of the univariate modes and of the two-by-two `coregionalization`
   * shortcut. Alternatively supply `parameters`, `coregionalizationModels` or an extended
   * `coregionalizationFit`. Update convenience values with `setCovariance` between submissions.
   */
  covariance?: GPUPredictionCovariance;
  /**
   * Per-frame covariance buffer written by `getGPULocalKrigingParameterValues`: model, nugget, sill
   * and range change between frames without a recompile. Counts one more storage binding. Replaces
   * `covariance`, `coregionalization` and the values of `coregionalizationModels`; a buffer that
   * was never written reports status 1 for every query.
   */
  parameters?: GraphDataView<'float32'>;
  /**
   * Resident LMC source in the extended layout. Pass `GPUCoregionalizationFit.props` directly.
   * Replaces the other covariance sources. Reads converged, valid fits over their usable bins;
   * invalid or unfinished fits produce prediction status 1. View contents are per-frame.
   */
  coregionalizationFit?: LocalKrigingCoregionalizationFit;
  /**
   * Covariance structures, 1..4 by default or 1..8 in the extended layout. Compile-time.
   * Defaults to the fit shape, the length of `coregionalizationModels`, or 1.
   */
  covarianceStructureCount?: number;
  /** Known means for simple or known-mean co-kriging. Defaults to zero. */
  means?: readonly number[];
  /** Co-kriging variables, 2..4 by default or 2..8 in the extended layout. Defaults to the fit shape or 2. */
  variableCount?: number;
  /** Separate unknown constant for every variable, or supplied known means (default). */
  coKrigingMean?: 'known' | 'ordinary';
  /** PSD covariance structures with row-major square loading factors. */
  coregionalizationModels?: readonly {
    covariance: GPUPredictionCovariance;
    loadings: readonly number[];
  }[];
  /** Two-by-two row-major loading matrix. B = L L^T guarantees a PSD coregionalization model. */
  coregionalization?: readonly [number, number, number, number];
  targetVariable?: number;
  /**
   * Optional candidate rows supplied by a resident neighbor index, replacing the scan of every
   * sample (query-major with `neighborhoodCapacity` slots, or CSR with `neighborhoodOffsets`).
   * 0xffffffff pads. The nearest `neighborCount` candidates to the support center are retained.
   * Each extra binding counts against the device storage-buffer limit of the kernel.
   */
  neighborhoods?: GraphDataView<'uint32'>;
  /** Resident CSR including optional live producer overflow/candidateOverflow evidence. */
  neighborhoodWeights?: InterpolationNeighborhoodWeights;
  /** Producer loss for legacy fixed-width or CSR candidate ports. */
  neighborhoodStatus?: InterpolationNeighborhoodWeights['status'];
  /** Optional CSR offsets (query count + 1). Decreasing or out-of-view offsets are invalid (status 1). */
  neighborhoodOffsets?: GraphDataView<'uint32'>;
  /** Fixed candidate slots per query. Each row must contain distinct sample indices. */
  neighborhoodCapacity?: number;
  neighborCount?: number;
  /**
   * Compile-time. Private LU accepts 1..32 neighbors. Tiled LU accepts 1..48 and up to eight
   * effective storage bindings after packing convenience covariance parameters where possible.
   */
  solver?: GPULocalKrigingSolver;
  /**
   * How candidates are found when `neighborhoods` is omitted. Compile-time, default `'auto'`; see
   * {@link GPULocalKrigingSampleIndex}. Every choice retains the same neighbors in the same order
   * (the nearest usable samples to the support center by `distance()`, ties to the lower sample
   * row), so results do not depend on it, only speed. `'grid'` with `neighborhoods` throws;
   * `'brute-force'` is rejected above {@link GPU_LOCAL_KRIGING_MAXIMUM_BRUTE_FORCE_WORK}
   * sample-query tests. `'auto'` scans only when there are at most
   * {@link GPU_LOCAL_KRIGING_BRUTE_FORCE_MAXIMUM_SAMPLE_COUNT} samples and at most that many tests,
   * and uses the grid otherwise, so it never runs an uncapped scan; it throws only when neither
   * fits (packed samples exceed the device binding limit). The grid
   * kernel binds as many storage buffers as the scan (sample positions travel in the candidate
   * binding) and splits the queries into chunks whose candidate rows fit one binding.
   */
  sampleIndex?: GPULocalKrigingSampleIndex;
  /**
   * Finite admission radius. Coincident positive-weight supports use their common position for
   * the whole query when centroid rounding changes any sample's admission. For these supports,
   * radii below 2^-62 in native coordinate units use scaled distance comparisons.
   */
  searchRadius?: number;
  /**
   * What a query with no usable sample in its neighbourhood reports. Compile-time.
   * `'insufficient'` (default): status 1 and NaN. `'prior'`, mode `'simple'` only: status 0 with
   * the known mean, the prior (point or block) variance, pivot ratio 1 and retained count 0, which
   * is the simple kriging predictor of an empty neighbourhood. `GPUVecchiaLogLikelihood` uses it
   * so that a site whose conditioning rows are all excluded contributes its marginal term.
   */
  emptyNeighborhood?: 'insufficient' | 'prior';
  /** External drift includes all supplied columns, including an intercept if wanted; 1..8; flat float32 stores row-major driftCount columns. */
  driftCount?: number;
  sampleDrift?: GraphDataView<'float32' | 'float32x4'>;
  /** Query-major support-averaged external drift, one row per query. */
  queryDrift?: DriftRows;
  output: {
    /** [prediction, latent point/block variance, pivot ratio, retained neighbor count]. */
    values: ValueRows;
    /** 0 success; 1 invalid/missing/insufficient data; 2 singular or unreliable variance; 3 incomplete candidate input (overflow or candidateOverflow). */
    status: StatusRows;
    /** Optional query-major weights in neighbor order (distance, original row); padded with 0. */
    weights?: WeightRows;
  };
};

type PackedLocalKrigingProps = Omit<GPULocalKrigingProps, 'supports' | 'queryDrift' | 'output'> & {
  supports: GraphDataView<'float32x2' | 'float32x4'>;
  queryDrift?: GraphDataView<'float32' | 'float32x4'>;
  output: {
    values: GraphDataView<'float32x4'>;
    status: GraphDataView<'uint32'>;
    weights?: GraphDataView<'float32'>;
  };
};

/**
 * Local covariance kriging with equilibrated partial-pivot bounded solves. Neighborhood selection
 * reads the candidates of a caller's resident neighbor index when `neighborhoods` is supplied;
 * otherwise it scans every sample or reads the nearest candidates from a `GPUNeighborSearch` grid
 * over the usable samples (`sampleIndex`), and retains at most 32 rows by default. The `tiled`
 * solver accepts up to 48, with one workgroup per query and distributed trailing matrix updates.
 * The default never runs an
 * uncapped scan: `'auto'` scans only up to
 * {@link GPU_LOCAL_KRIGING_BRUTE_FORCE_MAXIMUM_SAMPLE_COUNT} samples and
 * {@link GPU_LOCAL_KRIGING_MAXIMUM_BRUTE_FORCE_WORK} sample-query tests (the cap an explicit
 * `'brute-force'` has) and uses the grid beyond either. Both paths keep the same neighbors: the
 * grid kernel ranks its candidates like the scan and rescans the samples for a query whose
 * candidate list ends inside a distance tie or whose grid extent cannot be represented as float32.
 * No readback or CPU solve occurs.
 *
 * Compile-time: row counts, `neighborCount`, `supportCount`, `mode`, `driftCount`,
 * `layout`, `variableCount`, `sampleIndex`, `solver`, `spatialContext`, `searchRadius`, `means`, and which optional
 * views exist, and the covariance structure count. Supports, query drift and outputs may be
 * chunked, with complete support/drift/weight groups in each query chunk. Shared sample views
 * stay packed. A single sample grid build is reused by every internal/external query chunk;
 * query lengths, row bases and binding offsets are uniforms, with exact per-node dispatch sizes. Per-frame: the contents of every view and
 * the covariance model (write `parameters` or call `setCovariance`). Convenience parameter buffers
 * are owned by the compiled graph and freed when it is destroyed.
 * Universal drift defaults to affine [1, x, y], centered/scaled locally, or uses up to eight
 * caller-supplied columns. Co-kriging supports up to four PSD structures and four variables by
 * default, or eight of each with `layout: 'extended'`. Both layouts support supplied known means
 * or one unknown constant per variable. With unknown constants, a
 * secondary variable that has no sample in a neighbourhood drops out of that neighbourhood's
 * system (with every secondary variable absent the result is ordinary kriging of the target), and
 * the system needs only as many retained samples as constraints kept, so one target sample alone
 * predicts. A neighbourhood without a sample of the target variable reports status 1 when it
 * retains fewer samples than constraints kept, and status 2 otherwise. A query with no usable
 * sample at all is status 1, or the prior with `emptyNeighborhood: 'prior'`. Duplicates are separate
 * observations: a zero-error singular system is reported, never silently jittered. Positive
 * measurement errors smooth exact hits. All block quantities use the supplied normalized nonnegative
 * support quadrature, including the within-block covariance and process nugget.
 */
export class GPULocalKriging<
  SupportRows extends
    | GraphDataView<'float32x2' | 'float32x4'>
    | GraphVectorView<'float32x2' | 'float32x4'> = GraphDataView<'float32x2' | 'float32x4'>,
  ValueRows extends
    | GraphDataView<'float32x4'>
    | GraphVectorView<'float32x4'> = GraphDataView<'float32x4'>,
  StatusRows extends GraphDataView<'uint32'> | GraphVectorView<'uint32'> = GraphDataView<'uint32'>,
  WeightRows extends
    | GraphDataView<'float32'>
    | GraphVectorView<'float32'> = GraphDataView<'float32'>,
  DriftRows extends
    | GraphDataView<'float32' | 'float32x4'>
    | GraphVectorView<'float32' | 'float32x4'> = GraphDataView<'float32' | 'float32x4'>
> implements GPUCommandNodeProducer
{
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly chunkPlan: GraphChunkDispatchPlan;
  readonly props: GPULocalKrigingProps<SupportRows, ValueRows, StatusRows, WeightRows, DriftRows>;
  readonly neighborCount: number;
  readonly solver: GPULocalKrigingSolver;
  readonly supportCount: number;
  readonly driftCount: number;
  readonly queryCount: number;
  readonly variableCount: number;
  readonly suppliedDrift: boolean;
  readonly covarianceStructureCount: number;
  /** Resolved coordinate space (native planar when `spatialContext` was omitted). */
  readonly spatialContext: GPUSpatialContext;
  /** Resolved candidate source: supplied `neighborhoods`, an exhaustive scan, or the grid index. */
  readonly sampleIndex: 'supplied' | 'brute-force' | 'grid';
  private readonly covarianceParameters?: LocalKrigingParameterState;
  /** Optional derived-query chunk ceiling for specialized producers. @internal */
  protected get sampleIndexChunkQueryCount(): number | undefined {
    return undefined;
  }

  constructor(
    props: GPULocalKrigingProps<SupportRows, ValueRows, StatusRows, WeightRows, DriftRows>
  ) {
    const snapshot = snapshotInterpolationConstructionProps(
      props,
      [
        'coKrigingMean',
        'coregionalization',
        'coregionalizationFit',
        'coregionalizationModels',
        'covariance',
        'covarianceStructureCount',
        'driftCount',
        'emptyNeighborhood',
        'id',
        'layout',
        'means',
        'mode',
        'neighborCount',
        'neighborhoodCapacity',
        'neighborhoodOffsets',
        'neighborhoods',
        'neighborhoodWeights',
        'neighborhoodStatus',
        'observations',
        'output',
        'parameters',
        'positions',
        'queryDrift',
        'sampleDrift',
        'sampleIndex',
        'searchRadius',
        'solver',
        'spatialContext',
        'supportCount',
        'supports',
        'targetVariable',
        'variableCount'
      ],
      ['values', 'status', 'weights']
    );
    this.id = snapshot.id ?? 'local-kriging';
    const layout = snapshot.layout ?? 'standard';
    validateOption(this.id, 'layout', layout, LOCAL_KRIGING_LAYOUTS);
    const extended = layout === 'extended';
    validateRequirement(
      this.id,
      !extended || snapshot.mode === 'co-kriging',
      "layout 'extended' requires mode 'co-kriging'"
    );
    const fit = snapshot.coregionalizationFit;
    validateRequirement(
      this.id,
      fit === undefined || extended,
      "coregionalizationFit requires layout 'extended'"
    );
    validateRequirement(
      this.id,
      fit === undefined ||
        (snapshot.parameters === undefined &&
          snapshot.covariance === undefined &&
          snapshot.coregionalization === undefined &&
          snapshot.coregionalizationModels === undefined),
      'coregionalizationFit must be the only covariance source'
    );
    this.props = props =
      fit === undefined
        ? snapshot
        : Object.freeze({
            ...snapshot,
            coregionalizationFit: snapshotLocalKrigingCoregionalizationFit(this.id, fit)
          });
    const fitSource = props.coregionalizationFit;
    validateInterpolationPorts({id: this.id, contributor: 'GPULocalKriging'}, props, {
      positions: {required: true, viewType: 'data', formats: ['float32x2']},
      observations: {required: true, viewType: 'data', formats: ['float32x4']},
      supports: {required: true, viewType: 'either', formats: ['float32x2', 'float32x4']},
      sampleDrift: {required: false, viewType: 'data', formats: ['float32', 'float32x4']},
      queryDrift: {required: false, viewType: 'either', formats: ['float32', 'float32x4']},
      neighborhoods: {required: false, viewType: 'data', formats: ['uint32']},
      neighborhoodOffsets: {required: false, viewType: 'data', formats: ['uint32']},
      parameters: {required: false, viewType: 'data', formats: ['float32']},
      'output.values': {required: true, viewType: 'either', formats: ['float32x4']},
      'output.status': {required: true, viewType: 'either', formats: ['uint32']},
      'output.weights': {required: false, viewType: 'either', formats: ['float32']}
    });
    this.spatialContext = resolveGPUSpatialContext(
      this.id,
      props.spatialContext,
      LOCAL_KRIGING_SPATIAL_CONTEXT_SUPPORT
    );
    this.neighborCount = props.neighborCount ?? 16;
    this.supportCount = props.supportCount ?? 1;
    this.variableCount =
      props.mode === 'co-kriging' ? (props.variableCount ?? fitSource?.variableCount ?? 2) : 1;
    this.covarianceStructureCount =
      props.covarianceStructureCount ??
      fitSource?.structureCount ??
      props.coregionalizationModels?.length ??
      1;
    if (extended) {
      validateCapacity(
        this.id,
        'variableCount',
        this.variableCount,
        2,
        GPU_LOCAL_KRIGING_EXTENDED_MAXIMUM_VARIABLE_COUNT
      );
      validateCapacity(
        this.id,
        'covarianceStructureCount',
        this.covarianceStructureCount,
        1,
        GPU_LOCAL_KRIGING_EXTENDED_MAXIMUM_STRUCTURE_COUNT
      );
      if (props.coregionalizationModels) {
        validateCapacity(
          this.id,
          'coregionalizationModels.length',
          props.coregionalizationModels.length,
          1,
          GPU_LOCAL_KRIGING_EXTENDED_MAXIMUM_STRUCTURE_COUNT
        );
      }
      if (props.parameters) {
        const length = getGPULocalKrigingParameterLength(
          this.covarianceStructureCount,
          this.variableCount
        );
        validateRequirement(
          this.id,
          props.parameters.length >= length,
          `parameters.length must be at least ${length} for the extended layout`
        );
      }
    }
    if (fitSource) {
      validateRequirement(
        this.id,
        fitSource.variableCount === this.variableCount,
        'coregionalizationFit.variableCount must match variableCount'
      );
      validateRequirement(
        this.id,
        fitSource.structureCount === this.covarianceStructureCount,
        'coregionalizationFit.structureCount must match covarianceStructureCount'
      );
      validateInterpolationPorts({id: this.id, contributor: 'GPULocalKriging'}, props, {
        'coregionalizationFit.parameters': {required: true, viewType: 'data', formats: ['float32']},
        'coregionalizationFit.output.matrices': {
          required: true,
          viewType: 'data',
          formats: ['float32']
        },
        'coregionalizationFit.output.status.validity': {
          required: true,
          viewType: 'data',
          formats: ['uint32']
        },
        'coregionalizationFit.output.status.converged': {
          required: true,
          viewType: 'data',
          formats: ['uint32']
        },
        'coregionalizationFit.output.status.iterationLimitReached': {
          required: true,
          viewType: 'data',
          formats: ['uint32']
        }
      });
      const parameterLength = 1 + 4 * this.covarianceStructureCount;
      const matrixLength = this.covarianceStructureCount * this.variableCount ** 2;
      validateRequirement(
        this.id,
        fitSource.parameters.length >= parameterLength,
        `coregionalizationFit.parameters.length must be at least ${parameterLength}`
      );
      validateRequirement(
        this.id,
        fitSource.output.matrices.length >= matrixLength,
        `coregionalizationFit.output.matrices.length must be at least ${matrixLength}`
      );
      for (const [field, view] of Object.entries(fitSource.output.status)) {
        validateRequirement(
          this.id,
          view.length >= 1,
          `coregionalizationFit.output.status.${field}.length must be at least 1`
        );
      }
    }
    this.suppliedDrift =
      props.mode === 'external-drift' ||
      (props.mode === 'universal' && Boolean(props.sampleDrift || props.queryDrift));
    this.driftCount = this.suppliedDrift
      ? (props.driftCount ?? 1)
      : props.mode === 'co-kriging' && props.coKrigingMean === 'ordinary'
        ? this.variableCount
        : props.mode === 'universal'
          ? 3
          : props.mode === 'ordinary'
            ? 1
            : props.mode === 'external-drift'
              ? (props.driftCount ?? 1)
              : 0;
    this.queryCount = props.supports.length / this.supportCount;
    this.solver = props.solver ?? 'private';
    validateRequirement(
      this.id,
      this.solver === 'private' || this.solver === 'tiled',
      "solver must be 'private' or 'tiled'"
    );
    validateCapacity(
      this.id,
      'neighborCount',
      this.neighborCount,
      1,
      this.solver === 'tiled'
        ? GPU_LOCAL_KRIGING_TILED_MAXIMUM_NEIGHBOR_COUNT
        : GPU_LOCAL_KRIGING_MAXIMUM_NEIGHBOR_COUNT
    );
    validateCapacity(
      this.id,
      'supportCount',
      this.supportCount,
      1,
      GPU_LOCAL_KRIGING_MAXIMUM_SUPPORT_COUNT
    );
    validateCapacity(this.id, 'queryCount', this.queryCount, 0);
    if (props.searchRadius !== undefined && props.searchRadius !== Infinity)
      validateNonZeroFiniteNumber(this.id, 'searchRadius', props.searchRadius);
    for (const [index, mean] of (props.means ?? []).entries())
      validateFiniteNumber(this.id, `means[${index}]`, mean);
    if (props.neighborhoods && !props.neighborhoodOffsets)
      validateCapacity(this.id, 'neighborhoodCapacity', props.neighborhoodCapacity ?? 0);
    if (
      !fitSource &&
      !props.parameters &&
      !(props.mode === 'co-kriging' && props.coregionalizationModels)
    ) {
      validateRequirement(
        this.id,
        Boolean(props.covariance),
        `covariance or parameters must be supplied (or coregionalizationModels in co-kriging mode)`
      );
      validatePredictionCovariance(props.covariance!, this.id);
    }
    validateRequirement(
      this.id,
      !(
        !extended &&
        props.parameters &&
        (props.parameters.format !== 'float32' ||
          !Number.isInteger(this.covarianceStructureCount) ||
          this.covarianceStructureCount < 1 ||
          this.covarianceStructureCount > 4 ||
          (props.mode !== 'co-kriging' && this.covarianceStructureCount !== 1) ||
          props.parameters.length <
            getGPULocalKrigingParameterLength(this.covarianceStructureCount, this.variableCount))
      ),
      `parameters must be float32 with getGPULocalKrigingParameterLength(structureCount, variableCount) elements; covarianceStructureCount must be an integer in [1, 4] and equal 1 outside co-kriging`
    );
    validateRequirement(
      this.id,
      !(
        this.driftCount < 0 ||
        this.driftCount > 8 ||
        !Number.isInteger(this.driftCount) ||
        props.positions.length !== props.observations.length ||
        props.output.values.length < this.queryCount ||
        props.output.status.length < this.queryCount ||
        (props.output.weights && props.output.weights.length < this.queryCount * this.neighborCount)
      ),
      `driftCount must be an integer in [0, 8]; observations.length must equal positions.length; output.values/status must cover queryCount and output.weights must cover queryCount * neighborCount`
    );
    validateRequirement(
      this.id,
      !(
        (props.neighborhoodOffsets &&
          (!props.neighborhoods || props.neighborhoodOffsets.length !== this.queryCount + 1)) ||
        (props.neighborhoods &&
          !props.neighborhoodOffsets &&
          props.neighborhoods.length !== this.queryCount * (props.neighborhoodCapacity ?? 0))
      ),
      `neighborhoodOffsets requires neighborhoods and queryCount + 1 rows; fixed neighborhoods.length must equal queryCount * neighborhoodCapacity`
    );
    validateRequirement(
      this.id,
      !(
        !['simple', 'ordinary', 'universal', 'external-drift', 'co-kriging'].includes(props.mode) ||
        !(props.searchRadius === undefined || props.searchRadius > 0)
      ),
      `mode must be simple, ordinary, universal, external-drift or co-kriging; searchRadius must be positive when supplied`
    );
    validateRequirement(
      this.id,
      !(
        this.suppliedDrift &&
        (!props.sampleDrift ||
          !props.queryDrift ||
          props.sampleDrift.length !==
            props.positions.length *
              (props.sampleDrift.format === 'float32' ? this.driftCount : 1) ||
          props.queryDrift.length !==
            this.queryCount * (props.queryDrift.format === 'float32' ? this.driftCount : 1) ||
          (this.driftCount > 4 &&
            (props.sampleDrift.format !== 'float32' || props.queryDrift.format !== 'float32')) ||
          this.driftCount < 1)
      ),
      `sampleDrift and queryDrift must provide driftCount columns per sample/query; driftCount must be in [1, 8], with scalar float32 required above 4 columns`
    );
    validateRequirement(
      this.id,
      !(
        props.mode === 'co-kriging' &&
        !fitSource &&
        !props.parameters &&
        !props.coregionalization &&
        !props.coregionalizationModels
      ),
      `co-kriging requires parameters, coregionalization or coregionalizationModels with PSD loading factors`
    );
    validateRequirement(
      this.id,
      !![...(props.means ?? [0, 0]), ...(props.coregionalization ?? [1, 0, 0, 1])].every(
        Number.isFinite
      ),
      `means and coregionalization entries must be finite`
    );
    const structures = props.coregionalizationModels;
    validateRequirement(
      this.id,
      !(
        this.variableCount < (props.mode === 'co-kriging' ? 2 : 1) ||
        (!extended && this.variableCount > 4) ||
        !Number.isInteger(this.variableCount) ||
        !Number.isInteger(props.targetVariable ?? 0) ||
        (props.targetVariable ?? 0) < 0 ||
        (props.targetVariable ?? 0) >= this.variableCount ||
        (props.means && props.means.length < this.variableCount) ||
        (props.coKrigingMean && !['known', 'ordinary'].includes(props.coKrigingMean)) ||
        (props.mode === 'co-kriging' &&
          this.variableCount !== 2 &&
          !structures &&
          !fitSource &&
          !props.parameters) ||
        (!extended && structures && (structures.length < 1 || structures.length > 4))
      ),
      extended
        ? 'targetVariable must be an integer in [0, variableCount); means must cover variableCount; coKrigingMean must be known or ordinary; above 2 variables supply parameters, coregionalizationFit or coregionalizationModels'
        : `variableCount must be an integer in [2, 4] for co-kriging or 1 otherwise; targetVariable must be an integer in [0, variableCount); means must cover variableCount; coKrigingMean must be known or ordinary; 1..4 coregionalizationModels are required above 2 variables without parameters`
    );
    for (const structure of structures ?? []) {
      validatePredictionCovariance(structure.covariance, this.id);
      validateRequirement(
        this.id,
        !(
          structure.loadings.length !== this.variableCount ** 2 ||
          !structure.loadings.every(Number.isFinite)
        ),
        `coregionalizationModels.loadings must contain variableCount squared finite entries`
      );
    }
    const emptyNeighborhood = props.emptyNeighborhood ?? 'insufficient';
    validateRequirement(
      this.id,
      ['insufficient', 'prior'].includes(emptyNeighborhood),
      "emptyNeighborhood must be 'insufficient' or 'prior'"
    );
    validateRequirement(
      this.id,
      emptyNeighborhood === 'insufficient' || props.mode === 'simple',
      "emptyNeighborhood 'prior' needs mode 'simple' (only a known mean has a prior prediction)"
    );
    const sampleIndex = props.sampleIndex ?? 'auto';
    validateRequirement(
      this.id,
      ['auto', 'brute-force', 'grid'].includes(sampleIndex),
      "sampleIndex must be 'auto', 'brute-force' or 'grid'"
    );
    validateRequirement(
      this.id,
      !(props.neighborhoods && sampleIndex === 'grid'),
      "sampleIndex 'grid' needs neighborhoods to be omitted"
    );
    const sampleCount = props.positions.length;
    if (props.neighborhoods) {
      this.sampleIndex = 'supplied';
    } else if (sampleIndex === 'brute-force') {
      validateMaximumCount(
        this.id,
        "sampleIndex 'brute-force' work (samples times queries)",
        sampleCount * this.queryCount,
        GPU_LOCAL_KRIGING_MAXIMUM_BRUTE_FORCE_WORK
      );
      this.sampleIndex = 'brute-force';
    } else {
      // 'auto' scans only within both the sample cut-over and the scan's work cap. Otherwise it
      // uses the grid, which binds as many storage buffers as the scan and chunks its candidate
      // rows, so it runs wherever the scan did. The grid needs at least one sample and one query
      // (an empty side has no work). Only the packed sample records constrain the shared index.
      const bruteForceWork = sampleCount * this.queryCount;
      const scanFits =
        sampleCount <= GPU_LOCAL_KRIGING_BRUTE_FORCE_MAXIMUM_SAMPLE_COUNT &&
        bruteForceWork <= GPU_LOCAL_KRIGING_MAXIMUM_BRUTE_FORCE_WORK;
      const bindingByteLimit = (props.positions.buffer.graph as GPUCommandGraph).device.limits
        .maxStorageBufferBindingSize;
      const gridFits =
        sampleCount > 0 &&
        this.queryCount > 0 &&
        sampleCount * 12 <= bindingByteLimit &&
        getSampleIndexChunkQueryCount(
          bindingByteLimit,
          sampleCount,
          getSampleIndexCandidateCount(this.neighborCount)
        ) > 0;
      this.sampleIndex = sampleIndex === 'grid' || (!scanFits && gridFits) ? 'grid' : 'brute-force';
      validateRequirement(
        this.id,
        this.sampleIndex !== 'grid' || (sampleCount > 0 && this.queryCount > 0),
        "sampleIndex 'grid' needs at least one sample and one query"
      );
      if (this.sampleIndex === 'brute-force' && sampleIndex === 'auto') {
        validateMaximumCount(
          this.id,
          "sampleIndex 'auto' scan work (samples times queries) where the grid does not fit",
          bruteForceWork,
          GPU_LOCAL_KRIGING_MAXIMUM_BRUTE_FORCE_WORK
        );
      }
      if (this.sampleIndexChunkQueryCount !== undefined) {
        validateCapacity(this.id, 'sampleIndexChunkQueryCount', this.sampleIndexChunkQueryCount, 1);
      }
    }
    this.chunkPlan = planGraphChunkGroups(
      {id: this.id, contributor: 'GPULocalKriging'},
      {view: props.supports, rowsPerQuery: this.supportCount},
      {
        supports: {view: props.supports, rowsPerQuery: this.supportCount},
        results: {view: props.output.values, allowPackedCapacity: true},
        statuses: {view: props.output.status, allowPackedCapacity: true},
        weights: props.output.weights
          ? {
              view: props.output.weights,
              rowsPerQuery: this.neighborCount,
              allowPackedCapacity: true
            }
          : undefined,
        queryDrift:
          this.suppliedDrift && props.queryDrift
            ? {
                view: props.queryDrift,
                rowsPerQuery: props.queryDrift.format === 'float32' ? this.driftCount : 1
              }
            : undefined
      }
    );

    const lossViews = getInterpolationNeighborhoodLossViews(this.id, props);
    const sharedInputs = {
      ...Object.fromEntries(lossViews.map((view, index) => [`neighborhoodLoss${index}`, view])),
      positions: props.positions,
      observations: props.observations,
      sampleDrift: props.sampleDrift,
      neighborhoods: props.neighborhoods,
      neighborhoodOffsets: props.neighborhoodOffsets,
      parameters: props.parameters
    };
    validateDisjointWritableViews(this.id, props.output);
    validateInterpolationOutputsDisjointFromInputs(this.id, Object.values(props.output), [
      ...Object.values(sharedInputs),
      ...(fitSource
        ? [
            fitSource.parameters,
            fitSource.output.matrices,
            ...Object.values(fitSource.output.status)
          ]
        : []),
      props.supports,
      props.queryDrift
    ]);
    const owner = props.positions.buffer.graph as GPUCommandGraph;
    const solverTileLength = this.solver === 'tiled' ? LOCAL_KRIGING_TILED_QUERY_COUNT : Infinity;
    const gridChunkLength = Math.max(
      1,
      Math.min(
        this.sampleIndexChunkQueryCount ?? Infinity,
        solverTileLength,
        getSampleIndexChunkQueryCount(
          owner.device.limits.maxStorageBufferBindingSize,
          sampleCount,
          getSampleIndexCandidateCount(this.neighborCount)
        )
      )
    );
    const dispatchCount =
      this.sampleIndex === 'grid'
        ? this.chunkPlan.chunks.reduce(
            (total, chunk) => total + Math.ceil(chunk.length / gridChunkLength) * 2,
            0
          )
        : this.chunkPlan.chunks.reduce(
            (total, chunk) =>
              total +
              Math.ceil(chunk.length / Math.min(solverTileLength, Math.max(chunk.length, 1))),
            0
          );
    this.estimatedCommandNodeCount =
      INTERPOLATION_GRID_COMMAND_NODE_ALLOWANCE +
      dispatchCount +
      (fitSource ? 2 : 0) + // Fit adaptation and optional observation/parameter packing.
      lossViews.length * this.chunkPlan.nonemptyChunkCount;
    validateCommandNodeBudget(this.id, this.estimatedCommandNodeCount);
    if (!props.parameters && !fitSource) {
      this.covarianceParameters = {
        values: getGPULocalKrigingParameterValues({
          covariance: props.covariance,
          ...(props.mode === 'co-kriging'
            ? {
                coregionalization: props.coregionalization,
                coregionalizationModels: props.coregionalizationModels,
                layout,
                variableCount: this.variableCount
              }
            : {})
        } as GPULocalKrigingSettings),
        buffers: new Set()
      };
      validateRequirement(
        this.id,
        this.covarianceParameters.values.length ===
          getGPULocalKrigingParameterLength(this.covarianceStructureCount, this.variableCount),
        'covarianceStructureCount must match the initial covariance structures'
      );
    }
  }

  /**
   * Replace convenience covariance values without recompiling. Structure and variable counts
   * stay fixed. Submit preceding encodings before calling, as with `GPUParameterBuffer.write`.
   * With caller-owned `parameters` or a resident fit, update the input views instead.
   */
  setCovariance(settings: GPULocalKrigingSettings): void {
    const state = this.covarianceParameters;
    validateRequirement(
      this.id,
      Boolean(state),
      'setCovariance requires convenience covariance props'
    );
    const layout = this.props.layout ?? 'standard';
    const snapshot = snapshotInterpolationConstructionProps(
      settings,
      ['layout', 'covariance', 'coregionalization', 'coregionalizationModels', 'variableCount'],
      []
    );
    validateRequirement(
      this.id,
      snapshot.layout === undefined || snapshot.layout === layout,
      'setCovariance must preserve layout'
    );
    const structureCount = snapshot.coregionalizationModels?.length ?? 1;
    const variableCount =
      snapshot.variableCount ??
      (snapshot.coregionalization || snapshot.coregionalizationModels ? 2 : 1);
    validateRequirement(
      this.id,
      structureCount === this.covarianceStructureCount && variableCount === this.variableCount,
      'setCovariance must preserve covarianceStructureCount and variableCount'
    );
    const values = getGPULocalKrigingParameterValues({...snapshot, layout});
    state!.values = values;
    for (const buffer of state!.buffers) buffer.write(values);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {props, id, driftCount} = this;
    const fit = props.coregionalizationFit;
    const fitInputs = fit
      ? {
          'coregionalizationFit.parameters': fit.parameters,
          'coregionalizationFit.output.matrices': fit.output.matrices,
          'coregionalizationFit.output.status.validity': fit.output.status.validity,
          'coregionalizationFit.output.status.converged': fit.output.status.converged,
          'coregionalizationFit.output.status.iterationLimitReached':
            fit.output.status.iterationLimitReached
        }
      : {};
    validateGraphChunkBindingRanges(graph, id, {
      positions: props.positions,
      observations: props.observations,
      supports: props.supports,
      sampleDrift: props.sampleDrift,
      queryDrift: props.queryDrift,
      neighborhoods: props.neighborhoods,
      neighborhoodOffsets: props.neighborhoodOffsets,
      parameters: props.parameters,
      ...fitInputs,
      ...props.output
    });
    if (fit) validateGraphViewsBelongToGraph(id, graph, Object.values(fitInputs));
    const bindingCount =
      6 +
      (this.suppliedDrift ? 2 : 0) +
      (props.neighborhoods && this.sampleIndex !== 'grid' ? 1 : 0) +
      (props.neighborhoodOffsets ? 1 : 0) +
      (props.output.weights ? 1 : 0);
    const storageBindingLimit = Math.min(
      graph.device.limits.maxStorageBuffersPerShaderStage,
      this.solver === 'tiled' ? LOCAL_KRIGING_TILED_MAXIMUM_STORAGE_BINDINGS : Infinity
    );
    const shouldPackObservations =
      Boolean(this.covarianceParameters || fit) && bindingCount > storageBindingLimit;
    if (this.solver === 'tiled')
      validateMaximumCount(
        id,
        "solver 'tiled' storage bindings",
        bindingCount - Number(shouldPackObservations),
        storageBindingLimit
      );
    validateGraphChunkGroupKernelSupport(
      graph,
      id,
      bindingCount - Number(shouldPackObservations),
      this.solver === 'tiled'
        ? INTERPOLATION_SOLVE_WORKGROUP_SIZE
        : LOCAL_KRIGING_QUERY_WORKGROUP_SIZE
    );
    if (this.solver === 'tiled')
      validateMaximumCount(
        id,
        "solver 'tiled' workgroup storage byteLength",
        getTiledEquilibratedSolveStorageBytes(this.neighborCount + driftCount),
        graph.device.limits.maxComputeWorkgroupStorageSize
      );
    const observationLength = props.observations.length * 4;
    const parameterLength = fit
      ? getGPULocalKrigingParameterLength(this.covarianceStructureCount, this.variableCount)
      : (props.parameters?.length ?? this.covarianceParameters!.values.length);
    const packedLength = observationLength + parameterLength;
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'covariance parameters',
      parameterLength * 4,
      'reduce covarianceStructureCount'
    );
    if (shouldPackObservations)
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        'observations plus covariance',
        packedLength * 4,
        'reduce the sample count'
      );
    const sampleCount = props.positions.length;
    const candidateCount = getSampleIndexCandidateCount(this.neighborCount);
    const deviceGridChunkLength = getSampleIndexChunkQueryCount(
      graph.device.limits.maxStorageBufferBindingSize,
      sampleCount,
      candidateCount
    );
    const maximumInputChunkLength = this.chunkPlan.chunks.reduce(
      (maximum, chunk) => Math.max(maximum, chunk.length),
      0
    );
    const maximumGridChunkLength = Math.min(
      maximumInputChunkLength,
      this.sampleIndexChunkQueryCount ?? Infinity,
      deviceGridChunkLength,
      this.solver === 'tiled' ? LOCAL_KRIGING_TILED_QUERY_COUNT : Infinity
    );
    if (this.sampleIndex === 'grid') {
      validateRequirement(
        id,
        maximumGridChunkLength > 0,
        "sampleIndex 'grid' candidate binding must hold at least one query and the packed sample positions"
      );
      const columns = Math.max(1, Math.ceil(Math.sqrt(sampleCount / 2)));
      for (const [name, bytes] of Object.entries({
        gridPositions: sampleCount * 8,
        sortedTargets: sampleCount * 12,
        cellOffsets: (columns * columns + 1) * 4,
        candidateRows: maximumGridChunkLength * candidateCount * 4 + sampleCount * 8,
        gridParameters: 12 * 4
      }))
        validateGPUStorageBindingByteLength(
          graph.device,
          id,
          name,
          bytes,
          'reduce the packed sample count or query chunk size'
        );
    }
    const sampleDriftStride = props.sampleDrift?.format === 'float32' ? driftCount : 4;
    const usableSampleWGSL = `fn isUsableSample(sampleIndex: u32) -> bool {
  let observation = read_observations(sampleIndex);
  let position = read_positions(sampleIndex);
  if (!(observation.w > 0.0) || !isFiniteValue(observation.x) || !isFiniteValue(observation.y) || observation.y < 0.0 || !isFiniteValue(position.x) || !isFiniteValue(position.y)) { return false; }
  ${props.mode === 'co-kriging' ? `if (!isFiniteValue(observation.z) || observation.z < 0.0 || observation.z >= ${this.variableCount}.0 || floor(observation.z) != observation.z) { return false; }` : ''}
  ${this.suppliedDrift ? `for (var column = 0u; column < ${driftCount}u; column++) { if (!isFiniteValue(sampleDrift[sampleDriftOffset + sampleIndex * ${sampleDriftStride}u + column])) { return false; } }` : ''}
  return true;
}`;
    const uploaded = this.covarianceParameters
      ? createLocalKrigingParameterNodes(graph, id, this.covarianceParameters)
      : undefined;
    const fitted = fit ? createLocalKrigingFitParameterNode(graph, id, fit) : undefined;
    const parameters = props.parameters ?? fitted?.parameters ?? uploaded!.parameters;
    const nodes: GPUCommandNode<Parameters>[] = fitted
      ? [fitted.node]
      : [...(uploaded?.nodes ?? [])];
    let packedObservations: GraphDataView<'float32'> | undefined;
    if (shouldPackObservations) {
      packedObservations = createTransientView(
        graph,
        `${id}-observations-covariance`,
        'float32',
        packedLength
      );
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-pack-observations-covariance`,
          operation: 'GPULocalKriging',
          variant: 'pack-observations-covariance',
          invocationCount: packedLength,
          bindings: [
            {name: 'observations', view: props.observations, type: 'f32', access: 'read'},
            {name: 'parameters', view: parameters, type: 'f32', access: 'read'},
            {name: 'packed', view: packedObservations, type: 'f32', access: 'read_write'}
          ],
          body: `if (index < ${observationLength}u) { packed[packedOffset + index] = observations[observationsOffset + index]; }
else { packed[packedOffset + index] = parameters[parametersOffset + index - ${observationLength}u]; }`
        })
      );
    }
    const grid =
      this.sampleIndex === 'grid'
        ? this.getSampleIndexNodes(graph, usableSampleWGSL, maximumGridChunkLength)
        : undefined;
    if (grid) nodes.push(...grid.nodes);
    let dispatchIndex = 0;
    for (const chunk of this.chunkPlan.chunks) {
      const step = grid
        ? maximumGridChunkLength
        : this.solver === 'tiled'
          ? LOCAL_KRIGING_TILED_QUERY_COUNT
          : Math.max(chunk.length, 1);
      for (let queryStart = 0; queryStart < chunk.length; queryStart += step) {
        const queryCount = Math.min(step, chunk.length - queryStart);
        const borrow = (name: string, width: number) =>
          chunk.views[name]
            ? sliceGraphChunkGroupView(
                graph,
                chunk.views[name],
                queryStart * width,
                queryCount * width
              )
            : undefined;
        const localProps: PackedLocalKrigingProps = {
          ...props,
          supports: borrow('supports', this.supportCount) as PackedLocalKrigingProps['supports'],
          queryDrift: borrow(
            'queryDrift',
            props.queryDrift?.format === 'float32' ? driftCount : 1
          ) as PackedLocalKrigingProps['queryDrift'],
          output: {
            values: borrow('results', 1) as GraphDataView<'float32x4'>,
            status: borrow('statuses', 1) as GraphDataView<'uint32'>,
            weights: borrow('weights', this.neighborCount) as GraphDataView<'float32'> | undefined
          }
        };
        const nodeId = dispatchIndex === 0 ? id : `${id}-chunk-${dispatchIndex}`;
        if (grid)
          nodes.push(this.getGridCandidateNode(graph, localProps, grid, `${nodeId}-candidates`));
        nodes.push(
          this.getKrigingKernelNode(
            graph,
            usableSampleWGSL,
            parameters,
            packedObservations,
            grid
              ? {
                  nodeId,
                  candidateCapacity: candidateCount,
                  candidates: grid.candidates
                }
              : undefined,
            localProps,
            chunk.rowBase + queryStart
          )
        );
        dispatchIndex++;
      }
    }
    const losses = getInterpolationNeighborhoodLossViews(id, props);
    for (const chunk of this.chunkPlan.chunks) {
      if (chunk.length > 0)
        nodes.push(
          ...createInterpolationNeighborhoodLossNodes(
            graph,
            `${id}-chunk-${chunk.chunkIndex}`,
            losses,
            {
              values: chunk.views['results'] as GraphDataView<'float32x4'>,
              status: chunk.views['statuses'] as GraphDataView<'uint32'>,
              weights: chunk.views['weights'] as GraphDataView<'float32'> | undefined
            },
            chunk.length
          )
        );
    }
    return nodes;
  }

  /**
   * The kriging kernel over all queries, or over one grid chunk: `grid.candidates` holds the
   * chunk's fixed-width candidate rows followed by the sample positions as float32 bits.
   */
  private getKrigingKernelNode<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    usableSampleWGSL: string,
    parameters: GraphDataView<'float32'>,
    packedObservations?: GraphDataView<'float32'>,
    grid?: {
      nodeId: string;
      candidateCapacity: number;
      candidates: GraphDataView<'uint32'>;
    },
    localProps?: PackedLocalKrigingProps,
    rowBase: number = 0
  ): GPUCommandNode<Parameters> {
    const {id, neighborCount, supportCount, driftCount} = this;
    const tiled = this.solver === 'tiled';
    const props = localProps ?? (this.props as PackedLocalKrigingProps);
    const queryCount = props.supports.length / supportCount;
    const sampleDriftStride = props.sampleDrift?.format === 'float32' ? driftCount : 4;
    const queryDriftStride = props.queryDrift?.format === 'float32' ? driftCount : 4;
    const candidateNeighbors = grid ? grid.candidates : props.neighborhoods;
    const candidateOffsets = props.neighborhoodOffsets;
    const candidateCapacity = grid ? grid.candidateCapacity : props.neighborhoodCapacity;
    const bindings: WGSLKernelBinding[] = [
      ...(grid
        ? []
        : [
            {
              name: 'positions',
              view: props.positions,
              type: 'f32' as const,
              access: 'read' as const
            }
          ]),
      {
        name: 'observations',
        view: packedObservations ?? props.observations,
        type: 'f32',
        access: 'read'
      },
      {name: 'supports', view: props.supports, type: 'f32', access: 'read'},
      {name: 'results', view: props.output.values, type: 'f32', access: 'read_write'},
      {name: 'statuses', view: props.output.status, type: 'u32', access: 'read_write'}
    ];
    if (this.suppliedDrift) {
      bindings.push(
        {name: 'sampleDrift', view: props.sampleDrift!, type: 'f32', access: 'read'},
        {name: 'queryDrift', view: props.queryDrift!, type: 'f32', access: 'read'}
      );
    }
    if (candidateOffsets) {
      bindings.push({
        name: 'neighborhoodOffsets',
        view: candidateOffsets,
        type: 'u32',
        access: 'read'
      });
    }
    if (candidateNeighbors) {
      bindings.push({
        name: 'neighborhoods',
        view: candidateNeighbors,
        type: 'u32',
        access: 'read'
      });
    }
    if (!packedObservations) {
      bindings.push({name: 'params', view: parameters, type: 'f32', access: 'read'});
    }
    if (props.output.weights) {
      bindings.push({
        name: 'weights',
        view: props.output.weights,
        type: 'f32',
        access: 'read_write'
      });
    }
    validateGraphViewsBelongToGraph(
      id,
      graph,
      bindings.map(binding => binding.view)
    );
    // `createWGSLKernelNode` rejects more bindings than the device's maxStorageBuffersPerShaderStage
    // or a binding above maxStorageBufferBindingSize, naming this kernel, before any pipeline exists.
    const targetVariable = props.mode === 'co-kriging' ? (props.targetVariable ?? 0) : 0;
    const means = props.means ?? Array.from({length: this.variableCount}, () => 0);
    // Ordinary co-kriging has one unbiasedness constraint per variable. A secondary variable with
    // no retained sampleIndex in a neighbourhood has the vacuous constraint `0 = 0`: kept, it is a zero
    // row that fails the solve, so it is left out and the system reduces towards ordinary kriging
    // of the target (as gstat does). The constraint of the target variable is always kept, so a
    // neighbourhood without a target sample still fails (`sum of no weights = 1` cannot hold).
    const dropsEmptyVariableConstraints =
      props.mode === 'co-kriging' && !this.suppliedDrift && driftCount > 0;
    const driftColumnSelection = dropsEmptyVariableConstraints
      ? `var driftColumns: array<u32, ${driftCount}>;
var driftColumnCount = 0u;
for (var variable = 0u; variable < DRIFT_COUNT; variable++) {
  var present = variable == TARGET_VARIABLE;
  for (var row = 0u; row < retained; row++) {
    if (u32(read_observations(neighbors[row]).z) == variable) { present = true; break; }
  }
  if (present) { driftColumns[driftColumnCount] = variable; driftColumnCount++; }
}`
      : 'let driftColumnCount = DRIFT_COUNT;';
    const drift = this.suppliedDrift
      ? `sampleDrift[sampleDriftOffset + neighbors[row] * ${sampleDriftStride}u + column]`
      : props.mode === 'co-kriging'
        ? `select(0.0, 1.0, u32(observation.z) == ${dropsEmptyVariableConstraints ? 'driftColumns[column]' : 'column'})`
        : props.mode === 'universal'
          ? 'select((read_positions(neighbors[row]) - center)[min(column - 1u, 1u)] / coordinateScale, 1.0, column == 0u)'
          : '1.0';
    const queryDrift = this.suppliedDrift
      ? `queryDrift[queryDriftOffset + index * ${queryDriftStride}u + column]`
      : props.mode === 'co-kriging'
        ? `select(0.0, 1.0, TARGET_VARIABLE == ${dropsEmptyVariableConstraints ? 'driftColumns[column]' : 'column'})`
        : 'select(0.0, 1.0, column == 0u)';
    const parameterOffset = packedObservations
      ? `(observationsOffset + ${props.observations.length * 4}u)`
      : 'paramsOffset';
    const parameterBinding = packedObservations ? 'observations' : 'params';
    const extended = props.layout === 'extended';
    const covarianceWGSL = getPerFramePredictionCovarianceWGSL(
      this.covarianceStructureCount,
      this.variableCount,
      {extended, readCoefficientsFromStorage: extended && !tiled}
    )
      .replace(/\bparamsOffset\b/g, parameterOffset)
      .replace(/\bparams\b/g, parameterBinding);
    const hasFiniteSearchRadius = Number.isFinite(props.searchRadius);
    const needsScaledRadius =
      hasFiniteSearchRadius &&
      Math.fround(props.searchRadius!) < LOCAL_KRIGING_SCALED_RADIUS_THRESHOLD;
    const searchRadius = getWGSLFloatLiteral(
      hasFiniteSearchRadius ? props.searchRadius! : 3.402823e38
    );
    const admissionRadius = needsScaledRadius ? 'admissionRadius' : 'SEARCH_RADIUS';
    const searchDistance = (queryPosition: string) =>
      needsScaledRadius
        ? `getKrigingSearchDistance(position, ${queryPosition}, useScaledRadius)`
        : `distance(position, ${queryPosition})`;
    // Retain by (distance(), original sample row), independent of grid visit order.
    const retainSample = (inspectRadius: boolean, measureGridBoundary = false) =>
      `if (sampleIndex < SAMPLE_COUNT && isUsableSample(sampleIndex)) {
  let position = read_positions(sampleIndex);
  let separation = ${searchDistance('center')};
  ${inspectRadius && measureGridBoundary ? 'var indexSeparation = separation;' : ''}
  ${
    inspectRadius
      ? `if (checkRadiusAdmission) {
    let coincidentSeparation = ${searchDistance('coincidentPosition')};
    ${measureGridBoundary ? 'indexSeparation = coincidentSeparation;' : ''}
    if ((separation <= ${admissionRadius}) != (coincidentSeparation <= ${admissionRadius})) {
      radiusAdmissionChanged = true;
    }
  }`
      : ''
  }
  ${measureGridBoundary ? `farthestCandidate = max(farthestCandidate, ${inspectRadius ? 'indexSeparation' : 'separation'});` : ''}
  if (separation <= ${admissionRadius}) {
    var insertion = retained;
    for (var neighbor = 0u; neighbor < retained; neighbor++) { if (separation < distances[neighbor] || (separation == distances[neighbor] && sampleIndex < neighbors[neighbor])) { insertion = neighbor; break; } }
    if (insertion < NEIGHBOR_COUNT) {
      var shift = min(retained, NEIGHBOR_COUNT - 1u);
      loop { if (shift <= insertion) { break; } neighbors[shift] = neighbors[shift - 1u]; distances[shift] = distances[shift - 1u]; shift--; }
      neighbors[insertion] = sampleIndex; distances[insertion] = separation; retained = min(retained + 1u, NEIGHBOR_COUNT);
    }
  }
}`;
    // Exact-hit recovery uses the original support positions after neighbor selection and solving.
    const exactPredictionSupport = `var exactPredictionRow = retained;
var positiveCount = 0u;
var allPositiveCoincide = true;
var supportPosition = vec2<f32>(0.0);
for (var support = 0u; support < SUPPORT_COUNT; support++) {
  let supportValue = read_supports(index * SUPPORT_COUNT + support);
  let weight = ${props.supports.format === 'float32x4' ? 'supportValue.z' : '1.0'};
  if ((bitcast<u32>(weight) & 0x7fffffffu) != 0u) {
    if (positiveCount == 0u) { supportPosition = supportValue.xy; }
    allPositiveCoincide = allPositiveCoincide &&
      supportValue.x == supportPosition.x && supportValue.y == supportPosition.y;
    positiveCount++;
  }
}`;
    const solution = tiled ? 'right' : 'solution';
    const meanCenteredPrediction = `prediction += ${solution}[row] * (observation.x - MEANS[${props.mode === 'co-kriging' ? 'u32(observation.z)' : '0u'}]);`;
    const accumulatePrediction =
      driftCount > 0
        ? `prediction += ${solution}[row] * observation.x;`
        : `// Keep ordinary centering when the observed value and mean are of comparable magnitude.
  // A mean 2^16 times larger leaves at most eight significant float32 bits in the observation.
  let largeMean = abs(observation.x) < abs(MEANS[TARGET_VARIABLE]) * 0.0000152587890625;
  if (allPositiveCoincide && positiveCount > 0u && observation.y == 0.0${props.mode === 'co-kriging' ? ' && u32(observation.z) == TARGET_VARIABLE' : ''} &&
      (largeMean || (positiveCount == 1u && retained == 1u && ${solution}[row] == 1.0))) {
    let position = read_positions(neighbors[row]);
    if (position.x == supportPosition.x && position.y == supportPosition.y) { exactPredictionRow = row; }
  }
  ${meanCenteredPrediction}`;
    // Grid candidates are the CANDIDATE_COUNT nearest usable samples by the index's float32
    // `dx^2 + dy^2`; retention resolves distance() ties explicitly by original row. A sampleIndex outside a full candidate list has an index d^2 at
    // least that of the farthest candidate, so its distance() is at least the farthest candidate's
    // within rounding. When the farthest candidate is not clearly beyond the retained boundary (the
    // NEIGHBOR_COUNT-th distance, or the search radius when fewer are retained), a tie or near-tie
    // may continue past the list: that query rescans every sample, giving exactly the scan's
    // neighbors. Lattice ties rarely reach past the extra candidates, so rescans are rare.
    // For coincident supports and a finite radius, the grid ranks from the common position so
    // both shaders use the same index center even if their weighted arithmetic rounds differently.
    // An omitted row can change admission even when it cannot enter the retained list. Certify
    // against the whole radius plus the center shift (bounded by its absolute component sum).
    // Once a change is known, the common position is the only center, so the radius suffices.
    // Tiny-radius queries cannot certify a full list from the index's unscaled squares.
    const scanGrid = (
      sample: string,
      countListed = false
    ) => `for (var candidate = 0u; candidate < CANDIDATE_COUNT; candidate++) {
  let sampleIndex = neighborhoods[candidateBase + candidate];
  ${countListed ? 'if (sampleIndex < SAMPLE_COUNT) { listed++; }' : ''}
  ${sample}
}`;
    const scanAll = (
      sample: string
    ) => `for (var sampleIndex = 0u; sampleIndex < SAMPLE_COUNT; sampleIndex++) {
  ${sample}
}`;
    const scanNeighborhood = (
      sample: string
    ) => `for (var candidate = ${candidateOffsets ? 'candidateBegin' : '0u'}; candidate < ${candidateOffsets ? 'candidateEnd' : candidateNeighbors ? `${candidateCapacity}u` : 'SAMPLE_COUNT'}; candidate++) {
  let sampleIndex = ${candidateNeighbors ? `neighborhoods[neighborhoodsOffset + ${candidateOffsets ? '' : `queryIndex * ${candidateCapacity}u + `}candidate]` : 'candidate'};
  ${sample}
}`;
    const switchCenter = `center = coincidentPosition;
retained = 0u;`;
    const selection = grid
      ? `var farthestCandidate = -1.0;
var listed = 0u;
let candidateBase = neighborhoodsOffset + index * CANDIDATE_COUNT;
let uncertified = neighborhoods[candidateBase] == GRID_RESCAN;
if (!uncertified) {
  ${scanGrid(retainSample(hasFiniteSearchRadius, true), true)}
}
${hasFiniteSearchRadius ? 'var' : 'let'} boundary = select(${admissionRadius}, distances[NEIGHBOR_COUNT - 1u], retained == NEIGHBOR_COUNT);
${
  hasFiniteSearchRadius
    ? `var gridDistanceOverflow = false;
if (checkRadiusAdmission${needsScaledRadius ? ' && !useScaledRadius' : ''}) {
  let centerShift = abs(coincidentPosition - center);
  boundary = SEARCH_RADIUS;
  if (!radiusAdmissionChanged) { boundary += centerShift.x + centerShift.y; }
  gridDistanceOverflow = !isFiniteValue(farthestCandidate);
}`
    : ''
}
let rescanSamples = uncertified || (listed == CANDIDATE_COUNT &&
    (${needsScaledRadius ? 'useScaledRadius || ' : ''}${hasFiniteSearchRadius ? 'gridDistanceOverflow || ' : ''}farthestCandidate <= boundary * ${getWGSLFloatLiteral(1 + INTERPOLATION_GRID_TIE_TOLERANCE)}));
if (rescanSamples${hasFiniteSearchRadius ? ' && !radiusAdmissionChanged' : ''}) {
  retained = 0u;
  ${scanAll(retainSample(hasFiniteSearchRadius))}
}
${
  hasFiniteSearchRadius
    ? `if (radiusAdmissionChanged) {
  ${switchCenter}
  if (rescanSamples) {
    ${scanAll(retainSample(false))}
  } else {
    ${scanGrid(retainSample(false))}
  }
}`
    : ''
}`
      : `${candidateOffsets ? `let candidateBegin = neighborhoodOffsets[neighborhoodOffsetsOffset + queryIndex];\nlet candidateEnd = neighborhoodOffsets[neighborhoodOffsetsOffset + queryIndex + 1u];\nif (candidateBegin > candidateEnd || candidateEnd > ${tiled ? 'KRIGING_CANDIDATE_LENGTH' : `getChunkParameter(${GRAPH_CHUNK_GROUP_EXTRA_PARAMETER_OFFSET}u)`}) { return; }` : ''}
${scanNeighborhood(retainSample(hasFiniteSearchRadius))}
${
  hasFiniteSearchRadius
    ? `if (radiusAdmissionChanged) {
  ${switchCenter}
  ${scanNeighborhood(retainSample(false))}
}`
    : ''
}`;
    const supportAccessors = getPackedPredictionAccessors(
      {
        ...(grid ? {} : {positions: 2 as const}),
        observations: 4,
        supports: props.supports.format === 'float32x4' ? 4 : 2
      },
      ['results']
    );
    const gridDeclarations = grid
      ? `const CANDIDATE_COUNT: u32 = ${grid.candidateCapacity}u;
${INTERPOLATION_GRID_RESCAN_WGSL}
fn read_positions(row: u32) -> vec2<f32> { return vec2<f32>(bitcast<f32>(neighborhoods[arrayLength(&neighborhoods) - SAMPLE_COUNT * 2u + row * 2u]), bitcast<f32>(neighborhoods[arrayLength(&neighborhoods) - SAMPLE_COUNT * 2u + row * 2u + 1u])); }`
      : '';
    const kernel: WGSLKernelProps<Parameters> = {
      id: grid ? grid.nodeId : rowBase === 0 ? id : `${id}-chunk-${rowBase}`,
      operation: 'GPULocalKriging',
      variant: tiled ? `${props.mode}-tiled` : props.mode,
      bindings,
      invocationCount: queryCount,
      workgroupSize: LOCAL_KRIGING_QUERY_WORKGROUP_SIZE,
      declarations: `${supportAccessors}\n${gridDeclarations}\nconst SEARCH_RADIUS: f32 = ${searchRadius};\n${GET_NAN_WGSL}\n${IS_FINITE_VALUE_WGSL}\n${usableSampleWGSL}
${hasFiniteSearchRadius ? SAME_SUPPORT_COORDINATE_WGSL : ''}
${needsScaledRadius ? SCALED_KRIGING_SEARCH_DISTANCE_WGSL : ''}
${tiled ? getTiledEquilibratedSolveWGSL(neighborCount + driftCount) : getEquilibratedSolveWGSL(neighborCount + driftCount)}\n${covarianceWGSL}
const NEIGHBOR_COUNT: u32 = ${neighborCount}u;
const DRIFT_COUNT: u32 = ${driftCount}u;
const SUPPORT_COUNT: u32 = ${supportCount}u;
const SAMPLE_COUNT: u32 = ${props.positions.length}u;
const TARGET_VARIABLE: u32 = ${targetVariable}u;
const MEANS: array<f32, ${means.length}> = array<f32, ${means.length}>(${means.map(getWGSLFloatLiteral).join(', ')});
`,
      body: ''
    };
    const prepare = `write_results(index, vec4<f32>(getNaN(), getNaN(), 0.0, 0.0));
statuses[statusesOffset + index] = 1u;
${props.output.weights ? 'for (var column = 0u; column < NEIGHBOR_COUNT; column++) { weights[weightsOffset + index * NEIGHBOR_COUNT + column] = 0.0; }' : ''}
if (!loadCovarianceParameters()) { return; }
let covarianceScale = ${parameterBinding}[${parameterOffset}];
var center = vec2<f32>(0.0);
var supportWeightSum = 0.0;
var supportWeights: array<f32, ${supportCount}>;
${hasFiniteSearchRadius ? COINCIDENT_SUPPORT_LOCALS_WGSL : ''}
for (var support = 0u; support < SUPPORT_COUNT; support++) {
  let supportValue = read_supports(index * SUPPORT_COUNT + support);
  let point = supportValue.xy;
  let weight = ${props.supports.format === 'float32x4' ? 'supportValue.z' : '1.0'};
  if (!isFiniteValue(weight) || weight < 0.0) { return; }
  supportWeights[support] = weight; supportWeightSum += weight;
  if (!isFiniteValue(point.x) || !isFiniteValue(point.y)) { return; }
  center += point * weight;
  ${hasFiniteSearchRadius ? TRACK_COINCIDENT_SUPPORT_WGSL : ''}
}
if (!(supportWeightSum > 0.0) || !isFiniteValue(supportWeightSum)) { return; }
center /= supportWeightSum;
${
  hasFiniteSearchRadius
    ? `let hasCoincidentSupport = hasPositiveSupport && supportsCoincide;
let hasFiniteCenter = isFiniteValue(center.x) && isFiniteValue(center.y);
let checkRadiusAdmission = hasCoincidentSupport && hasFiniteCenter &&
  !(sameSupportCoordinate(center.x, coincidentPosition.x) && sameSupportCoordinate(center.y, coincidentPosition.y));
var radiusAdmissionChanged = false;`
    : ''
}
${
  needsScaledRadius
    ? `let useScaledRadius = hasCoincidentSupport && hasFiniteCenter;
let admissionRadius = select(SEARCH_RADIUS, ${getWGSLFloatLiteral(Math.fround(props.searchRadius!) * LOCAL_KRIGING_RADIUS_SCALE)}, useScaledRadius);`
    : ''
}
for (var support = 0u; support < SUPPORT_COUNT; support++) { supportWeights[support] /= supportWeightSum; }
var neighbors: array<u32, ${neighborCount}>;
var distances: array<f32, ${neighborCount}>;
var retained = 0u;
${selection}
${driftColumnSelection}
${
  props.emptyNeighborhood === 'prior'
    ? `if (retained == 0u) {
  // Simple kriging of an empty neighbourhood: the known mean and the prior variance of the support.
  var priorVariance = 0.0;
  for (var first = 0u; first < SUPPORT_COUNT; first++) {
    for (var second = 0u; second < SUPPORT_COUNT; second++) {
      priorVariance += crossCovariance(read_supports(index * SUPPORT_COUNT + first).xy, read_supports(index * SUPPORT_COUNT + second).xy, TARGET_VARIABLE, TARGET_VARIABLE) * supportWeights[first] * supportWeights[second];
    }
  }
  if (isFiniteValue(priorVariance) && priorVariance >= 0.0) {
    write_results(index, vec4<f32>(MEANS[TARGET_VARIABLE], priorVariance, 1.0, 0.0));
    statuses[statusesOffset + index] = 0u;
  }
  return;
}`
    : ''
}
if (retained == 0u || retained < driftColumnCount) { return; }
${
  needsScaledRadius
    ? `let retainedDistance = select(distances[retained - 1u], distances[retained - 1u] * ${getWGSLFloatLiteral(1 / LOCAL_KRIGING_RADIUS_SCALE)}, useScaledRadius);
let coordinateScale = max(retainedDistance, 1e-20);`
    : 'let coordinateScale = max(distances[retained - 1u], 1e-20);'
}
var crossValues: array<f32, ${neighborCount}>;
var queryDesign: array<f32, ${Math.max(driftCount, 1)}>;
for (var row = 0u; row < retained; row++) {
  let position = read_positions(neighbors[row]);
  let observation = read_observations(neighbors[row]);
  let variable = ${props.mode === 'co-kriging' ? 'u32(observation.z)' : '0u'};
  for (var column = 0u; column < retained; column++) {
    let otherObservation = read_observations(neighbors[column]);
    matrix[row * SYSTEM_CAPACITY + column] = crossCovariance(position, read_positions(neighbors[column]), variable, ${props.mode === 'co-kriging' ? 'u32(otherObservation.z)' : '0u'}) / covarianceScale;
  }
  matrix[row * SYSTEM_CAPACITY + row] += observation.y / covarianceScale;
  var crossValue = 0.0;
  for (var support = 0u; support < SUPPORT_COUNT; support++) { crossValue += crossCovariance(position, read_supports(index * SUPPORT_COUNT + support).xy, variable, TARGET_VARIABLE) * supportWeights[support]; }
  crossValues[row] = crossValue; right[row] = crossValue / covarianceScale;
  for (var column = 0u; column < driftColumnCount; column++) {
    let value = ${drift};
    matrix[row * SYSTEM_CAPACITY + retained + column] = value;
    matrix[(retained + column) * SYSTEM_CAPACITY + row] = value;
  }
}
for (var column = 0u; column < driftColumnCount; column++) {
  let value = ${queryDrift};
  if (!isFiniteValue(value)) { return; }
  queryDesign[column] = value; right[retained + column] = value;
  for (var other = 0u; other < driftColumnCount; other++) { matrix[(retained + column) * SYSTEM_CAPACITY + retained + other] = 0.0; }
}
statuses[statusesOffset + index] = 2u;
`;
    const publish = `var prediction = ${driftCount ? '0.0' : 'MEANS[TARGET_VARIABLE]'};
${driftCount ? '' : exactPredictionSupport}
var variance = 0.0;
for (var first = 0u; first < SUPPORT_COUNT; first++) {
  for (var second = 0u; second < SUPPORT_COUNT; second++) {
    variance += crossCovariance(read_supports(index * SUPPORT_COUNT + first).xy, read_supports(index * SUPPORT_COUNT + second).xy, TARGET_VARIABLE, TARGET_VARIABLE) * supportWeights[first] * supportWeights[second];
  }
}
let varianceScale = max(variance, 1e-20);
for (var row = 0u; row < retained; row++) {
  let observation = read_observations(neighbors[row]);
  ${accumulatePrediction}
  variance -= ${solution}[row] * crossValues[row];
}
${driftCount ? '' : 'if (exactPredictionRow < retained) { prediction = read_observations(neighbors[exactPredictionRow]).x; }'}
for (var column = 0u; column < driftColumnCount; column++) { variance -= ${solution}[retained + column] * queryDesign[column] * covarianceScale; }
if (!isFiniteValue(prediction) || !isFiniteValue(variance) || variance < -1e-4 * varianceScale) { return; }
write_results(index, vec4<f32>(prediction, max(variance, 0.0), pivotRatio, f32(retained)));
statuses[statusesOffset + index] = 0u;
${props.output.weights ? `for (var row = 0u; row < retained; row++) { weights[weightsOffset + index * NEIGHBOR_COUNT + row] = ${solution}[row]; }` : ''}
`;
    if (!tiled) {
      return createGraphChunkGroupKernelNode(graph, {
        ...kernel,
        pipelineId: id,
        rowBase,
        totalLength: this.queryCount,
        parameterValues: candidateOffsets ? [candidateNeighbors!.length] : undefined,
        body: `let queryIndex = getChunkParameter(0u) + index;
${prepare}
if (!solveSystem(retained + driftColumnCount)) { results[resultsOffset + index * 4u + 2u] = pivotRatio; return; }
${publish}`
      });
    }
    return createConditionalSimulationBlockNode(graph, {
      ...kernel,
      invocationCount: queryCount * INTERPOLATION_SOLVE_WORKGROUP_SIZE,
      workgroupSize: INTERPOLATION_SOLVE_WORKGROUP_SIZE,
      blockStart: rowBase,
      declarations: `${kernel.declarations}
${candidateOffsets ? `const KRIGING_CANDIDATE_LENGTH: u32 = ${candidateNeighbors!.length}u;` : ''}
struct TiledKrigingPredictionState {
  retained: u32,
  driftColumnCount: u32,
  covarianceScale: f32,
  neighbors: array<u32, ${neighborCount}>,
  supportWeights: array<f32, ${supportCount}>,
  crossValues: array<f32, ${neighborCount}>,
  queryDesign: array<f32, ${Math.max(driftCount, 1)}>,
}
var<private> predictionState: TiledKrigingPredictionState;
fn prepareTiledKriging(index: u32, queryIndex: u32) {
  systemSize = 0u;
  ${prepare}
  predictionState = TiledKrigingPredictionState(retained, driftColumnCount, covarianceScale, neighbors, supportWeights, crossValues, queryDesign);
  systemSize = retained + driftColumnCount;
}
fn publishTiledKriging(index: u32) {
  let retained = predictionState.retained;
  let driftColumnCount = predictionState.driftColumnCount;
  let covarianceScale = predictionState.covarianceScale;
  let neighbors = predictionState.neighbors;
  let supportWeights = predictionState.supportWeights;
  let crossValues = predictionState.crossValues;
  let queryDesign = predictionState.queryDesign;
  ${publish}
}`,
      body: `let queryRow = workgroupIndex;
let queryIndex = getChunkParameter(0u) + queryRow;
if (localInvocationIndex == 0u) { prepareTiledKriging(queryRow, queryIndex); }
let size = workgroupUniformLoad(&systemSize);
if (size == 0u) { return; }
let solved = solveTiledSystem(size, localInvocationIndex);
if (localInvocationIndex == 0u) {
  if (solved) { publishTiledKriging(queryRow); }
  else { results[resultsOffset + queryRow * 4u + 2u] = pivotRatio; }
}`
    });
  }

  /** Builds usable sample positions and the published grid once for all query dispatches. */
  private getSampleIndexNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    usableSampleWGSL: string,
    maximumChunkQueryCount: number
  ) {
    const {props, id} = this;
    const sampleCount = props.positions.length;
    const candidateCount = getSampleIndexCandidateCount(this.neighborCount);
    const candidates = createTransientView(
      graph,
      `${id}-index-rows`,
      'uint32',
      maximumChunkQueryCount * candidateCount + sampleCount * 2
    );
    const grid = createInterpolationSampleIndex(graph, {
      id: `${id}-index`,
      operation: 'GPULocalKriging',
      positions: props.positions,
      sampleBindings: [
        {name: 'observations', view: props.observations, type: 'f32', access: 'read'},
        ...(this.suppliedDrift
          ? [
              {
                name: 'sampleDrift',
                view: props.sampleDrift!,
                type: 'f32' as const,
                access: 'read' as const
              }
            ]
          : [])
      ],
      sampleDeclarations: `${getPackedPredictionAccessors({observations: 4})}\n${usableSampleWGSL}`,
      candidatesWithPositions: candidates
    });
    return {...grid, candidates};
  }

  /** Lists exact grid candidates into reusable query-sized scratch; shared sample tail is untouched. */
  private getGridCandidateNode<Parameters>(
    graph: GPUCommandGraph<Parameters>,
    props: PackedLocalKrigingProps,
    grid: Omit<InterpolationSampleIndex<Parameters>, 'nodes'> & {
      candidates: GraphDataView<'uint32'>;
    },
    id: string
  ): GPUCommandNode<Parameters> {
    const candidateCount = getSampleIndexCandidateCount(this.neighborCount);
    const latticeWGSL = getNeighborSearchLatticeWGSL('knn', grid.gridSize);
    const hasFiniteSearchRadius = Number.isFinite(props.searchRadius);
    return createGraphChunkGroupKernelNode(graph, {
      id,
      pipelineId: `${this.id}-index-candidates`,
      operation: 'GPULocalKriging',
      variant: 'sample-index-candidates',
      invocationCount: props.supports.length / this.supportCount,
      workgroupSize: LOCAL_KRIGING_QUERY_WORKGROUP_SIZE,
      bindings: [
        {name: 'supports', view: props.supports, type: 'f32', access: 'read'},
        {name: 'parameters', view: grid.parameters, type: 'f32', access: 'read'},
        {name: 'cellOffsets', view: grid.cellOffsets, type: 'u32', access: 'read'},
        {name: 'sortedTargets', view: grid.sortedTargets, type: 'u32', access: 'read'},
        {name: 'candidates', view: grid.candidates, type: 'u32', access: 'read_write'}
      ],
      declarations: `${getPackedPredictionAccessors({supports: props.supports.format === 'float32x4' ? 4 : 2})}\n${latticeWGSL}\n${IS_FINITE_VALUE_WGSL}\n${INTERPOLATION_GRID_LATTICE_WGSL}\n${INTERPOLATION_GRID_RESCAN_WGSL}\n${getInsertNeighborWGSL(candidateCount)}
${hasFiniteSearchRadius ? SAME_SUPPORT_COORDINATE_WGSL : ''}`,
      body: `for (var slot = 0u; slot < K; slot++) { candidates[candidatesOffset + index * K + slot] = 0xffffffffu; }
var center = vec2<f32>(0.0); var weightSum = 0.0;
${hasFiniteSearchRadius ? COINCIDENT_SUPPORT_LOCALS_WGSL : ''}
for (var support = 0u; support < ${this.supportCount}u; support++) {
  let value = read_supports(index * ${this.supportCount}u + support);
  let weight = ${props.supports.format === 'float32x4' ? 'value.z' : '1.0'};
  if (!isFiniteValue(value.x) || !isFiniteValue(value.y) || !isFiniteValue(weight) || weight < 0.0) { return; }
  center += value.xy * weight; weightSum += weight;
  ${
    hasFiniteSearchRadius
      ? `let point = value.xy;
  ${TRACK_COINCIDENT_SUPPORT_WGSL}`
      : ''
  }
}
if (!(weightSum > 0.0) || !isFiniteValue(weightSum)) { return; }
center /= weightSum;
${hasFiniteSearchRadius ? 'if (hasPositiveSupport && supportsCoincide) { center = coincidentPosition; }' : ''}
let x = center.x; let y = center.y;
let lattice = readKrigingGridLattice();
if (!lattice.valid) {
  candidates[candidatesOffset + index * K] = GRID_RESCAN;
  return;
}
if (cellOffsets[cellOffsetsOffset + CELL_COUNT] == 0u) { return; }
var found = 0u; var bestDistances: array<f32, ${candidateCount}>; var bestIds: array<u32, ${candidateCount}>;
${getNearestNeighborSearchWGSL('true')}
for (var slot = 0u; slot < found; slot++) { candidates[candidatesOffset + index * K + slot] = bestIds[slot]; }`
    });
  }
}

/** Decode one query status: 0 complete, 1 invalid/insufficient input, 2 singular solve, 3 incomplete candidates. */
export function decodeGPULocalKrigingStatus(
  input: Uint32Array | Uint8Array | ArrayBuffer,
  row: number = 0
) {
  return decodeInterpolationPredictionStatus('decodeGPULocalKrigingStatus', input, row);
}
