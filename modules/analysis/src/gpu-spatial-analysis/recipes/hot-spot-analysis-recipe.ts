// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {resolveRecipeDestinations} from './recipe-utils';

import {addPreparedRecipe, writeRecipeParameters} from './prepared-recipe';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUClassBreaks, GPUColorScale} from '../../dataframe-analysis/column-classification/index';
import type {
  GPUClassBreaksProps,
  GPUColorScaleProps
} from '../../dataframe-analysis/column-classification/index';
import {
  createFillNode,
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GET_QUIET_NAN_SEEDED_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {GPUCellAggregation} from '../cell-aggregation/index';
import type {GPUCellTable} from '../cell-aggregation/index';
import {CELL_KEY_WGSL} from '../cell-aggregation/cell-keys';
import {getPointInPolygonContainmentContext} from '../spatial-join/gpu-point-in-polygon-join';
import {GPULonLatPolygonPreparation} from '../lon-lat-polygons/index';
import {GPUCellCover} from '../cell-cover/index';
import {GPUCellGeometry, GPUCellMeasures, GPUPointToCell} from '../cell-indexing/index';
import {getCellTopologyStride} from '../cell-topology/index';
import {
  GPU_DEFAULT_INFERENCE_ALTERNATIVE,
  GPU_EARTH_AUTHALIC_RADIUS_METERS,
  resolveGPUSpatialContext,
  resolveGPUSecondarySpatialContext,
  GPU_LINEAR_EDGE_MODELS,
  type GPUInferenceAlternative,
  type GPUInferenceMetadata,
  type GPUMultipleTestingMethod,
  type GPUPackedGeometryPort,
  type GPUPolygonGeometryPort,
  type GPURecipeStatusPort,
  type GPUSpatialContext,
  type GPUSpatialContextSupport,
  type GPUStatusScalar
} from '../../analysis-core/contracts/index';
import {
  GPUParameterBuffer,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPUNeighborSearch} from '../neighbor-search/index';
import {
  GPU_PERMUTATION_PARAMETER_LENGTH,
  GPULocalPermutationTest
} from '../permutation-inference/index';
import type {
  GPULocalPermutationStatistic,
  GPULocalPermutationTestOutput
} from '../permutation-inference/index';
import {
  getGPUSpatialAutocorrelationParameterValues,
  GPUHotSpotAnalysis,
  GPU_SPATIAL_AUTOCORRELATION_PARAMETER_LENGTH,
  GPU_SPATIAL_AUTOCORRELATION_STATISTICS_LENGTH,
  type GPUSpatialAutocorrelationSettings
} from '../spatial-autocorrelation/index';
import {snapshotWeightsStatus} from '../spatial-weights/weights-construction-snapshot';
import {GPULatticeWeights} from '../spatial-weights/index';
import type {
  GPULatticeCriterion,
  GPUSpatialWeights,
  GPUSpatialWeightsOutput
} from '../spatial-weights/index';
import {
  addCellDiskWeightsNodes,
  assertRecipe,
  createTransientSpatialWeights,
  getCellKeySearchWGSL,
  getOrCreateView,
  RecipeBuilder,
  type GPURecipeOverrides,
  type GPURecipeResult,
  type ProvidedCellTable
} from './recipe-utils';

const ID = 'GPUHotSpotAnalysisRecipe';

/** Default of {@link GPUHotSpotAnalysisRecipeProps.minimumNeighbors} (ArcGIS guidance for Gi*). */
export const GPU_HOT_SPOT_DEFAULT_MINIMUM_NEIGHBORS = 8;

/** Default of {@link GPUHotSpotAnalysisRecipeProps.multipleTesting}. */
export const GPU_HOT_SPOT_DEFAULT_MULTIPLE_TESTING: GPUMultipleTestingMethod = 'benjamini-hochberg';

/**
 * Study area of the points source: polygon features in the four-level `GPUPolygonGeometryPort`
 * layout (one packed `positions` view, longitude/latitude degrees), as `GPUCellCover` takes them.
 * Every cell whose center lies inside the polygons is an analysis row, empty or not.
 */
export type GPUHotSpotStudyArea = GPUPackedGeometryPort<GPUPolygonGeometryPort> & {
  /** Candidate cells `GPUCellCover` tests (see its `candidateCapacity`). */
  candidateCapacity: number;
  /**
   * Capacity of the raw cover, which lists a cell once per covering feature before it is
   * deduplicated. Defaults to `cellCapacity`; raise it when features overlap.
   */
  coverCapacity?: number;
};

/**
 * Input rows: points aggregated onto every cell of a study area, linked by grid topology.
 *
 * Rows are the study-area cells (cell centers inside `studyArea`, sorted by key), zero-count cells
 * included, so Gi* sees the true null (cold spots are possible and the mean is not inflated).
 * Points outside the study area are excluded and counted in `pointsOutsideStudyArea`. Neighbors
 * are the cells within `neighborRings` grid steps that are also study cells, not a metric radius.
 */
export type GPUHotSpotPointsSource = {
  kind: 'points';
  /** Longitude/latitude degrees per point. */
  positions: GraphDataView<'float32x2'>;
  /** Optional per-point value summed per cell; the cell count is analysed when absent. */
  values?: GraphDataView<'float32'>;
  /** Optional per-point mask. */
  mask?: GraphDataView<'uint32'>;
  /** Cell family. `'quadbin'` bins the points directly; `'h3'` goes through `GPUPointToCell`. */
  family: 'quadbin' | 'h3';
  /** Cell resolution. */
  resolution: number;
  /** Study area whose cells are the analysis rows. */
  studyArea: GPUHotSpotStudyArea;
  /**
   * Context of `studyArea` declared separately; must match `spatialContext` in datum, coordinate
   * space, metric, units and planar frame. Omitted means one context describes both inputs.
   * Longitude/latitude needs linear edges unless `prepare` is true: this context feeds preparation,
   * then prepared edges are compared with the primary context resolved to linear edges.
   */
  studyAreaSpatialContext?: GPUSpatialContext;
  /** Rows of the study table (and of every per-cell output): an upper bound on the study cells. */
  cellCapacity: number;
  /**
   * Capacity of the occupied-cell table of the points, which also holds cells outside the study
   * area. Defaults to `cellCapacity`. Overflow drops the largest keys (see the `point-aggregation`
   * status).
   */
  pointCellCapacity?: number;
  /**
   * Grid distance of the neighborhood: all cells within this many steps (a disk, self excluded).
   * Defaults to 1 for `'quadbin'` (8 neighbors) and 2 for `'h3'` (18 neighbors), the smallest disks
   * that reach the default `minimumNeighbors` of 8. Integer in `[1, 8]`.
   */
  neighborRings?: number;
  /**
   * Slots of the neighbor CSR. Defaults to the largest possible, `cellCapacity` times the disk
   * size minus one.
   */
  neighborCapacity?: number;
  /**
   * Optional metric neighborhood replacing the grid rings: a great-circle distance band in meters
   * over the cell centers. Exclusive with `neighborRings` and `neighborCapacity`. The
   * `minimumNeighbors` guard still applies (rows with a sparse band are NaN).
   */
  distanceBand?: GPUHotSpotDistanceBand;
};

/**
 * Metric neighborhood of the points source: every study cell whose center lies within a
 * great-circle radius of the focal cell's center (`GPUNeighborSearch` in radius mode over the cell
 * centers). Cell centers are longitude/latitude degrees, so the context must be
 * `{coordinateSpace: 'longitude-latitude', metric: 'great-circle'}` and the radius is in its
 * `units` (meters by default); a radius in degrees would turn the band into an ellipse that
 * shrinks east-west with latitude, so any other context throws.
 */
export type GPUHotSpotDistanceBand = {
  /** Longitude/latitude great-circle context of the cell centers. */
  spatialContext: GPUSpatialContext;
  /**
   * Per-frame `getGPUNeighborSearchParameterValues` view: `bounds` in degrees, `radius` in
   * `spatialContext.units` (meters by default), binary weights for classic Gi*.
   */
  neighborSearchParameters: GraphDataView<'float32'>;
  /** Search grid size passed to `GPUNeighborSearch` (`[columns, rows]`). */
  gridSize: readonly [number, number];
  /** Slots of the neighbor CSR. */
  neighborCapacity: number;
  /**
   * Row-standardize the band weights, passed to `GPUNeighborSearch` as its compile-time
   * `rowStandardize` so the weights carry `info.transform: 'row'` and masked neighbors are
   * re-normalized by the consumers. It overrides the per-frame `rowStandardize` field of
   * `neighborSearchParameters`. Defaults to false: classic binary Gi* (`info.transform: 'binary'`).
   */
  rowStandardize?: boolean;
};

/** Contexts {@link GPUHotSpotDistanceBand} accepts. */
const DISTANCE_BAND_SPATIAL_CONTEXT_SUPPORT: GPUSpatialContextSupport = Object.freeze({
  coordinateSpaces: Object.freeze(['longitude-latitude'] as const),
  metrics: Object.freeze(['great-circle'] as const),
  measure: 'distance'
});

/** Input rows: a dense raster of values on a regular lattice (row-major `y * width + x`). */
export type GPUHotSpotLatticeSource = {
  kind: 'lattice';
  /** One value per lattice cell, `width * height` rows. */
  values: GraphDataView<'float32'>;
  /** Optional per-cell mask. */
  mask?: GraphDataView<'uint32'>;
  /** Lattice columns. */
  width: number;
  /** Lattice rows. */
  height: number;
  /** Neighborhood shape. Defaults to `'queen'`. */
  criterion?: GPULatticeCriterion;
  /** Neighborhood radius in cells. Defaults to 1. */
  radius?: number;
  /** Slots of the neighbor CSR. */
  neighborCapacity: number;
};

type GPUHotSpotPermutationStatus = Required<
  Pick<
    GPULocalPermutationTestOutput['status'],
    'overflow' | 'weightsOverflow' | 'candidateOverflow' | 'invalidInput' | 'invalidCount'
  >
> &
  Partial<Pick<GPULocalPermutationTestOutput['status'], 'complete' | 'ineligibleCount'>>;

/** Optional pseudo p-value confirmation of the Gi* hot spots. */
export type GPUHotSpotPermutationOptions = {
  /**
   * A `GPUParameterBuffer` of at least `GPU_PERMUTATION_PARAMETER_LENGTH` uint32 values that the
   * recipe fills from `settings` (`seed`, `permutationCount`, `significanceLevel`).
   */
  parameters: GPUParameterBuffer<'uint32'>;
  /** Compile-time upper bound of the per-frame permutation count. */
  maximumPermutations: number;
  /**
   * Local statistic. Defaults to the one the Gi stage maps: `'localGStar'`, or `'localG'` when the
   * recipe's `selfWeight` is 0. The permutation test has a fixed focal weight (1 for
   * `'localGStar'`, none for `'localG'`), so `'localGStar'` needs `selfWeight` 1 and `'localG'`
   * needs `selfWeight` 0; any other combination throws at construction.
   */
  statistic?: GPULocalPermutationStatistic;
  /** Tail of the pseudo p-value. */
  alternative?: GPUInferenceAlternative;
  /** Compile-time neighbor bound, up to 64. */
  maximumNeighbors?: number;
  /** Multiple-testing control of `significant`. Defaults to `'none'`. */
  multipleTesting?: GPUMultipleTestingMethod;
};

/** Optional class breaks and colors of the Gi* z-scores. */
export type GPUHotSpotColorOptions = {
  /** `getGPUClassBreaksParameterValues` view. */
  classBreaksParameters: GraphDataView<'float32'>;
  /** Compile-time class capacity. */
  maximumClassCount: number;
  /** Compiled class-break methods. */
  methods?: GPUClassBreaksProps['methods'];
  /** `getGPUColorScaleParameterValues` view. */
  colorScaleParameters: GraphDataView<'float32'>;
  /** Packed rgba8 palette. */
  palette: GraphDataView<'uint32'>;
  /** Compile-time palette length bound. */
  maximumPaletteCount: number;
};

/**
 * Per-frame inference settings of {@link addHotSpotAnalysisRecipe}: the autocorrelation settings
 * of `GPUHotSpotAnalysis` (significance level, optional fixed moments) and, with `permutation`,
 * the permutation seed and count. The recipe packs them into its `GPUParameterBuffer`s and derives
 * `result.inference` and `result.permutationInference` from the same object.
 */
export type GPUHotSpotAnalysisRecipeSettings = GPUSpatialAutocorrelationSettings & {
  /** Permutation seed, with `permutation`. Defaults to 0. */
  seed?: number;
  /** Per-frame permutation count, with `permutation`. Defaults to `maximumPermutations`. */
  permutationCount?: number;
};

/** Properties for {@link addHotSpotAnalysisRecipe}. */
export type GPUHotSpotAnalysisRecipeProps = GPURecipeOverrides<
  Record<never, never>,
  {
    zScores?: GraphDataView<'float32'>;
    bins?: GraphDataView<'sint32'>;
    pValues?: GraphDataView<'float32'>;
    neighborCounts?: GraphDataView<'uint32'>;
    globalStatistics?: GraphDataView<'float32'>;
    /** Mirrors `result.status`. */
    status?: {
      weightsOverflow?: GPUStatusScalar;
      /** One-row scalar: the unclamped neighbor total, for sizing the neighbor capacity (stage `weights`). */
      weightsRequiredCount?: GPUStatusScalar;
      /** One-row scalar: study rows dropped by the distance band (non-finite or out of bounds). */
      weightsInvalidCount?: GPUStatusScalar;
      /** One-row scalar: rows set to NaN by the `minimumNeighbors` guard. */
      invalidCount?: GPUStatusScalar;
      /** One-row scalar: points that fell outside the study area (points source). */
      pointsOutsideStudyArea?: GPUStatusScalar;
    };
    /** Optional status scalars of the study-area cover (points source, stage `study-area`). */
    studyArea?: {
      status?: {
        requiredCount?: GPUStatusScalar;
        /** Features rejected for an unsplit non-pole antimeridian-crossing edge. */
        invalidCount?: GPUStatusScalar;
        /** Features reaching beyond the latitude limit of the cover. */
        uncertainCount?: GPUStatusScalar;
      };
    };
    permutation?: {
      exceedances?: GraphDataView<'uint32'>;
      pseudoPValues?: GraphDataView<'float32'>;
      significant?: GraphDataView<'uint32'>;
      /**
       * Observed local statistic per row of the permutation test (`GPULocalPermutationTest`
       * `output.observed`, esda scaling). Written only when given.
       */
      observed?: GraphDataView<'float32'>;
      status?: Partial<GPUHotSpotPermutationStatus>;
    };
    color?: {
      breaks?: GraphDataView<'float32'>;
      classCount?: GraphDataView<'uint32'>;
      colors?: GraphDataView<'uint32'>;
      classIndices?: GraphDataView<'uint32'>;
    };
  },
  {
    /**
     * The deduplicated study table (`cells`, `rowCount` = cover multiplicity, `status.count`, `status.overflow`).
     * A supplied candidateOverflow is the joined table's source-loss destination; the raw study
     * aggregation retains a separate stage word.
     */
    table?: ProvidedCellTable;
    /** The occupied-cell table of the points. A supplied status.sumOverflow must be one uint32 row. */
    pointTable?: ProvidedCellTable;
    centers?: GraphDataView<'float32x2'>;
    values?: GraphDataView<'float32'>;
    mask?: GraphDataView<'uint32'>;
    weights?: Partial<GPUSpatialWeights>;
    pointKeys?: GraphDataView<'uint32x2'>;
  }
> & {
  /** Prefix for every node and transient ID. Defaults to `'hot-spot-recipe'`. */
  id?: string;
  /** Study-area polygon context (points source); defaults to longitude/latitude with metric none. */
  spatialContext?: GPUSpatialContext;
  /** Prepare longitude/latitude polygons on the GPU before containment. Defaults to false. */
  prepare?: boolean;
  /** Maximum prepared vertices; required with `prepare: true`. */
  preparedPositionCapacity?: number;
  /** Per-frame getGPULonLatPolygonPreparationParameterValues view; required with preparation. */
  preparationParameters?: GraphDataView<'float32'>;
  /** Where the rows come from. */
  source: GPUHotSpotPointsSource | GPUHotSpotLatticeSource;
  /**
   * Inference settings; change them per frame with `result.setSettings`. Defaults to `{}` (every
   * setting at its default).
   */
  settings?: GPUHotSpotAnalysisRecipeSettings;
  /**
   * A `GPUParameterBuffer` of at least `GPU_SPATIAL_AUTOCORRELATION_PARAMETER_LENGTH` float32
   * values that the recipe fills from `settings`.
   */
  parameters: GPUParameterBuffer<'float32'>;
  /** Weight of the focal row in Gi*. Defaults to 1 (classic Gi*). */
  selfWeight?: number;
  /**
   * Points source only. `'density'` (default) analyses value (or count) per square kilometer of
   * cell area, which is what makes Web Mercator `'quadbin'` cells comparable across latitudes
   * (a tile's area shrinks with the cosine of latitude). `'count'` analyses the raw count or sum
   * and is allowed for `'h3'` only (cells are approximately equal area); `'quadbin'` throws.
   * Areas are spherical on the authalic sphere (`GPU_EARTH_AUTHALIC_RADIUS_METERS`), the same
   * sphere `GPUCellMeasures` uses for H3, so both families share one model.
   */
  analyze?: 'density' | 'count';
  /**
   * Minimum number of neighbors other than the row itself for the analytic Gi* test. Rows below it
   * get NaN `zScores` and `pValues` and bin 0, are excluded from the multiple-testing family, and
   * are counted in the `minimum-neighbors` status `invalidCount` (together with any other included
   * row whose z-score is undefined). Defaults to 8 (ArcGIS guidance for Gi*). Values 0 and 1 both
   * only reject rows with no neighbor (the minimum `GPUHotSpotAnalysis` accepts). Rows below the
   * minimum still count in the global moments and in the neighbor sums of other rows. Permutation
   * confirmation uses its own family (1 to `permutation.maximumNeighbors` positive-weight
   * neighbors), described by `result.permutationInference.testedRowsDefinition`.
   */
  minimumNeighbors?: number;
  /**
   * Multiple-testing correction of the Gi* bins, passed to `GPUHotSpotAnalysis`. Defaults to
   * `'benjamini-hochberg'` (the ArcGIS "Apply False Discovery Rate Correction" option). The test
   * family is every row with a defined z-score, never a viewport.
   *
   * Legend contract, stable across this setting: bins `+-1`, `+-2`, `+-3` mean 90%, 95% and 99%
   * confidence hot (`+`) or cold (`-`) spots. Without correction that is `|z| >= 1.645, 1.960,
   * 2.576`; with Benjamini-Hochberg it means the BH step-up test passes at q = 0.10, 0.05, 0.01.
   * `inference` on the result states which one applies.
   */
  multipleTesting?: GPUMultipleTestingMethod;
  /** Permutation confirmation; skipped when absent. */
  permutation?: GPUHotSpotPermutationOptions;
  /** Class breaks and colors of the z-scores; skipped when absent. */
  color?: GPUHotSpotColorOptions;
};

/** Named outputs of {@link addHotSpotAnalysisRecipe}. Views are caller-owned when passed in. */
export type GPUHotSpotAnalysisRecipeOutputs = Pick<
  GPUHotSpotAnalysisRecipeViews,
  'zScores' | 'bins' | 'pValues' | 'neighborCounts' | 'globalStatistics' | 'permutation' | 'color'
>;

/** Ports between hot-spot stages. */
export type GPUHotSpotAnalysisRecipeIntermediates = Pick<
  GPUHotSpotAnalysisRecipeViews,
  'table' | 'centers' | 'values' | 'mask' | 'weights'
>;

/** Hot-spot outputs, intermediates and top-level convenience fields. */
export type GPUHotSpotAnalysisRecipeResult = Omit<
  GPURecipeResult<GPUHotSpotAnalysisRecipeOutputs, GPUHotSpotAnalysisRecipeIntermediates>,
  'status'
> &
  GPUHotSpotAnalysisRecipeViews;

type GPUHotSpotAnalysisRecipeViews = {
  /** Rows of every per-cell output. */
  rowCount: number;
  /**
   * Study table (points source only): `cells` are the sorted study-area cells, `rowCount` and
   * `sum` describe the points joined onto them (0 for empty cells), `status.count` the occupied rows.
   */
  table?: GPUCellTable;
  /** Cell centers (points source only). */
  centers?: GraphDataView<'float32x2'>;
  /** Per-row analysis value (density or count/sum) and inclusion mask. */
  values: GraphDataView<'float32'>;
  mask?: GraphDataView<'uint32'>;
  weights: GPUSpatialWeights;
  zScores: GraphDataView<'float32'>;
  bins: GraphDataView<'sint32'>;
  pValues: GraphDataView<'float32'>;
  neighborCounts: GraphDataView<'uint32'>;
  globalStatistics: GraphDataView<'float32'>;
  /** How `zScores`, `pValues` and `bins` were produced, for building a legend. */
  inference: GPUInferenceMetadata;
  /** Metadata of the permutation confirmation; present with `permutation`. */
  permutationInference?: GPUInferenceMetadata;
  /**
   * Writes `settings` into the parameter buffers for the next submitted encoding and updates
   * `inference` and `permutationInference` from the same object. Throws, writing nothing, on
   * invalid settings.
   */
  setSettings: (settings: GPUHotSpotAnalysisRecipeSettings) => void;
  /** Present when `permutation` was requested. */
  permutation?: {
    exceedances: GraphDataView<'uint32'>;
    pseudoPValues: GraphDataView<'float32'>;
    significant: GraphDataView<'uint32'>;
    /** Present when `output.permutation.observed` was given. */
    observed?: GraphDataView<'float32'>;
    status: GPUHotSpotPermutationStatus;
  };
  /** Status words next to the per-stage `stages`. */
  status: {
    /** One-row flag: 1 when the neighbor list overflowed its capacity (stage `weights`). */
    weightsOverflow: GPUStatusScalar;
    /**
     * Unclamped neighbor total, for `getGPUSpatialWeightsCapacityPlan` (stage `weights`). Every
     * source reports it.
     */
    weightsRequiredCount: GPUStatusScalar;
    /** Study rows dropped by the distance band; present with a `distanceBand` (stage `weights`). */
    weightsInvalidCount?: GPUStatusScalar;
    /** Rows set to NaN because they had fewer than `minimumNeighbors` neighbors. */
    invalidCount: GPUStatusScalar;
    /** Points outside the study area (points source only). */
    pointsOutsideStudyArea?: GPUStatusScalar;
  } & {
    stages: readonly {
      stage: string;
      code?: GPUStatusScalar;
      status: GPURecipeStatusPort['stages'][number]['status'] &
        Pick<GPUCellTable['status'], 'sumOverflow'> &
        Partial<
          Pick<GPUHotSpotPermutationStatus, 'weightsOverflow' | 'invalidInput' | 'ineligibleCount'>
        >;
    }[];
  };
  /** Present when `color` was requested. */
  color?: {
    breaks: GraphDataView<'float32'>;
    classCount: GraphDataView<'uint32'>;
    colors: GraphDataView<'uint32'>;
    classIndices: GraphDataView<'uint32'>;
  };
};

const AUTHALIC_RADIUS_KILOMETERS = GPU_EARTH_AUTHALIC_RADIUS_METERS / 1000;

/**
 * WGSL `getQuadbinAreaKilometers(key: vec2u(high, low)) -> f32`: the exact area of a Web Mercator
 * tile on the authalic sphere, the spherical rectangle `R^2 dLon (sin(lat1) - sin(lat2))`.
 * With the tile's Mercator ordinates `t = pi (1 - 2 y / 2^z)`, `sin(lat) = tanh(t)`, and
 * `tanh(t1) - tanh(t2) = sinh(t1 - t2) / (cosh(t1) cosh(t2))` with `t1 - t2 = 2 pi / 2^z`, which
 * avoids subtracting two nearly equal sines at high resolutions. The tile row decode mirrors
 * `geometryGetQuadbinTile` of `GPUCellGeometry`.
 */
function getQuadbinAreaWGSL(): string {
  return `const PI: f32 = 3.14159265358979;
const EARTH_RADIUS_SQUARED_KILOMETERS: f32 = ${getWGSLFloatLiteral(AUTHALIC_RADIUS_KILOMETERS * AUTHALIC_RADIUS_KILOMETERS)};
fn compactEvenBits(value: u32) -> u32 {
  var x = value & 0x55555555u;
  x = (x | (x >> 1u)) & 0x33333333u;
  x = (x | (x >> 2u)) & 0x0f0f0f0fu;
  x = (x | (x >> 4u)) & 0x00ff00ffu;
  x = (x | (x >> 8u)) & 0x0000ffffu;
  return x;
}
fn getQuadbinAreaKilometers(key: vec2u) -> f32 {
  if (!cellIsValidQuadbin(key)) {
    return 0.0;
  }
  let z = (key.x >> 20u) & 0x1fu;
  let morton = cellGetCompactKey(key, 52u - 2u * z, 2u * z);
  let y = compactEvenBits(morton.y >> 1u) | (compactEvenBits(morton.x >> 1u) << 16u);
  let tiles = f32(1u << z);
  let step = 2.0 * PI / tiles;
  let north = PI * f32(i32(1u << z) - 2 * i32(y)) / tiles;
  let south = north - step;
  return EARTH_RADIUS_SQUARED_KILOMETERS * step * sinh(step) / (cosh(north) * cosh(south));
}`;
}

/** Fixed neighbors per disk used only to size defaults. */
function getDiskNeighborCount(family: GPUHotSpotPointsSource['family'], rings: number): number {
  return getCellTopologyStride(family, {type: 'disk', k: rings}) - 1;
}

/**
 * Hot spot analysis recipe: points on a study area, or a raster, to Getis-Ord Gi* hot and cold
 * spots, optionally confirmed by conditional permutation and colored by class breaks.
 *
 * With `prepare: true`, `GPULonLatPolygonPreparation` precedes the study-area cover and adds
 * `study-area-preparation` diagnostics to `status.stages`.
 *
 * Chain (points source): `GPUCellCover` (study-area cells) -> `GPUCellAggregation` (sorted unique
 * study table) and `GPUPointToCell` (H3 only) -> `GPUCellAggregation` (sorted point table) -> a
 * join kernel (binary search of each study key in the point table; empty cells get 0) -> area
 * normalization (`GPUCellMeasures` for H3, the exact spherical rectangle for Quadbin) ->
 * `GPUCellTopology` disk -> binary-searched CSR weights -> `GPUHotSpotAnalysis` ->
 * `invalidCount` tally -> `GPULocalPermutationTest` -> `GPUClassBreaks` -> `GPUColorScale`.
 * A lattice source replaces the study and aggregation stages with `GPULatticeWeights` over the
 * dense raster.
 *
 * Statistical contract:
 * - Every study-area cell is a row, zeros included, so the global mean and deviation describe the
 *   whole area and clusters of empty cells can be cold spots. Weighted-point sum saturation
 *   publishes the exact aggregation sumOverflow view on the point stage and joined table,
 *   suppressing occupied sums with NaN while retaining counts and the study inclusion mask.
 *   Arithmetic saturation or upstream capacity loss excludes all rows from dependent inference,
 *   including fixed-moment inference. Joined candidateOverflow reports upstream table/cover loss
 *   separately from the destination overflow and sumOverflow words.
 * - Neighbors are topological (grid disk), never a metric radius in degrees.
 * - Rows with fewer than `minimumNeighbors` (default 8) neighbors are NaN, not a plain
 *   standardized value, and are outside the multiple-testing family.
 * - `multipleTesting` defaults to Benjamini-Hochberg. Bins `+-1/2/3` always mean 90/95/99%
 *   confidence; with correction, BH at q = 0.10/0.05/0.01. `result.inference` records this.
 *
 * Rows are study cells (`cellCapacity`) or lattice cells. Everything except the output views is
 * graph-owned; pass caller-owned views for the results you read back.
 *
 * Status: `status.stages` lists, in order, `study-area` (count, overflow, candidate overflow,
 * required count, rejected and latitude-limited features), `study-table` and `point-aggregation`
 * (count, overflow, required count, plus point sumOverflow for weighted points) for a points source;
 * `weights` (overflow, plus the unclamped neighbor total for a lattice or distance band and the dropped rows of a distance band);
 * `minimum-neighbors`; and with `permutation`, `permutation`. When supplied, the permutation
 * `complete` view certifies eligible tests and `ineligibleCount` counts design exclusions.
 */
export function addHotSpotAnalysisRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUHotSpotAnalysisRecipeProps
): GPUHotSpotAnalysisRecipeResult {
  return addPreparedRecipe(graph, props, declareHotSpotAnalysisRecipe);
}

function snapshotHotSpotCellTable(table: ProvidedCellTable | undefined) {
  const fields = captureConstructionFields(table ?? {}, ['cells', 'rowCount', 'sum', 'status']);
  return Object.freeze({
    ...fields,
    status:
      fields.status &&
      captureConstructionFields(fields.status, [
        'count',
        'overflow',
        'requiredCount',
        'candidateOverflow',
        'sumOverflow'
      ])
  });
}

function declareHotSpotAnalysisRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUHotSpotAnalysisRecipeProps
): GPUHotSpotAnalysisRecipeResult {
  const id = props.id ?? 'hot-spot-recipe';
  const {source, permutation} = props;
  validateRequirement(
    id,
    source.kind !== 'points' || source.family === 'quadbin' || source.family === 'h3',
    "source.family must be 'quadbin' or 'h3' for points"
  );
  const destinations = resolveRecipeDestinations(id, props);
  const spatialContext = props.spatialContext ?? {
    coordinateSpace: 'longitude-latitude',
    metric: 'none'
  };
  if (props.prepare) {
    if (spatialContext.coordinateSpace !== 'longitude-latitude') {
      throw new Error(`${id} prepare needs a longitude-latitude spatialContext`);
    }
    if (props.preparedPositionCapacity === undefined) {
      throw new Error(`${id} prepare needs preparedPositionCapacity`);
    }
    if (!Number.isInteger(props.preparedPositionCapacity) || props.preparedPositionCapacity < 1) {
      throw new Error(`${id} preparedPositionCapacity must be a positive integer`);
    }
    if (!props.preparationParameters) {
      throw new Error(`${id} prepare needs preparationParameters`);
    }
  }
  if (props.prepare && source.kind !== 'points') {
    throw new Error(`${id} prepare needs a points source`);
  }
  const builder = new RecipeBuilder(graph);
  const {
    status: statusDestinations,
    studyArea: studyAreaDestinations,
    permutation: permutationDestinations,
    color: colorDestinations,
    ...analytic
  } = captureConstructionFields(destinations ?? {}, [
    'status',
    'studyArea',
    'permutation',
    'color',
    'zScores',
    'bins',
    'pValues',
    'neighborCounts',
    'globalStatistics'
  ]);
  const status = captureConstructionFields(statusDestinations ?? {}, [
    'weightsOverflow',
    'weightsRequiredCount',
    'weightsInvalidCount',
    'invalidCount',
    'pointsOutsideStudyArea'
  ]);
  const studyAreaStatus = captureConstructionFields(studyAreaDestinations?.status ?? {}, [
    'requiredCount',
    'invalidCount',
    'uncertainCount'
  ]);
  const colorOptions = props.color;
  const color =
    colorOptions &&
    captureConstructionFields(colorOptions, [
      'classBreaksParameters',
      'maximumClassCount',
      'methods',
      'colorScaleParameters',
      'palette',
      'maximumPaletteCount'
    ]);
  const providedColor = captureConstructionFields(colorDestinations ?? {}, [
    'breaks',
    'classCount',
    'colors',
    'classIndices'
  ]);
  validateRequirement(
    id,
    permutationDestinations === undefined || Boolean(permutation),
    'output.permutation requires permutation; received a destination for a disabled stage'
  );
  validateRequirement(
    id,
    colorDestinations === undefined || Boolean(color),
    'output.color requires color; received a destination for a disabled stage'
  );

  validateRequirement(
    id,
    studyAreaDestinations === undefined || source.kind === 'points',
    'output.studyArea requires source.kind points; received a destination for a disabled stage'
  );
  validateRequirement(
    id,
    status.pointsOutsideStudyArea === undefined || source.kind === 'points',
    'output.status.pointsOutsideStudyArea requires source.kind points; received a destination for a disabled stage'
  );
  validateRequirement(
    id,
    status.weightsInvalidCount === undefined ||
      (source.kind === 'points' && Boolean(source.distanceBand)),
    'output.status.weightsInvalidCount requires a points source with distanceBand; received a destination for a disabled stage'
  );
  const capturedPermutation = captureConstructionFields(permutationDestinations ?? {}, [
    'status',
    'exceedances',
    'pseudoPValues',
    'significant',
    'observed'
  ]);
  const {status: permutationStatus, ...permutationRows} = capturedPermutation;
  const {complete, ineligibleCount, ...permutationCauses} = captureConstructionFields(
    permutationStatus ?? {},
    [
      'overflow',
      'weightsOverflow',
      'candidateOverflow',
      'invalidInput',
      'invalidCount',
      'complete',
      'ineligibleCount'
    ]
  );
  const scratch = props.scratch ?? {};
  const pointScratch = captureConstructionFields(
    source.kind === 'points' || complete || ineligibleCount ? scratch : {},
    ['centers', 'values', 'mask', 'pointKeys', 'table', 'pointTable']
  );
  const studyProvided = snapshotHotSpotCellTable(pointScratch.table);
  const pointProvided = snapshotHotSpotCellTable(pointScratch.pointTable);
  const weightDestinations = scratch.weights;
  const scratchWeights = captureConstructionFields(weightDestinations ?? {}, [
    'offsets',
    'neighbors',
    'weights',
    'distances'
  ]);
  if (complete || ineligibleCount) {
    const scratchWeightsStatus = weightDestinations?.status;
    validateGraphOutputsDisjointFromInputs(
      id,
      {
        'output.permutation.status.complete': complete,
        'output.permutation.status.ineligibleCount': ineligibleCount
      },
      [
        ...Object.values(analytic),
        ...Object.values(status),
        ...Object.values(studyAreaStatus),
        ...Object.values(providedColor),
        color?.palette,
        color?.classBreaksParameters,
        color?.colorScaleParameters,
        ...Object.values(permutationRows),
        ...Object.values(permutationCauses),
        source.values,
        source.mask,
        ...(source.kind === 'points'
          ? [
              source.positions,
              source.studyArea.positions,
              source.studyArea.featureOffsets,
              source.studyArea.polygonOffsets,
              source.studyArea.ringOffsets,
              source.studyArea.sourceIds,
              source.distanceBand?.neighborSearchParameters,
              props.prepare ? props.preparationParameters : undefined
            ]
          : []),
        pointScratch.centers,
        pointScratch.values,
        pointScratch.mask,
        pointScratch.pointKeys,
        studyProvided.cells,
        studyProvided.rowCount,
        studyProvided.sum,
        ...Object.values(studyProvided.status ?? {}),
        pointProvided.cells,
        pointProvided.rowCount,
        pointProvided.sum,
        ...Object.values(pointProvided.status ?? {}),
        ...Object.values(scratchWeights),
        ...Object.values(scratchWeightsStatus ? snapshotWeightsStatus(scratchWeightsStatus) : {})
      ]
    );
  }
  const minimumNeighbors = props.minimumNeighbors ?? GPU_HOT_SPOT_DEFAULT_MINIMUM_NEIGHBORS;
  assertRecipe(
    ID,
    Number.isInteger(minimumNeighbors) && minimumNeighbors >= 0,
    'minimumNeighbors must be a non-negative integer'
  );
  const multipleTesting = props.multipleTesting ?? GPU_HOT_SPOT_DEFAULT_MULTIPLE_TESTING;
  assertRecipe(
    ID,
    props.parameters.length >= GPU_SPATIAL_AUTOCORRELATION_PARAMETER_LENGTH,
    `parameters needs ${GPU_SPATIAL_AUTOCORRELATION_PARAMETER_LENGTH} values`
  );
  assertRecipe(
    ID,
    !permutation || permutation.parameters.length >= GPU_PERMUTATION_PARAMETER_LENGTH,
    `permutation.parameters needs ${GPU_PERMUTATION_PARAMETER_LENGTH} values`
  );
  // The permutation test has a fixed focal weight (1 for 'localGStar', none for 'localG'), so it
  // confirms the mapped statistic only when `selfWeight` is that weight.
  const selfWeight = props.selfWeight ?? 1;
  const permutationStatistic: GPULocalPermutationStatistic =
    permutation?.statistic ?? (selfWeight === 0 ? 'localG' : 'localGStar');
  assertRecipe(
    ID,
    !permutation ||
      ((permutationStatistic !== 'localGStar' || selfWeight === 1) &&
        (permutationStatistic !== 'localG' || selfWeight === 0)),
    `permutation statistic '${permutationStatistic}' needs selfWeight ${permutationStatistic === 'localG' ? 0 : 1}, not ${selfWeight}: the permutation test cannot reproduce another focal weight`
  );
  const parameters = props.parameters.importToGraph(graph, `${id}-parameters`);
  let rowCount: number;
  let values: GraphDataView<'float32'>;
  let mask: GraphDataView<'uint32'> | undefined;
  let table: GPUCellTable | undefined;
  let centers: GraphDataView<'float32x2'> | undefined;
  let weights: GPUSpatialWeights;
  let pointsOutsideStudyArea: GraphDataView<'uint32'> | undefined;
  let weightsInvalidCount: GraphDataView<'uint32'> | undefined;
  const stages: {stage: string; status: Record<string, GraphDataView<'uint32'>>}[] = [];
  const weightsOverflow = getOrCreateView(
    graph,
    `${id}-weights-overflow`,
    'uint32',
    1,
    status.weightsOverflow
  );
  const weightsRequiredCount = getOrCreateView(
    graph,
    `${id}-weights-required-count`,
    'uint32',
    1,
    status.weightsRequiredCount
  );
  const weightsStatus = {overflow: weightsOverflow, requiredCount: weightsRequiredCount};

  if (source.kind === 'points') {
    rowCount = source.cellCapacity;
    assertRecipe(ID, Number.isInteger(rowCount) && rowCount >= 1, 'cellCapacity must be positive');
    const analyze = props.analyze ?? 'density';
    assertRecipe(
      ID,
      analyze === 'density' || analyze === 'count',
      "analyze must be 'density' or 'count'"
    );
    assertRecipe(
      ID,
      !(analyze === 'count' && source.family === 'quadbin'),
      "analyze 'count' is not allowed for quadbin: Web Mercator cells vary in area with latitude, use 'density'"
    );
    const {distanceBand} = source;
    if (distanceBand) {
      assertRecipe(
        ID,
        source.neighborRings === undefined && source.neighborCapacity === undefined,
        'distanceBand is exclusive with neighborRings and neighborCapacity'
      );
      // Cell centers are degrees: only a great-circle band in ground units is meaningful.
      resolveGPUSpatialContext(
        `${ID} distanceBand`,
        distanceBand.spatialContext,
        DISTANCE_BAND_SPATIAL_CONTEXT_SUPPORT
      );
    }
    const rings = source.neighborRings ?? (source.family === 'h3' ? 2 : 1);
    const neighborsPerDisk = getDiskNeighborCount(source.family, rings);
    assertRecipe(
      ID,
      Number.isInteger(rings) && rings >= 1,
      'neighborRings must be an integer >= 1'
    );
    assertRecipe(
      ID,
      Boolean(distanceBand) || minimumNeighbors <= neighborsPerDisk,
      `minimumNeighbors ${minimumNeighbors} exceeds the ${neighborsPerDisk} neighbors of a ${source.family} disk with neighborRings ${rings}; raise neighborRings or lower minimumNeighbors`
    );
    const neighborCapacity =
      distanceBand?.neighborCapacity ?? source.neighborCapacity ?? rowCount * neighborsPerDisk;
    const pointCapacity = source.pointCellCapacity ?? rowCount;
    const coverCapacity = source.studyArea.coverCapacity ?? rowCount;

    // Study area: cover cells, then dedupe and sort them with a cell aggregation on the keys.
    const cover = {
      featureIds: createTransientView(graph, `${id}-cover-features`, 'uint32', coverCapacity),
      cells: createTransientView(graph, `${id}-cover-cells`, 'uint32x2', coverCapacity),
      status: {
        count: createTransientView(graph, `${id}-cover-count`, 'uint32', 1),
        requiredCount: getOrCreateView(
          graph,
          `${id}-cover-required-count`,
          'uint32',
          1,
          studyAreaStatus.requiredCount
        ),
        overflow: createTransientView(graph, `${id}-cover-overflow`, 'uint32', 1),
        candidateOverflow: createTransientView(
          graph,
          `${id}-cover-candidate-overflow`,
          'uint32',
          1
        ),
        invalidCount: getOrCreateView(
          graph,
          `${id}-study-invalid-count`,
          'uint32',
          1,
          studyAreaStatus.invalidCount
        ),
        uncertainCount: getOrCreateView(
          graph,
          `${id}-study-uncertain-count`,
          'uint32',
          1,
          studyAreaStatus.uncertainCount
        )
      }
    };
    let studyArea = source.studyArea;
    const primaryContext = resolveGPUSpatialContext(id, spatialContext, {
      coordinateSpaces: ['longitude-latitude'],
      metrics: ['none', 'great-circle']
    });
    if (!props.prepare) {
      resolveGPUSecondarySpatialContext(
        id,
        'studyArea',
        source.studyAreaSpatialContext,
        primaryContext,
        GPU_LINEAR_EDGE_MODELS
      );
    }
    let coverContext = getPointInPolygonContainmentContext(primaryContext);
    if (props.prepare) {
      const prepared = {
        positions: getOrCreateView(
          graph,
          `${id}-prepare-positions`,
          'float32x2',
          props.preparedPositionCapacity!
        ),
        featureOffsets: getOrCreateView(
          graph,
          `${id}-prepare-features`,
          'uint32',
          studyArea.featureOffsets.length
        ),
        polygonOffsets: getOrCreateView(
          graph,
          `${id}-prepare-polygons`,
          'uint32',
          2 * studyArea.polygonOffsets.length - 1
        ),
        ringOffsets: getOrCreateView(
          graph,
          `${id}-prepare-rings`,
          'uint32',
          2 * studyArea.ringOffsets.length - 1
        ),
        status: {
          overflow: getOrCreateView(graph, `${id}-prepare-overflow`, 'uint32', 1),
          requiredCount: getOrCreateView(graph, `${id}-prepare-required-count`, 'uint32', 1),
          invalidCount: getOrCreateView(graph, `${id}-prepare-invalid-count`, 'uint32', 1),
          approximation: getOrCreateView(graph, `${id}-prepare-approximation`, 'uint32', 1)
        }
      };
      const preparation = builder.add(
        new GPULonLatPolygonPreparation({
          ...studyArea,
          id: `${id}-prepare`,
          spatialContext: source.studyAreaSpatialContext ?? coverContext,
          parameters: props.preparationParameters!,
          output: prepared
        })
      );
      if (source.studyAreaSpatialContext !== undefined) {
        resolveGPUSecondarySpatialContext(
          id,
          'studyArea',
          preparation.spatialContext,
          {...primaryContext, edgeModel: 'linear'},
          GPU_LINEAR_EDGE_MODELS
        );
      }
      studyArea = {...studyArea, ...prepared};
      coverContext = getPointInPolygonContainmentContext(preparation.spatialContext);
      stages.push({stage: 'study-area-preparation', status: preparation.props.output.status});
    }
    builder.add(
      new GPUCellCover({
        id: `${id}-cover`,
        family: source.family,
        resolution: source.resolution,
        containment: 'center',
        spatialContext: coverContext,
        positions: studyArea.positions,
        featureOffsets: studyArea.featureOffsets,
        polygonOffsets: studyArea.polygonOffsets,
        ringOffsets: studyArea.ringOffsets,
        candidateCapacity: source.studyArea.candidateCapacity,
        output: cover
      })
    );
    // Rows past the cover count are unwritten; mask them out of the aggregation.
    const coverMask = createTransientView(graph, `${id}-cover-mask`, 'uint32', coverCapacity);
    builder.addGlue(
      'cover-mask',
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-cover-mask`,
        operation: ID,
        variant: 'cover-mask',
        bindings: [
          {name: 'coverCount', view: cover.status.count, type: 'u32', access: 'read'},
          {name: 'coverMask', view: coverMask, type: 'u32', access: 'read_write'}
        ],
        invocationCount: coverCapacity,
        body: 'coverMask[coverMaskOffset + index] = select(0u, 1u, index < coverCount[coverCountOffset]);'
      })
    );
    const studyTable: GPUCellTable = {
      cells: getOrCreateView(graph, `${id}-cells`, 'uint32x2', rowCount, studyProvided.cells),
      rowCount: getOrCreateView(
        graph,
        `${id}-study-counts`,
        'uint32',
        rowCount,
        studyProvided.rowCount
      ),
      status: {
        count: getOrCreateView(graph, `${id}-count`, 'uint32', 1, studyProvided.status?.count),
        ...(studyProvided.status?.candidateOverflow
          ? {
              candidateOverflow: createTransientView(
                graph,
                `${id}-study-candidate-overflow`,
                'uint32',
                1
              )
            }
          : {}),
        overflow: getOrCreateView(
          graph,
          `${id}-table-overflow`,
          'uint32',
          1,
          studyProvided.status?.overflow
        ),
        requiredCount: getOrCreateView(
          graph,
          `${id}-study-required-count`,
          'uint32',
          1,
          studyProvided.status?.requiredCount
        )
      }
    };
    builder.add(
      new GPUCellAggregation({
        id: `${id}-study-cells`,
        family: source.family,
        resolution: source.resolution,
        cells: cover.cells,
        mask: coverMask,
        output: studyTable
      })
    );

    // Points: aggregate onto the sorted point table.
    const pointTable: GPUCellTable = {
      cells: getOrCreateView(
        graph,
        `${id}-point-cells`,
        'uint32x2',
        pointCapacity,
        pointProvided.cells
      ),
      rowCount: getOrCreateView(
        graph,
        `${id}-point-counts`,
        'uint32',
        pointCapacity,
        pointProvided.rowCount
      ),
      sum: source.values
        ? getOrCreateView(
            graph,
            `${id}-point-sum-values`,
            'float32',
            pointCapacity,
            pointProvided.sum
          )
        : undefined,
      status: {
        ...(source.values || pointProvided.status?.sumOverflow
          ? {
              sumOverflow: getOrCreateView(
                graph,
                `${id}-point-sum-overflow`,
                'uint32',
                1,
                pointProvided.status?.sumOverflow
              )
            }
          : {}),
        count: getOrCreateView(
          graph,
          `${id}-point-count`,
          'uint32',
          1,
          pointProvided.status?.count
        ),
        overflow: getOrCreateView(
          graph,
          `${id}-point-overflow`,
          'uint32',
          1,
          pointProvided.status?.overflow
        ),
        ...(pointProvided.status?.candidateOverflow
          ? {candidateOverflow: pointProvided.status.candidateOverflow}
          : {}),
        requiredCount: getOrCreateView(
          graph,
          `${id}-point-required-count`,
          'uint32',
          1,
          pointProvided.status?.requiredCount
        )
      }
    };
    if (source.family === 'quadbin') {
      builder.add(
        new GPUCellAggregation({
          id: `${id}-aggregate`,
          family: 'quadbin',
          resolution: source.resolution,
          positions: source.positions,
          values: source.values,
          mask: source.mask,
          output: pointTable
        })
      );
    } else {
      const keys = getOrCreateView(
        graph,
        `${id}-point-keys`,
        'uint32x2',
        source.positions.length,
        pointScratch.pointKeys
      );
      builder.add(
        new GPUPointToCell({
          id: `${id}-point-to-cell`,
          family: source.family,
          resolution: source.resolution,
          positions: source.positions,
          mask: source.mask,
          output: {cells: keys}
        })
      );
      builder.add(
        new GPUCellAggregation({
          id: `${id}-aggregate`,
          family: source.family,
          resolution: source.resolution,
          cells: keys,
          values: source.values,
          mask: source.mask,
          output: pointTable
        })
      );
    }

    // Join: every study row looks up its key in the point table; absent means 0.
    const joinedCounts = createTransientView(graph, `${id}-joined-counts`, 'uint32', rowCount);
    const joinedSums = source.values
      ? createTransientView(graph, `${id}-joined-sums`, 'float32', rowCount)
      : undefined;
    builder.addGlue(
      'join',
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-join`,
        operation: ID,
        variant: 'join',
        bindings: [
          {name: 'studyCells', view: studyTable.cells, type: 'u32', access: 'read'},
          {name: 'pointCells', view: pointTable.cells, type: 'u32', access: 'read'},
          {name: 'pointCounts', view: pointTable.rowCount, type: 'u32', access: 'read'},
          ...(pointTable.sum
            ? [
                {
                  name: 'pointSums',
                  view: pointTable.sum,
                  type: 'f32',
                  access: 'read'
                } as const
              ]
            : []),
          ...(pointTable.sum && pointTable.status.sumOverflow
            ? [
                {
                  name: 'sumOverflow',
                  view: pointTable.status.sumOverflow,
                  type: 'u32',
                  access: 'read'
                } as const
              ]
            : []),
          {name: 'pointCount', view: pointTable.status.count, type: 'u32', access: 'read'},
          {name: 'joinedCounts', view: joinedCounts, type: 'u32', access: 'read_write'},
          ...(joinedSums
            ? [{name: 'joinedSums', view: joinedSums, type: 'f32', access: 'read_write'} as const]
            : [])
        ],
        invocationCount: rowCount,
        declarations: `${GET_QUIET_NAN_SEEDED_WGSL}\n${getCellKeySearchWGSL(
          'findPointCell',
          'pointCells',
          'pointCount[pointCountOffset]'
        )}`,
        body: `let key = vec2u(studyCells[studyCellsOffset + 2u * index + 1u], studyCells[studyCellsOffset + 2u * index]);
  let row = findPointCell(key);
  let found = row != 0xffffffffu;
  let safeRow = select(0u, row, found);
  joinedCounts[joinedCountsOffset + index] = select(0u, pointCounts[pointCountsOffset + safeRow], found);
  ${joinedSums ? 'joinedSums[joinedSumsOffset + index] = select(select(0.0, pointSums[pointSumsOffset + safeRow], found), getQuietNaN(index), found && pointCounts[pointCountsOffset + safeRow] > 0u && sumOverflow[sumOverflowOffset] != 0u);' : ''}`
      })
    );

    // Points whose cell is not a study cell.
    pointsOutsideStudyArea = getOrCreateView(
      graph,
      `${id}-points-outside`,
      'uint32',
      1,
      status.pointsOutsideStudyArea
    );
    builder.addGlue(
      'points-outside-clear',
      createFillNode<Parameters>(graph, {
        id: `${id}-points-outside-clear`,
        operation: ID,
        view: pointsOutsideStudyArea,
        type: 'u32',
        value: '0u'
      })
    );
    builder.addGlue(
      'points-outside-count',
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-points-outside-count`,
        operation: ID,
        variant: 'outside',
        bindings: [
          {name: 'pointCells', view: pointTable.cells, type: 'u32', access: 'read'},
          {name: 'pointCounts', view: pointTable.rowCount, type: 'u32', access: 'read'},
          {name: 'pointCount', view: pointTable.status.count, type: 'u32', access: 'read'},
          {name: 'studyCells', view: studyTable.cells, type: 'u32', access: 'read'},
          {name: 'studyCount', view: studyTable.status.count, type: 'u32', access: 'read'},
          {name: 'outside', view: pointsOutsideStudyArea, type: 'atomic<u32>', access: 'read_write'}
        ],
        invocationCount: pointCapacity,
        declarations: getCellKeySearchWGSL(
          'findStudyCell',
          'studyCells',
          'studyCount[studyCountOffset]'
        ),
        body: `if (index >= pointCount[pointCountOffset]) {
    return;
  }
  let key = vec2u(pointCells[pointCellsOffset + 2u * index + 1u], pointCells[pointCellsOffset + 2u * index]);
  if (findStudyCell(key) == 0xffffffffu) {
    atomicAdd(&outside[outsideOffset], pointCounts[pointCountsOffset + index]);
  }`
      })
    );

    centers = getOrCreateView(graph, `${id}-centers`, 'float32x2', rowCount, pointScratch.centers);
    builder.add(
      new GPUCellGeometry({
        id: `${id}-geometry`,
        family: source.family,
        cells: studyTable.cells,
        output: {centers}
      })
    );

    // Analysis values: count or sum, divided by the cell area for density; mask = study rows.
    values = getOrCreateView(graph, `${id}-values`, 'float32', rowCount, pointScratch.values);
    mask = getOrCreateView(graph, `${id}-mask`, 'uint32', rowCount, pointScratch.mask);
    let areas: GraphDataView<'float32'> | undefined;
    if (analyze === 'density' && source.family === 'h3') {
      areas = createTransientView(graph, `${id}-areas`, 'float32', rowCount);
      builder.add(
        new GPUCellMeasures({
          id: `${id}-measures`,
          family: 'h3',
          cells: studyTable.cells,
          units: 'kilometers',
          output: {areas}
        })
      );
    }
    const quadbinDensity = analyze === 'density' && source.family === 'quadbin';
    const areaWGSL = quadbinDensity
      ? 'getQuadbinAreaKilometers(key)'
      : areas
        ? 'areas[areasOffset + index]'
        : '1.0';
    builder.addGlue(
      'analysis-values',
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-analysis-values`,
        operation: ID,
        variant: 'analysis-values',
        bindings: [
          {name: 'joinedCounts', view: joinedCounts, type: 'u32', access: 'read'},
          ...(joinedSums
            ? [{name: 'joinedSums', view: joinedSums, type: 'f32', access: 'read'} as const]
            : []),
          ...(quadbinDensity
            ? [{name: 'studyCells', view: studyTable.cells, type: 'u32', access: 'read'} as const]
            : []),
          ...(areas ? [{name: 'areas', view: areas, type: 'f32', access: 'read'} as const] : []),
          {name: 'studyCount', view: studyTable.status.count, type: 'u32', access: 'read'},
          {name: 'analysisValues', view: values, type: 'f32', access: 'read_write'},
          {name: 'analysisMask', view: mask, type: 'u32', access: 'read_write'}
        ],
        invocationCount: rowCount,
        declarations: `${CELL_KEY_WGSL}
${GET_QUIET_NAN_SEEDED_WGSL}
${quadbinDensity ? getQuadbinAreaWGSL() : ''}`,
        body: `${quadbinDensity ? 'let key = vec2u(studyCells[studyCellsOffset + 2u * index + 1u], studyCells[studyCellsOffset + 2u * index]);' : ''}
  let area = ${areaWGSL};
  let rowIsStudy = index < studyCount[studyCountOffset];
  let valid = rowIsStudy && area > 0.0;
  let raw = ${joinedSums ? 'joinedSums[joinedSumsOffset + index]' : 'f32(joinedCounts[joinedCountsOffset + index])'};
  analysisMask[analysisMaskOffset + index] = select(0u, 1u, valid);
  analysisValues[analysisValuesOffset + index] = select(getQuietNaN(index), ${analyze === 'density' ? 'raw / area' : 'raw'}, valid);`
      })
    );

    // Topological CSR over the study cells.
    const diskWeights: GPUSpatialWeightsOutput = createTransientSpatialWeights(
      graph,
      `${id}-weights`,
      rowCount,
      neighborCapacity,
      {...scratchWeights, status: weightsStatus}
    );
    weights = diskWeights;
    if (distanceBand) {
      weightsInvalidCount = getOrCreateView(
        graph,
        `${id}-weights-invalid-count`,
        'uint32',
        1,
        status.weightsInvalidCount
      );
      const search = new GPUNeighborSearch({
        id: `${id}-neighbors`,
        mode: 'radius',
        positions: centers,
        mask,
        spatialContext: distanceBand.spatialContext,
        parameters: distanceBand.neighborSearchParameters,
        gridSize: distanceBand.gridSize,
        output: {
          ...diskWeights,
          status: {...weightsStatus, invalidCount: weightsInvalidCount}
        },
        rowStandardize: distanceBand.rowStandardize ?? false,
        // The band documents binary weights (`weightType: 'binary'`).
        weightTransform: distanceBand.rowStandardize ? 'row' : 'binary'
      });
      builder.add(search);
      // Downstream consumers read the described weights, so information and status flow.
      weights = search.outputWeights;
    } else {
      addCellDiskWeightsNodes(graph, builder, `${id}-neighbors`, {
        family: source.family,
        cells: studyTable.cells,
        count: studyTable.status.count,
        mask,
        rings,
        weights: diskWeights,
        overflow: weightsOverflow,
        requiredCount: weightsRequiredCount
      });
      weights = {
        ...diskWeights,
        information: {
          rowCount,
          transform: 'binary',
          symmetric: true,
          provenance: {source: 'GPUCellTopology', criterion: 'disk', order: rings}
        }
      };
    }

    const joinedCandidateOverflow = getOrCreateView(
      graph,
      `${id}-joined-candidate-overflow`,
      'uint32',
      1,
      studyProvided.status?.candidateOverflow
    );
    const joinedLossSources = [
      pointTable.status.overflow!,
      pointTable.status.candidateOverflow,
      studyTable.status.candidateOverflow,
      cover.status.overflow,
      cover.status.candidateOverflow
    ].filter((view): view is GraphDataView<'uint32'> => Boolean(view));
    builder.addGlue(
      'joined-loss',
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-joined-loss`,
        operation: ID,
        invocationCount: 1,
        bindings: [
          ...joinedLossSources.map(
            (view, index) => ({name: `loss${index}`, view, type: 'u32', access: 'read'}) as const
          ),
          {
            name: 'candidateOverflow',
            view: joinedCandidateOverflow,
            type: 'u32',
            access: 'read_write'
          }
        ],
        body: `candidateOverflow[candidateOverflowOffset] = select(0u, 1u, ${joinedLossSources.map((_, index) => `loss${index}[loss${index}Offset] != 0u`).join(' || ')});`
      })
    );

    table = {
      cells: studyTable.cells,
      rowCount: joinedCounts,
      sum: joinedSums,
      status: {
        ...studyTable.status,
        candidateOverflow: joinedCandidateOverflow,
        ...(pointTable.status.sumOverflow ? {sumOverflow: pointTable.status.sumOverflow} : {})
      }
    };
    stages.push(
      {
        stage: 'study-area',
        status: cover.status
      },
      {
        stage: 'study-table',
        status: studyTable.status as Required<typeof studyTable.status>
      },
      {
        stage: 'point-aggregation',
        status: pointTable.status as Required<typeof pointTable.status>
      }
    );
  } else {
    rowCount = source.width * source.height;
    values = source.values;
    mask = source.mask;
    const latticeWeights = createTransientSpatialWeights(
      graph,
      `${id}-weights`,
      rowCount,
      source.neighborCapacity,
      {...scratchWeights, status: weightsStatus}
    );
    const lattice = new GPULatticeWeights({
      id: `${id}-lattice`,
      width: source.width,
      height: source.height,
      criterion: source.criterion ?? 'queen',
      radius: source.radius,
      mask,
      output: latticeWeights
    });
    builder.add(lattice);
    weights = lattice.outputWeights;
  }
  stages.push({
    stage: 'weights',
    status: {
      overflow: weightsOverflow,
      requiredCount: weightsRequiredCount,
      ...(weightsInvalidCount ? {invalidCount: weightsInvalidCount} : {})
    }
  });

  // Public study occupancy remains stable; loss excludes every row from all dependent inference,
  // even with fixed moments or finite zero-valued study cells.
  let inferenceMask = mask;
  if (table) {
    inferenceMask = createTransientView(graph, `${id}-inference-mask`, 'uint32', rowCount);
    builder.addGlue(
      'inference-mask',
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-inference-mask`,
        operation: ID,
        invocationCount: rowCount,
        bindings: [
          {name: 'studyMask', view: mask!, type: 'u32', access: 'read'},
          {name: 'destinationOverflow', view: table.status.overflow!, type: 'u32', access: 'read'},
          {
            name: 'candidateOverflow',
            view: table.status.candidateOverflow!,
            type: 'u32',
            access: 'read'
          },
          ...(table.status.sumOverflow
            ? [
                {
                  name: 'sumOverflow',
                  view: table.status.sumOverflow,
                  type: 'u32',
                  access: 'read'
                } as const
              ]
            : []),
          {name: 'inferenceMask', view: inferenceMask, type: 'u32', access: 'read_write'}
        ],
        body: `let complete = destinationOverflow[destinationOverflowOffset] == 0u && candidateOverflow[candidateOverflowOffset] == 0u${table.status.sumOverflow ? ' && sumOverflow[sumOverflowOffset] == 0u' : ''};
  inferenceMask[inferenceMaskOffset + index] = select(0u, studyMask[studyMaskOffset + index], complete);`
      })
    );
  }

  const zScores = getOrCreateView(graph, `${id}-z-scores`, 'float32', rowCount, analytic.zScores);
  const bins = getOrCreateView(graph, `${id}-bins`, 'sint32', rowCount, analytic.bins);
  const pValues = getOrCreateView(graph, `${id}-p-values`, 'float32', rowCount, analytic.pValues);
  const neighborCounts = getOrCreateView(
    graph,
    `${id}-neighbor-counts`,
    'uint32',
    rowCount,
    analytic.neighborCounts
  );
  const globalStatistics = getOrCreateView(
    graph,
    `${id}-global-statistics`,
    'float32',
    GPU_SPATIAL_AUTOCORRELATION_STATISTICS_LENGTH,
    analytic.globalStatistics
  );
  const hotSpots = builder.add(
    new GPUHotSpotAnalysis({
      id: `${id}-gi-star`,
      weights,
      selfWeight: props.selfWeight,
      values,
      mask: inferenceMask,
      parameters,
      multipleTesting,
      minimumNeighbors: Math.max(1, minimumNeighbors),
      output: {zScores, bins, pValues, neighborCounts, globalStatistics}
    })
  );

  // `GPUHotSpotAnalysis` writes NaN for rows below `minimumNeighbors`; tally included rows with
  // an undefined z-score for the status.
  const invalidCount = getOrCreateView(
    graph,
    `${id}-invalid-count`,
    'uint32',
    1,
    status.invalidCount
  );
  builder.addGlue(
    'invalid-clear',
    createFillNode<Parameters>(graph, {
      id: `${id}-invalid-clear`,
      operation: ID,
      view: invalidCount,
      type: 'u32',
      value: '0u'
    })
  );
  const tallyBindings: WGSLKernelBinding[] = [
    {name: 'analysisValues', view: values, type: 'f32', access: 'read'},
    ...(mask ? [{name: 'analysisMask', view: mask, type: 'u32', access: 'read'} as const] : []),
    {name: 'zScores', view: zScores, type: 'f32', access: 'read'},
    {name: 'invalid', view: invalidCount, type: 'atomic<u32>', access: 'read_write'}
  ];
  builder.addGlue(
    'invalid-tally',
    createWGSLKernelNode<Parameters>(graph, {
      id: `${id}-invalid-tally`,
      operation: ID,
      variant: 'invalid-tally',
      bindings: tallyBindings,
      invocationCount: rowCount,
      declarations: IS_FINITE_VALUE_WGSL,
      body: `let included = ${mask ? 'analysisMask[analysisMaskOffset + index] != 0u && ' : ''}isFiniteValue(analysisValues[analysisValuesOffset + index]);
  if (included && !isFiniteValue(zScores[zScoresOffset + index])) {
    atomicAdd(&invalid[invalidOffset], 1u);
  }`
    })
  );
  stages.push({stage: 'minimum-neighbors', status: {invalidCount}});

  const result: GPUHotSpotAnalysisRecipeResult = {
    contributors: builder.contributors,
    rowCount,
    table,
    centers,
    values,
    mask,
    weights,
    zScores,
    bins,
    pValues,
    neighborCounts,
    globalStatistics,
    // Filled by `writeSettings` below, before the result is returned.
    inference: undefined as unknown as GPUInferenceMetadata,
    setSettings: settings => writeSettings(settings),
    outputs: {zScores, bins, pValues, neighborCounts, globalStatistics},
    intermediates: {table, centers, values, mask, weights},
    status: {
      weightsOverflow,
      weightsRequiredCount,
      ...(weightsInvalidCount ? {weightsInvalidCount} : {}),
      invalidCount,
      ...(pointsOutsideStudyArea ? {pointsOutsideStudyArea} : {}),
      stages
    }
  };

  let permutationTest: GPULocalPermutationTest | undefined;
  if (permutation) {
    const provided = permutationRows;
    const permutationOutputs = {
      exceedances: getOrCreateView(
        graph,
        `${id}-exceedances`,
        'uint32',
        rowCount,
        provided.exceedances
      ),
      pseudoPValues: getOrCreateView(
        graph,
        `${id}-pseudo-p-values`,
        'float32',
        rowCount,
        provided.pseudoPValues
      ),
      significant: getOrCreateView(
        graph,
        `${id}-significant`,
        'uint32',
        rowCount,
        provided.significant
      ),
      ...(provided.observed ? {observed: provided.observed} : {}),
      status: {
        overflow: getOrCreateView(
          graph,
          `${id}-permutation-overflow`,
          'uint32',
          1,
          permutationCauses.overflow
        ),
        weightsOverflow: getOrCreateView(
          graph,
          `${id}-permutation-weights-overflow`,
          'uint32',
          1,
          permutationCauses.weightsOverflow
        ),
        candidateOverflow: getOrCreateView(
          graph,
          `${id}-permutation-candidate-overflow`,
          'uint32',
          1,
          permutationCauses.candidateOverflow
        ),
        invalidInput: getOrCreateView(
          graph,
          `${id}-permutation-invalid-input`,
          'uint32',
          1,
          permutationCauses.invalidInput
        ),
        invalidCount: getOrCreateView(
          graph,
          `${id}-permutation-invalid-count`,
          'uint32',
          1,
          permutationCauses.invalidCount
        ),
        ...(complete ? {complete} : {}),
        ...(ineligibleCount ? {ineligibleCount} : {})
      }
    };
    const permutationAlternative = permutation.alternative ?? GPU_DEFAULT_INFERENCE_ALTERNATIVE;
    permutationTest = builder.add(
      new GPULocalPermutationTest({
        id: `${id}-permutation`,
        weights,
        values,
        mask: inferenceMask,
        statistic: permutationStatistic,
        alternative: permutationAlternative,
        parameters: permutation.parameters.importToGraph(graph, `${id}-permutation-parameters`),
        maximumPermutations: permutation.maximumPermutations,
        maximumNeighbors: permutation.maximumNeighbors,
        multipleTesting: permutation.multipleTesting,
        output: {
          exceedances: permutationOutputs.exceedances,
          pseudoPValues: permutationOutputs.pseudoPValues,
          significant: permutationOutputs.significant,
          observed: permutationOutputs.observed,
          status: permutationOutputs.status
        }
      })
    );
    result.permutation = permutationOutputs;
    result.outputs['permutation'] = permutationOutputs;
    result.status.stages = [
      ...result.status.stages,
      {stage: 'permutation', status: permutationOutputs.status}
    ];
  }

  // One source of truth (rule 19): the recipe packs `settings` itself and derives the metadata of
  // both inferences from the same object; every view is validated before either is written.
  function writeSettings(settings: GPUHotSpotAnalysisRecipeSettings): void {
    const {seed, permutationCount, ...autocorrelation} = settings;
    const values = getGPUSpatialAutocorrelationParameterValues(autocorrelation);
    const inference = hotSpots.getInferenceMetadata(autocorrelation);
    let permutationValues: Uint32Array | undefined;
    let permutationInference: GPUInferenceMetadata | undefined;
    if (permutationTest && permutation) {
      const permutationSettings = {
        seed: seed ?? 0,
        permutationCount: permutationCount ?? permutation.maximumPermutations,
        significanceLevel: autocorrelation.significanceLevel
      };
      permutationValues = permutationTest.getParameterValues(permutationSettings);
      const plan = permutationTest.getInferenceMetadata(permutationSettings);
      permutationInference = {...plan, permutationCount: plan.requestedPermutationCount};
    }
    writeRecipeParameters(graph, props.parameters, values);
    if (permutationValues) {
      writeRecipeParameters(graph, permutation!.parameters, permutationValues);
    }
    result.inference = inference;
    if (permutationInference) {
      result.permutationInference = permutationInference;
    }
  }
  writeSettings(props.settings ?? {});

  if (color) {
    const provided = providedColor;
    const colorOutputs = {
      breaks: getOrCreateView(
        graph,
        `${id}-breaks`,
        'float32',
        color.maximumClassCount + 1,
        provided.breaks
      ),
      classCount: getOrCreateView(graph, `${id}-class-count`, 'uint32', 1, provided.classCount),
      colors: getOrCreateView(graph, `${id}-colors`, 'uint32', rowCount, provided.colors),
      classIndices: getOrCreateView(
        graph,
        `${id}-class-indices`,
        'uint32',
        rowCount,
        provided.classIndices
      )
    };
    builder.add(
      new GPUClassBreaks({
        id: `${id}-class-breaks`,
        values: zScores,
        mask,
        parameters: color.classBreaksParameters,
        maximumClassCount: color.maximumClassCount,
        methods: color.methods,
        output: {breaks: colorOutputs.breaks, classCount: colorOutputs.classCount}
      })
    );
    const colorProps: GPUColorScaleProps = {
      id: `${id}-color-scale`,
      values: zScores,
      mask,
      domain: colorOutputs.breaks,
      classCount: colorOutputs.classCount,
      palette: color.palette,
      parameters: color.colorScaleParameters,
      maximumDomainCount: color.maximumClassCount + 1,
      maximumPaletteCount: color.maximumPaletteCount,
      output: {colors: colorOutputs.colors, classIndices: colorOutputs.classIndices}
    };
    builder.add(new GPUColorScale(colorProps));
    result.color = colorOutputs;
    result.outputs['color'] = colorOutputs;
  }
  return result;
}
