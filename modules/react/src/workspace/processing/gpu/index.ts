// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ToolImplementation} from '../types';
import {lazyEngine} from './lazy-engine';
import {supportsBufferSelection} from './buffer-admission';
import {supportsSimplifySelection} from './gv-2-simplify-plan';
import centers from './centers';
import centroid from './centroid';
import clusterFootprints from './cluster-footprints';
import contiguityLag from './contiguity-lag';
import correlogram from './correlogram';
import countWithinDistance from './count-within-distance';
import dbscan from './dbscan';
import emergingHotSpots from './emerging-hot-spots';
import excessRisk from './excess-risk';
import hotSpotMap from './hot-spot-map';
import interiorPoint from './interior-point';
import measure from './measure';
import networkBands from './network-bands';
import networkCatchment from './network-catchment';
import networkDisruption from './network-disruption';
import networkJunctions from './network-junctions';
import networkNearest from './network-nearest';
import networkRoute from './network-route';
import periodComparison from './period-comparison';
import rasterFill from './raster-fill';
import rasterFocal from './raster-focal';
import rateSmoothing from './rate-smoothing';

export const gpuEngines: Record<string, ToolImplementation | undefined> = {
  boundaries: lazyEngine(() => import('./boundaries'), {contributors: ['GPUOffsetExpansion']}),
  buffer: lazyEngine(() => import('./buffer'), {
    contributors: ['GPUPointBuffer', 'GPUBufferSurface'],
    difference:
      'Point rings use spherical distances in float32. Line and polygon buffers use a local meter projection with boundaries snapped to a fine grid, so near-edge containment can differ from CPU.',
    supports: supportsBufferSelection
  }),
  calculate: lazyEngine(() => import('./calculate'), {
    contributors: ['GPURasterArithmetic'],
    difference:
      'WebGPU rounds inputs and intermediate results to float32. Values outside the input range require CPU, and a calculation that overflows or rounds its denominator to zero can produce a blank.'
  }),
  catchment: lazyEngine(() => import('./catchment'), {
    contributors: ['GPUNeighborSearch', 'GPUOffsetExpansion', 'GPUGroupStatistics'],
    difference:
      'WebGPU uses float32 centers and an inclusive float32 radius, so a target very close to the radius can change membership. Numeric summaries use float32.'
  }),
  'cell-flow-topology': lazyEngine(() => import('./cell-flow-topology'), {
    contributors: ['addCellFlowTopologyRecipe', 'GPUCellGeometry'],
    difference:
      'WebGPU uses float32 coordinates and input-order sums, so fine-resolution boundaries can collapse and small amounts can disappear beside large ones. Use the CPU engine for collapsed boundaries or to audit pairs from multiple H3 resolutions together.'
  }),
  centers: centers,
  centroid: centroid,
  'change-of-support': lazyEngine(() => import('./change-of-support'), {
    contributors: [
      'GPUGeometryValidity',
      'GPUSpatialPredicateJoin',
      'addChangeOfSupportRecipe',
      'GPUPolygonRasterization',
      'GPUArealInterpolation',
      'GPUSpatialLag',
      'GPURasterArithmetic',
      'GPUReduction'
    ],
    difference:
      'WebGPU transfers values at float32 precision and estimates spherical overlap using half-open cell-center membership on a raster up to 256 cells per axis, so narrow overlaps can disappear. Choose CPU for holes, multipart areas or sources containing no cell center.'
  }),
  'check-validity': lazyEngine(() => import('./check-validity'), {
    contributors: ['GPUGeometryValidity'],
    difference:
      'WebGPU reports issue names without locations and uses rounded coordinates. Use CPU to detect nested holes, nested polygon parts, disconnected interiors, or a hole that leaves its shell through boundary vertices.'
  }),
  clip: lazyEngine(() => import('./clip'), {
    contributors: ['GPUPolygonOverlay'],
    difference:
      'WebGPU snaps edges to a float32 grid, which can close narrow gaps or remove thin slivers. Repair invalid polygons before overlay because WebGPU uses an even-odd fill for their rings.'
  }),
  'cluster-footprints': clusterFootprints,
  'contiguity-lag': contiguityLag,
  'convex-hull': lazyEngine(() => import('./convex-hull'), {
    contributors: ['GPUGroupConvexHull'],
    difference:
      'WebGPU selects hull vertices on a float32 grid shared by all groups, so very small or nearly collinear groups can produce a different outline. Filter to a smaller region or choose CPU when small outlines matter.'
  }),
  correlogram: correlogram,
  'count-within-distance': countWithinDistance,
  'dasymetric-redistribution': lazyEngine(() => import('./dasymetric-redistribution'), {
    contributors: [
      'GPUGeometryValidity',
      'GPUSpatialPredicateJoin',
      'GPUPointInPolygonJoin',
      'GPURasterFractionalCoverage',
      'addDasymetricRedistributionRecipe',
      'GPUArealInterpolation',
      'GPUSpatialLag',
      'GPUReduction'
    ],
    difference:
      'WebGPU applies spherical cell-area weights to float32 planar overlaps, so partial cells and centers near a target boundary can change the shares. Choose CPU for holes, multipart areas, sources extending outside the grid, or grids with missing or negative densities.'
  }),
  dbscan: dbscan,
  'density-surface': lazyEngine(() => import('./density-surface'), {
    contributors: ['GPUKernelDensity'],
    difference:
      'WebGPU uses a local float32 plane scaled at the grid’s midpoint latitude, so distances can differ across a large region. It cuts off the Gaussian after five bandwidths, so distant cells can be zero.'
  }),
  difference: lazyEngine(() => import('./difference'), {
    contributors: ['GPUPolygonOverlay'],
    difference:
      'WebGPU snaps edges to a float32 grid, which can close narrow gaps or remove thin slivers. Repair invalid polygons before overlay because WebGPU uses an even-odd fill for their rings.'
  }),
  dissolve: lazyEngine(() => import('./dissolve'), {
    contributors: ['GPUPolygonOverlay'],
    difference:
      'WebGPU snaps edges to a float32 grid, which can close narrow gaps or remove thin slivers. Repair invalid polygons before overlay because WebGPU uses an even-odd fill for their rings.'
  }),
  'distribution-by-zone': lazyEngine(() => import('./distribution-by-zone'), {
    contributors: ['GPUSpatialPredicateJoin', 'GPUPairGather', 'GPUGroupStatistics'],
    difference:
      'WebGPU rounds coordinates, values and percentile calculations to float32. Points near a zone edge can change membership, and interpolation can shift quantiles across large gaps between observations.'
  }),
  'drainage-network': lazyEngine(() => import('./drainage-network'), {
    contributors: [
      'GPUTerrainFlow',
      'GPUTerrainStreamOrder',
      'GPUTerrainWatersheds',
      'GPUTerrainStreamNetwork'
    ],
    difference:
      'WebGPU uses float32 elevations, breaks equal D8 slopes east-first, and follows outlet-directed gradients on filled flats, where the CPU follows a priority-flood tree. WGS84 cell areas and midpoint routing distances can differ from the CPU’s spherical estimates.'
  }),
  'emerging-hot-spots': emergingHotSpots,
  'excess-risk': excessRisk,
  explode: lazyEngine(() => import('./explode'), {contributors: ['GPUOffsetExpansion']}),
  extract: lazyEngine(() => import('./extract'), {contributors: ['GPUGather']}),
  filter: lazyEngine(() => import('./filter'), {
    contributors: ['GPUCrossfilterSelection', 'GPUMask', 'GPUCompaction'],
    difference:
      'Choose CPU for Contains and Starts with. Numeric values retain full double precision, with float32-rounded threshold values treated as equal in both engines.'
  }),
  'fleet-dwell': lazyEngine(() => import('./fleet-dwell'), {
    contributors: [
      'GPUTrajectorySplit',
      'GPUTrajectoryMetrics',
      'GPUSegmentedReduction',
      'GPUPointInPolygonJoin',
      'GPUGroupStatistics'
    ],
    difference:
      'WebGPU uses float32 and treats a moving step exactly at the speed limit as travel. Use CPU for segments that cross the antimeridian or span more than 180° of longitude, or when a stop near a cutoff or zone edge needs higher precision.'
  }),
  grid: lazyEngine(() => import('./grid'), {
    contributors: ['GPUPointDensity'],
    difference:
      'WebGPU publishes occupied cells from south to north and west to east. Float32 can move points across a cell edge, so choose CPU when you need to rejoin points to their exact grid cells.'
  }),
  'h3-aggregate': lazyEngine(() => import('./h3-aggregate'), {
    contributors: ['GPUPointToCell', 'GPUCellAggregation', 'GPUCellGeometry'],
    difference:
      'WebGPU rounds coordinates to float32, which can change bins near edges or collapse fine-resolution boundaries that require a lower resolution or the CPU engine. Measurements also use float32, and fixed-point totals can lose small contributions across a wide value range.'
  }),
  'hot-spot-map': hotSpotMap,
  'interior-point': interiorPoint,
  intersection: lazyEngine(() => import('./intersection'), {
    contributors: ['GPUPolygonOverlay'],
    difference:
      'WebGPU snaps edges to a float32 grid, which can close narrow gaps or remove thin slivers. Repair invalid polygons before overlay because WebGPU uses an even-odd fill for their rings.'
  }),
  join: lazyEngine(() => import('./join'), {
    contributors: [
      'GPUPointInPolygonJoin',
      'GPUSpatialPredicateJoin',
      'GPUPairGather',
      'GPUGroupStatistics'
    ],
    difference:
      'Points very close to a polygon edge can change membership when their coordinates are rounded to float32. Numeric summaries use float32.'
  }),
  'join-areas': lazyEngine(() => import('./join-areas'), {
    contributors: [
      'GPUPointInPolygonJoin',
      'GPUSpatialPredicateJoin',
      'GPUPairGather',
      'GPUGroupStatistics'
    ],
    difference:
      'Points very close to a polygon edge can change membership when their coordinates are rounded to float32. Numeric summaries use float32.'
  }),
  'join-attributes': lazyEngine(() => import('./join-attributes'), {
    contributors: ['GPUKeyLookup', 'GPUSort', 'GPUReduction']
  }),
  lag: lazyEngine(() => import('./lag'), {
    contributors: ['GPUNeighborSearch', 'GPUSpatialLag'],
    difference:
      'Distances and means use float32, so neighbors near the radius can enter or leave the average. Use CPU below 17 m.'
  }),
  measure: measure,
  'merge-layers': lazyEngine(() => import('./merge-layers'), {
    contributors: ['GPUOffsetExpansion']
  }),
  nearest: lazyEngine(() => import('./nearest'), {
    contributors: ['GPUNearestFeatureJoin'],
    difference:
      'WebGPU rounds feature centers and distances to float32, so nearly tied targets may switch order and nearby distances may differ from CPU results.'
  }),
  'network-bands': networkBands,
  'network-catchment': networkCatchment,
  'network-disruption': networkDisruption,
  'network-junctions': networkJunctions,
  'network-nearest': networkNearest,
  'network-route': networkRoute,
  'period-comparison': periodComparison,
  'poisson-regression': lazyEngine(() => import('./poisson-regression'), {
    contributors: ['GPUGlobalPoissonGLM'],
    difference:
      'WebGPU can reject nearly collinear predictors that the CPU can fit. Fitted counts and iteration counts can differ slightly between engines.'
  }),
  'probit-regression': lazyEngine(() => import('./probit-regression'), {
    contributors: ['GPUProbitRegression'],
    difference:
      'WebGPU fits the model in float32 arithmetic, so probabilities, standard errors and iteration counts can differ from CPU results.'
  }),
  rank: lazyEngine(() => import('./rank'), {
    contributors: ['GPUPartitionWindows', 'GPUGather', 'GPURasterArithmetic'],
    difference:
      'Ranks preserve the complete binary64 ordering of finite values. Ties share the average rank.',
    resident: true
  }),
  'raster-change': lazyEngine(() => import('./raster-change'), {
    contributors: [
      'GPUPointInPolygonJoin',
      'GPUGroupStatistics',
      'GPURasterZonalStatistics',
      'GPURasterConditional',
      'GPURasterArithmetic'
    ],
    difference:
      'Float32 bands and thresholds can change cell flags, and float32 coordinates can change assignments near zone edges. Each zone uses its own fixed-point scale for sums and means, so very small changes beside much larger ones can round away.'
  }),
  'raster-contours': lazyEngine(() => import('./raster-contours'), {
    contributors: ['GPUIsolines', 'GPUGeometryMeasures'],
    difference:
      'WebGPU uses float32 marching squares with a bilinear saddle rule, so lines and segment counts can differ from the CPU’s fixed triangles. A corner at the level counts as high, and one missing corner excludes the whole square.'
  }),
  'raster-fill': rasterFill,
  'raster-focal': rasterFocal,
  'raster-patches': lazyEngine(() => import('./raster-patches'), {
    contributors: [
      'GPURasterConnectedComponents',
      'GPURasterPatchMetrics',
      'GPURasterZonalStatistics'
    ],
    difference:
      'Patch area and edge length use the WGS84 ellipsoid on WebGPU. CPU estimates them on a sphere.'
  }),
  'raster-zones': lazyEngine(() => import('./raster-zones'), {
    contributors: [
      'GPUPointInPolygonJoin',
      'GPUGroupStatistics',
      'GPURasterZonalStatistics',
      'GPURasterConditional',
      'GPURasterArithmetic'
    ],
    difference:
      'Float32 coordinates and values can change decisions near zone edges and thresholds. Each zone uses its own fixed-point scale for sums and means, so very small values beside much larger ones can round away.'
  }),
  'rasterize-points': lazyEngine(() => import('./rasterize-points'), {
    contributors: ['GPUGroupStatistics'],
    difference:
      'Both engines use the same geographic cell boundaries. WebGPU rounds measurements and numeric summaries to float32 and accumulates sums and means separately for each cell.'
  }),
  'rate-smoothing': rateSmoothing,
  regression: lazyEngine(() => import('./regression'), {
    contributors: ['GPUOrdinaryLeastSquares'],
    difference:
      'WebGPU fits in float32, so estimates and diagnostics can round differently. The CPU can fit some nearly collinear datasets that WebGPU rejects.'
  }),
  repair: lazyEngine(() => import('./repair'), {
    contributors: ['GPUMakeValid', 'GPUGeometryValidity'],
    difference:
      'WebGPU rebuilds faces using even–odd fill, which can keep both lobes of a self-crossing ring. It stores repaired coordinates in float32 and matches vertices within one billionth of a degree.'
  }),
  'rolling-window': lazyEngine(() => import('./rolling-window'), {
    contributors: [
      'GPUIntervalOverlapJoin',
      'GPUGather',
      'GPUGroupStatistics',
      'GPURasterArithmetic'
    ],
    difference:
      'Window membership uses exact milliseconds. WebGPU rounds measurements, sums, means and deviations to float32, so small changes or totals near the numeric limit can differ.'
  }),
  'select-intersecting': lazyEngine(() => import('./select-intersecting'), {
    contributors: ['GPUGeometryValidity', 'GPUSpatialPredicateJoin'],
    difference:
      'A feature very close to a boundary can change membership when coordinates round to float32. Use CPU to detect nested holes, nested polygon parts, disconnected interiors, or a hole that leaves its shell through boundary vertices.'
  }),
  'series-trend': lazyEngine(() => import('./series-trend'), {
    contributors: ['GPUOrdinaryLeastSquares'],
    difference:
      'WebGPU fits float32 measurements and elapsed days; small trends can disappear when nearby measurements round to the same value.'
  }),
  simplify: lazyEngine(() => import('./simplify'), {
    contributors: ['GPULineSimplification', 'GPUCoverageSimplification', 'GPUGeometryValidity'],
    difference:
      'WebGPU uses float32 tolerances and can choose different polygon corners at large tolerances. Choose CPU when line shortcuts must avoid creating new intersections.',
    supports: supportsSimplifySelection
  }),
  'spatial-regression': lazyEngine(() => import('./spatial-regression'), {
    contributors: [
      'GPUOrdinaryLeastSquares',
      'GPUContiguityWeights',
      'GPUSpatialWeightsTransform',
      'GPUGlobalPermutationTest',
      'GPUGlobalSpatialStatistics'
    ],
    difference:
      'WebGPU can reject nearly collinear predictors or withhold Moran’s I when float32 cannot resolve residual variation. Permutation p-values use different shuffles and reference values (the simulated mean for WebGPU and the theoretical expectation for CPU).'
  }),
  standardize: lazyEngine(() => import('./standardize'), {
    contributors: ['GPUVariableStandardization'],
    difference: 'Population z-scores use float32 after rescaling the selected values.',
    resident: true
  }),
  'straight-line-catchments': lazyEngine(() => import('./straight-line-catchments'), {
    contributors: [
      'GPUGroupStatistics',
      'addStraightLineCatchmentsRecipe',
      'GPUDistanceField',
      'GPURasterZonalStatistics'
    ],
    difference:
      'With unequal cell sizes, nearly equal distances can give a cell to a different facility after float32 rounding. Demand and occupied-cell means use float32.'
  }),
  'stream-reaches': lazyEngine(() => import('./stream-reaches'), {
    contributors: [
      'GPUTerrainFlow',
      'GPUTerrainStreamOrder',
      'GPUTerrainWatersheds',
      'GPUTerrainStreamNetwork'
    ],
    difference:
      'WebGPU uses float32 elevations, breaks equal D8 slopes east-first, and follows outlet-directed gradients on filled flats, where the CPU follows a priority-flood tree. Routing distances and reach lengths use midpoint WGS84 spacing and can differ from the CPU’s spherical measurements.'
  }),
  suitability: lazyEngine(() => import('./suitability'), {
    contributors: ['GPUWeightedOverlay'],
    difference:
      'WebGPU rounds the criteria and weights to float32, so suitability scores can differ slightly.'
  }),
  'track-paths': lazyEngine(() => import('./track-paths'), {
    contributors: ['GPUTrajectorySplit', 'GPUTrajectoryMetrics', 'GPUGeodesicPairs'],
    difference:
      'WebGPU uses float32 in a coordinate frame centered on each path, so small movements far from its first fix and gaps close to the limit can differ.'
  }),
  'track-quality': lazyEngine(() => import('./track-quality'), {
    contributors: ['addTrackQualityRecipe', 'GPUTrajectoryMetrics', 'GPUGeodesicPairs'],
    difference:
      'WebGPU uses float32 in a coordinate frame centered on the first fix, so small movements far from that fix can still be lost. Flags can also change close to speed or gap cutoffs.'
  }),
  'track-resample': lazyEngine(() => import('./track-resample'), {
    contributors: ['GPUTrajectorySplit', 'GPUTrajectoryResample', 'GPUTrajectoryMetrics'],
    difference:
      'WebGPU uses float32, so gaps near the limit and tiny movements far from a segment’s first fix can differ. For whole-second workspace intervals, choose CPU if a segment exceeds the WebGPU clock precision limit.'
  }),
  'track-stops': lazyEngine(() => import('./track-stops'), {
    contributors: ['GPUTrajectorySplit', 'GPUTrajectoryMetrics', 'GPUSegmentedReduction'],
    difference:
      'WebGPU treats a moving step at the speed limit as travel. Float32 can also change results near the speed, gap and duration limits or for small movements far from the first fix of a long segment.'
  })
};
