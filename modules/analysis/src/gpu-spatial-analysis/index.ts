// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Every subdirectory index is re-exported whole, so the entry cannot drift from its parts and a
// name exported by two subdirectories is a compile error.

export * from '../analysis-core/ring-assembly/index';
export * from './analysis-spacing/index';
export * from './areal-interpolation/index';
export * from './bounds-filter/index';
export {
  GPUCapacityConstrainedAllocation,
  getGPUCapacityConstrainedAllocationParameterValues,
  GPU_CAPACITY_ALLOCATION_MAXIMUM_FACILITY_COUNT,
  GPU_CAPACITY_ALLOCATION_MAXIMUM_ITERATIONS,
  GPU_CAPACITY_ALLOCATION_MAXIMUM_POINT_COUNT
} from './capacity-allocation/index';
export type {
  GPUCapacityConstrainedAllocationOutput,
  GPUCapacityConstrainedAllocationProps,
  GPUCapacityConstrainedAllocationStatus
} from './capacity-allocation/index';
export {
  GPUCartogramQualityReport,
  GPU_CARTOGRAM_QUALITY_PARAMETER_LENGTH,
  getGPUCartogramQualityReportParameterValues,
  MAXIMUM_CARTOGRAM_QUALITY_CROSSING_PAIRS,
  MAXIMUM_CARTOGRAM_QUALITY_GRADIENT_COUNT,
  MAXIMUM_CARTOGRAM_QUALITY_RASTER_EDGE_TESTS,
  MAXIMUM_CARTOGRAM_QUALITY_REGION_COUNT,
  MAXIMUM_CARTOGRAM_QUALITY_SHAPE_GRID_SIZE,
  MAXIMUM_CARTOGRAM_QUALITY_SHAPE_SHIFT_CELLS,
  MAXIMUM_CARTOGRAM_QUALITY_TRANSLATION_SAMPLES,
  MAXIMUM_CARTOGRAM_QUALITY_TOPOLOGY_GRID_SIZE,
  MAXIMUM_CARTOGRAM_QUALITY_VERTEX_COUNT,
  MAXIMUM_CARTOGRAM_QUALITY_VERTICES_PER_REGION
} from './cartogram-quality/index';
export type {
  GPUCartogramQualityCrossings,
  GPUCartogramQualityDistortionOutput,
  GPUCartogramQualityGeometry,
  GPUCartogramQualityPaperOutput,
  GPUCartogramQualityReportOutput,
  GPUCartogramQualityReportProps
} from './cartogram-quality/index';
export * from './categorical-association/index';
export * from './catchment-accessibility/index';
export * from './cell-aggregation/index';
export * from './change-points/index';
export * from './cell-cover/index';
export * from './cell-indexing/index';
export * from './cell-set-outline/index';
export * from './cell-table-compare/index';
export * from './cell-topology/index';
export * from './delaunay-tessellation/index';
export * from './distribution-dynamics/index';
export * from './dot-density/index';
export * from './emerging-hot-spots/index';
export {
  GPUFeatureDisplacement,
  GPU_FEATURE_DISPLACEMENT_PARAMETER_LENGTH,
  MAXIMUM_GPU_FEATURE_DISPLACEMENT_ROWS,
  getGPUFeatureDisplacementParameterValues
} from './feature-displacement/index';
export type {
  GPUFeatureDisplacementOutput,
  GPUFeatureDisplacementParameters,
  GPUFeatureDisplacementProps,
  GPUFeatureDisplacementStatus
} from './feature-displacement/index';
export {
  getGPUFiniteSizeLyapunovExponentParameterValues,
  GPU_FINITE_SIZE_LYAPUNOV_MAXIMUM_FIELD_AXIS,
  GPU_FINITE_SIZE_LYAPUNOV_MAXIMUM_ROWS,
  GPU_FINITE_SIZE_LYAPUNOV_MAXIMUM_STEPS,
  GPU_FINITE_SIZE_LYAPUNOV_PARAMETER_LENGTH,
  GPU_FINITE_SIZE_LYAPUNOV_STATUS,
  GPUFiniteSizeLyapunovExponent
} from './finite-size-lyapunov/index';
export type {
  GPUFiniteSizeLyapunovExponentOutput,
  GPUFiniteSizeLyapunovExponentProps,
  GPUFiniteSizeLyapunovExponentSettings
} from './finite-size-lyapunov/index';
export {
  DEFAULT_FLOW_CARTOGRAM_EDGE_SUBDIVISION_COUNT,
  GPUFlowCartogram,
  GPUFlowCartogramOperation,
  GPU_FLOW_CARTOGRAM_PARAMETER_LENGTH,
  getGPUFlowCartogramParameterValues
} from './flow-cartogram/index';
export type {
  GPUFlowCartogramOperationProps,
  GPUFlowCartogramOutput,
  GPUFlowCartogramParameters,
  GPUFlowCartogramProps,
  GPUFlowCartogramStatus
} from './flow-cartogram/index';
export * from './geographic-distribution/index';
export * from './geographical-detector/index';
export * from './geometry-edit/index';
export * from './geometry-measures/index';
export * from './geometry-predicates/index';
export * from './geometry-topology/index';
export * from './geometry-validity/index';
export * from './global-spatial-statistics/index';
export * from './grid-generators/index';
export * from './group-geometry/index';
export * from './healpix-cells/index';
export * from './hilbert-keys/index';
export {
  GPULabelConflictGraph,
  GPU_LABEL_CONFLICT_GRAPH_CELL_COORDINATE_LIMIT,
  GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_CANDIDATE_COUNT,
  GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_CELLS_PER_AXIS,
  GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_PAIRS,
  GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_PARAMETER_MAGNITUDE,
  GPU_LABEL_CONFLICT_GRAPH_MINIMUM_CELL_SIZE,
  GPU_LABEL_CONFLICT_GRAPH_PARAMETER_LENGTH,
  getGPULabelConflictGraphParameterValues
} from './label-conflict-graph/index';
export type {
  GPULabelConflictGraphOutput,
  GPULabelConflictGraphParameters,
  GPULabelConflictGraphProps,
  GPULabelConflictGraphStatus
} from './label-conflict-graph/index';
export {
  GPUPointLabelPlacement,
  GPU_POINT_LABEL_NOT_PLACED,
  GPU_POINT_LABEL_POSITIONS,
  GPU_POINT_LABEL_PLACEMENT_DEFAULT_CELL_OCCUPANCY,
  GPU_POINT_LABEL_PLACEMENT_DEFAULT_GRID_SIZE,
  GPU_POINT_LABEL_PLACEMENT_DEFAULT_ROUNDS,
  GPU_POINT_LABEL_PLACEMENT_MAXIMUM_CELL_OCCUPANCY,
  GPU_POINT_LABEL_PLACEMENT_MAXIMUM_GRID_SIZE,
  GPU_POINT_LABEL_PLACEMENT_MAXIMUM_LABEL_COUNT,
  GPU_POINT_LABEL_PLACEMENT_MAXIMUM_OBSTACLE_COUNT,
  GPU_POINT_LABEL_PLACEMENT_MAXIMUM_ROUNDS,
  GPU_POINT_LABEL_PLACEMENT_PARAMETER_LENGTH,
  getGPUPointLabelPlacementParameterValues
} from './label-placement/index';
export type {
  GPUPointLabelPlacementOutput,
  GPUPointLabelPlacementParameters,
  GPUPointLabelPlacementProps,
  GPUPointLabelPlacementStatus,
  GPUPointLabelPosition
} from './label-placement/index';
export * from './label-point/index';
export * from './line-clip/index';
export * from './line-density/index';
export * from './line-merge/index';
export * from './line-segmentize/index';
export * from './line-simplification/index';
export * from './line-split/index';
export * from './linear-referencing/index';
export * from './location-allocation/index';
export * from './map-coloring/index';
export * from './minimum-bounds/index';
export * from './minimum-clearance/index';
export * from './multiple-testing/index';
export * from './neighbor-search/index';
export * from './neighborhood-summary/index';
export * from './offset-expansion/index';
export * from './outlier-detection/index';
export * from './outline-geometry/index';
export * from './pair-gather/index';
export * from './permutation-inference/index';
export * from './point-density/index';
export * from './polygon-buffer/index';
export * from './polygon-coverage-simplification/index';
export * from './polygon-coverage-topology/index';
export * from './polygon-overlay/index';
export * from './polygon-triangulation/index';
export * from './rate-smoothing/index';
export * from './recipes/index';
export * from './rectangle-clip/index';
export * from './region-statistics/index';
export * from './scan-statistics/index';
export * from './scoring-rules/index';
export * from './optimal-transport/index';
export * from './space-time-hawkes/index';
export * from './segment-intersection/index';
export * from './segregation/index';
export * from './shape-descriptors/index';
export * from './similar-locations/index';
export * from './space-time-statistics/index';
export * from './space-time-tests/index';
export * from './spatial-autocorrelation/index';
export * from './spatial-clustering/index';
export * from './spatial-interpolation/index';
export * from './spatial-join/index';
export * from './redcap-regions/index';
export * from './spatial-regionalization/index';
export * from './spatial-regression/index';
export * from './spatial-weights/index';
export * from './study-window/index';
export * from './track-similarity/index';
export * from './trajectory-analysis/index';
export * from './trajectory-cleaning/index';
export * from './trajectory-encounters/index';
export * from './trajectory-interpolation/index';
export * from './trajectory-home-range/index';
export * from './trajectory-mobility/index';
export * from './trajectory-recursion/index';
export * from './trajectory-staypoints/index';
export * from './trajectory-zones/index';
export * from './vertex-snap/index';
export * from './zonal-statistics/index';

// Top-level files. The contributor contract (contracts, validators, kernel helpers) is exported
// from '@luma-contributors/analysis/analysis-core', not from this entry point.
export {getGPUGridIndexMaximumCellCount} from '../analysis-core/kernels/gpu-contributor-utils';
export * from './lon-lat-polygons/index';

export * from './concave-hull/index';
export * from './geometry-refinement/index';
export * from './urban-morphology/index';
export * from './landscape-ecology/index';
export * from './point-process/index';
export {
  GPUPoissonDiskSample,
  GPUPoissonDiskSampleOperation,
  getGPUPoissonDiskSampleParameterValues,
  getGPUPoissonDiskSampleRasterParameterValues,
  POISSON_COVERAGE_FACTOR,
  POISSON_MAXIMUM_ATTEMPTS_PER_ROUND,
  POISSON_MAXIMUM_CELL_COUNT,
  POISSON_MAXIMUM_ROUNDS,
  POISSON_RASTER_PARAMETER_LENGTH,
  POISSON_SEED_PARAMETER_LENGTH
} from './poisson-disk-sample/index';
export type {
  GPUPoissonDiskSampleDomain,
  GPUPoissonDiskSampleOutput,
  GPUPoissonDiskSampleProps,
  GPUPoissonDiskSampleRaster,
  GPUPoissonDiskSampleRectangle,
  GPUPoissonDiskSampleStatus,
  PoissonDiskSampleOperationProps
} from './poisson-disk-sample/index';
export * from './trajectory-estimation/index';
export * from './trajectory-restriction/index';
export * from './spatial-validation/index';
export * from './spatial-entropy/index';
export * from './spatial-interaction/index';
export * from './global-coordinates/index';
export {
  GPUWindingNumber,
  getGPUWindingNumberParameterValues,
  GPU_WINDING_NUMBER_DEFAULT_THRESHOLD,
  GPU_WINDING_NUMBER_DEFAULT_TILE_BUDGET,
  GPU_WINDING_NUMBER_MAXIMUM_MESH_POSITION_COUNT,
  GPU_WINDING_NUMBER_MAXIMUM_PRIMITIVE_COUNT,
  GPU_WINDING_NUMBER_MAXIMUM_QUERY_COUNT,
  GPU_WINDING_NUMBER_MAXIMUM_TILE_BUDGET,
  GPU_WINDING_NUMBER_TILE_SIZE
} from './winding-number/index';
export type {
  GPUWindingNumberMeshInput,
  GPUWindingNumberOutput,
  GPUWindingNumberProps,
  GPUWindingNumberRingInput
} from './winding-number/index';

export * from './dorling-cartogram/index';

export type {RasterGridAffine} from '../analysis-core/contracts/raster-grid';
