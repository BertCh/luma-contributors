// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {existsSync, readdirSync, readFileSync} from 'node:fs';
import {basename, join, relative, resolve, sep} from 'node:path';
import {describe, expect, it} from 'vitest';
import {WEIGHTS_OPERATORS} from '../../src/gpu-spatial-analysis/computation-pack/operators/weights';
import {PENDING_LENS_RECORDS, collectPendingRecordFailures} from './pending-lens-records';
import type {GPUComputationFormulaRef} from '@luma-contributors/analysis/computation-record';
// Registers every scenario descriptor (lazy; no GPU code runs).
import '../../src/computation-lenses/scenarios/index';
import {
  fromRecordedLensFile,
  listLensScenarios,
  type LensScenarioDescriptor
} from '../../src/computation-lenses/index';
import {parseLensDirective} from '../../src/computation-views/twin/static-twin';
import {
  type LensRungId,
  type OperatorScope,
  type OperatorReduction,
  LENS_RUNG_IDS
} from '../../src/computation-views/types';
import {type ViewPackData} from '../../src/computation-views/registry/view-registration';
import {
  DOCS_ROOT,
  getLensElementId,
  REPOSITORY_ROOT,
  listDocsMarkdownFiles,
  listEntryElements,
  createEntryElementDiscovery,
  parseDirectiveAttributes,
  scanLensDirectives,
  scanLensMarkers,
  type LensMarker,
  type ScannedLensDirective
} from './lens-directives';

/**
 * Scenarios removed in the upstream-first split because they document luma.gl-owned operators or
 * features that do not exist in published luma.gl. The prose docs still carry their directives until
 * the docs are rewritten (dev-docs/upstream-first-plan.md); these are ignored here, not checked.
 */
function isDroppedScenario(scenario: string | undefined): boolean {
  return (
    scenario !== undefined &&
    (/^(?:gpu-core|gpu-sql)\./.test(scenario) ||
      /^gpu-dataframe\.data-frame-[a-z-]*query$/.test(scenario) ||
      scenario === 'gpu-graph.graph-strongly-connected-components')
  );
}

// Resume lists for the next round: element → what is still missing (from the stream handoffs).
// Element → what is missing, as `<stream>: <parts>`. Generated from the failing checks and cross-checked with the
// stream handoffs (2026-10-14); 'docs card' means scenario and pack exist but the doc section lacks lenses.
/** Contributors of the spatiotemporal review: documented with an empty slot, lenses not yet authored. */
const SPATIOTEMPORAL_REVIEW_PENDING =
  'lenses: pack operator, formula, scenario, directives and records (spatiotemporal review follow-up)';
const GEOSPATIAL_PENDING: Readonly<Record<string, string>> = {
  PartitionedTableScan:
    'lenses: pack operator, formula, scenario, directives and records (RO-IO-11 follow-up)',
  GPUGeoParquetTable:
    'lenses: pack operator, formula, scenario, directives and records (GN-PREP-01 follow-up)'
};
const GPU_DATAFRAME_PENDING: Readonly<Record<string, string>> = {
  GPUAreaAdjustedAccuracy:
    'lenses: pack operator, formula, unequal-area strata scenario with weighted cells, class areas and intervals, directives and records (RO-ACC-01 follow-up)',
  GPUAsOfJoin:
    'lenses: pack operator, formula, scenario, directives and records (GAP-04 follow-up)',
  GPUEmbeddingMixture:
    'lenses: pack operator, posterior and convergence formulas, overlapping embeddings scenario, directives and records (RO-ST-03 follow-up)',
  GPUPartitionWindows:
    'lenses: pack operator, formula, original-row partition-window scenario, directives and records (RO-DF-02 follow-up)',
  GPUIntervalOverlapJoin:
    'lenses: pack operator, formula, scenario, directives and records (RO-DF-03 follow-up)',
  GPUColumnCorrelation:
    'lenses: pack operator, formula, pairwise deletion scenario, directives and records (RO-DF-01 follow-up)',
  GPUColumnPCA:
    'lenses: pack operator, formula, complete-case neighborhood typology scenario, directives and records (RO-DF-01 follow-up)',
  GPUProgressiveAggregation:
    'lenses: pack operator, formula, scenario, directives and records (GN-PROG-01 follow-up)',
  GPUMinimumCountSuppression:
    'lenses: pack operator, formula, grouped publication scenario, directives and records (RO-MOB-01 follow-up)',
  GPUParetoRanking:
    'lenses: pack operator, formula, scenario, directives and records (GN-OPT-02 follow-up)',
  GPUSensitivityIndices:
    'lenses: pack operator, formula, weighted-overlay scenario with parameter-major cell maps, directives and records (SIM-03 follow-up)',
  GPUEnsembleFold:
    'lenses: pack operator, formula, scenario, directives and records (GN-TWIN-03 follow-up)',
  GPUEnsembleReliability:
    'lenses: pack operator, formula, scenario, directives and records (GN-TWIN-04 follow-up)',
  GPUPermutationImportance:
    'lenses: pack operator, formula, scenario, directives and records (LRN-06 follow-up)',
  GPUForestTraining:
    'lenses: pack operator, formula, train-then-infer scenario, directives and records (RO-ML-01 follow-up)',
  GPUClassificationAgreement:
    'lenses: pack operator, formula, paired-label scenario, directives and records (RO-ACC-01 follow-up)',
  GPUSpatialInteractionGLM:
    'lenses: pack operator, formula, scenario, directives and records (ST11 follow-up)',
  GPUStreamingWindowAggregation:
    'lenses: pack operator, formula, scenario, directives and records (GN-STREAM-01 follow-up)',
  GPUStationStackLagDifference:
    'lenses: pack operator, formula, scenario, directives and records (RO-TS-01 follow-up)',
  GPUStationStackToRows:
    'lenses: pack operator, formula, scenario, directives and records (RO-TS-01 follow-up)',
  GPUCubeLayoutTranspose: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUPeriodIndex: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUTimeWordsRelative: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUCellPeriodKeys: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUSpaceTimeDiggleTest: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUSpaceTimeKFunction: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUValueCube: SPATIOTEMPORAL_REVIEW_PENDING
};
const GPU_SPATIAL_ANALYSIS_PENDING: Readonly<Record<string, string>> = {
  GPUTileFeatureMerge:
    'lenses: pack operator, formula, two-tile courtyard scenario, directives and records (RO-IO-06 follow-up)',
  GPUPointCloudSection:
    'lenses: pack operator, formula, bent-alignment profile scenario, directives and records (RO-PC-05 follow-up)',
  GPUCellWeights:
    'lenses: pack operator, formula, shuffled H3 pentagon and island scenario showing the shared CSR, directives and records (RO-CELL-01 follow-up)',
  GPUBYM2ConditionalMode:
    'lenses: pack operator, Poisson BYM2 formula, two-area analytical scenario with both effects and expected counts, directives and records (RO-ST-04 follow-up)',
  GPUProgressiveDensity:
    'lenses: pack operator, formula, ordered-batch density scenario, directives and records (GN-PROG-01 follow-up)',
  GPUTINGrid:
    'lenses: pack operator, barycentric formula, shared-edge and hull-mask scenario, directives and records (RO-IN-01 follow-up)',
  GPUSparseRankMarkov:
    'lenses: pack operator, formula, sparse rank transition scenario, directives and records (ST08 follow-up)',
  GPUSegregationChange:
    'lenses: pack operator, formula, aligned population scenario, directives and records (EC04 follow-up)',
  GPUSegregationCounterfactualTables:
    'lenses: pack operator, formula, mixed alignment-to-generation-to-change scenario, directives and records (EC04 segcounter follow-up)',
  GPULocalRegressionPrediction:
    'lenses: pack operator, formula, scenario, directives and records (GAP-04 follow-up)',
  GPUSpatialLaggedRegression:
    'lenses: pack operator, formula, scenario, directives and records (GAP-04 follow-up)',
  GPUGlobalPoissonGLM:
    'lenses: pack operator, log-link formula, unequal-exposure scenario, directives and records (RO-ML-02 follow-up)',
  GPUSpatialDurbinImpacts:
    'lenses: pack operator, Durbin-fit-to-impacts formula and scenario, directives and records (GAP-04 follow-up)',
  GPUSpatialPanelErrorRandomEffectsMaximumLikelihood:
    'lenses: pack operator, formula, balanced-panel scenario, directives and records (ST03 follow-up)',
  GPUDynamicSpatialPanelRegression:
    'lenses: pack operator, first-difference IV formula, balanced-panel scenario, directives and records with a duplicate-instrument failure (ST03 follow-up)',
  GPUAccessibilityInverse:
    'lenses: pack operator, formula, twin experiment scenario, directives and records (GN-DIFF-01 follow-up)',
  GPUAbsolutePoseConsensus:
    'lenses: pack operator, formula, scenario, directives and records (GN-RIGI-05 follow-up)',
  GPUFiniteSizeLyapunovExponent:
    'lenses: pack operator, formula, scenario, directives and records (GN-LAG-02 follow-up)',
  GPUWindingNumber:
    'lenses: pack operator, formula, nested ring and open mesh scenarios, directives and records (GN-FLD-08 follow-up)',
  GPUProbabilisticGeometry:
    'lenses: pack operator, formula, noncentral pair and sampled intersection scenarios, directives and records (GN-PROB-01 follow-up)',
  addLocalFrameRecipe:
    'lenses: pack operator, scale-bound formula, wrapped-extent scenario and records exposing the selected frame, row validity and both invalid counts (RO-FRAME-02 follow-up)',
  addStopValueCubeRecipe:
    'lenses: gpu-spatial-analysis pack operator and formula, stop-value-cube-recipe scenario, documentation marker/directives and recording are absent (CMP-12)',
  GPUEnsembleScores: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUGaussianPredictiveScores: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUGlobalRBF: 'lenses: pack operator, formula, scenario, directives and records (IN05 follow-up)',
  GPUGlobalKriging:
    'lenses: pack operator, spherical covariance formula, scenario, directives and records (IN05 / IN02 follow-up)',
  GPUIndicatorKriging:
    'lenses: pack operator, bounded isotonic CDF formula, crossing-probability scenario, directives and records (RO-ST-02 follow-up)',
  addRegressionKrigingRecipe:
    'lenses: pack recipe, conditional residual variance formula, scenario, directives and records (RO-ST-01 follow-up)',
  GPUMeshSignedDistanceField:
    'lenses: pack operator, formula, mesh slice scenario, directives and records (GN-FLD-01 follow-up)',
  GPURasterMaskPolygonSimplification:
    'lenses: pack operator, formula, zero and positive tolerance tile scenario, directives and records (GN-GCV-11-SIMPLIFY follow-up)',
  GPUKrigingVarianceReduction:
    'lenses: pack operator, formula, scenario, directives and records (GN-ACTIVE-01 follow-up)',
  GPUKrigingMutualInformation:
    'lenses: pack operator, formula, scenario, directives and records (GN-ACTIVE-01 follow-up)',
  GPUJacquezTest: SPATIOTEMPORAL_REVIEW_PENDING,
  GPULocalKnox: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUMobilityIndicators: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUModalSplit: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUNearRepeatKnox: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUScalableRadiationFlowModel: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUSpaceTimeCrossCorrelation: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUSpaceTimeKriging: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUSpaceTimeLocalMoran: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUTrajectoryHampel: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUTrajectoryLocations: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUTrajectoryOutlierFlags: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUTrajectorySegments: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUTrajectorySplit: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUTrajectoryStaypoints: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUTrajectoryThinning: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUTrajectoryTrackRelativeTimes: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUAdaptiveBandwidthKernelDensity: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUAreaOfApplicability: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUBrownianBridgeUtilization:
    'lenses: pack operator, formula, scenario with dynamic segment variances, directives and records (MOB-07 follow-up)',
  GPUCapacityConstrainedAllocation:
    'lenses: pack operator, formula, scenario, directives and records (GN-OT-01 follow-up)',
  GPUMultimodalAnalogueSearch:
    'lenses: pack operator, formula, scenario, directives and records (GN-SEARCH-01 follow-up)',
  GPUCartogramQualityReport:
    'lenses: pack operator, formula, identity and crossing-overflow scenarios, directives and records (GN-CART-08 follow-up)',
  GPUCategoryPairCounts: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUFeatureConflation:
    'lenses: pack operator, formula, match and footprint-change scenarios, directives and records (GN-CONF-01 follow-up)',
  addShorelineChangeRecipe:
    'lenses: pack recipe, original translating multipart shoreline scenario, directives and records (RO-COAST-01 follow-up)',
  GPUFeatureDisplacement:
    'lenses: pack operator, formula, scenario, directives and records (GN-CART-09 follow-up)',
  GPUFootprintRegularization:
    'lenses: pack operator, formula, rotated courtyard and pass-through scenarios, directives and records (RO-GEO-01 follow-up)',
  GPUPredictionReconciliation:
    'lenses: pack operator, formula, scenario, directives and records (GN-GCV-16 follow-up)',
  GPUObjectAgreement:
    'lenses: pack operator, formula, split and merge scenario with live reconciliation, directives and records (RO-ACC-02 follow-up)',
  GPUBinaryExtentAgreement:
    'lenses: pack operator, formula, asymmetric confusion and event-class replay scenario, directives and records (RO-ACC-02 follow-up)',
  GPUPolygonOverlayWithMembership:
    'lenses: pack operator, formula, source membership scenario, directives and records (GAP-01 follow-up)',
  GPUBufferSurfaceWithMembership:
    'lenses: pack operator, formula, per-feature distance and source membership scenario, directives and records (GAP-01 follow-up)',
  GPUAntimeridianLineCut:
    'lenses: pack operator, formula, wrapped line scenario, directives and records (GAP-01 follow-up)',
  GPUFlowCartogram:
    'lenses: pack operator, formula, scenario, directives and records (GN-CART-02 follow-up)',
  GPUGeometryQuantization:
    'lenses: pack operator, formula, scenario, directives and records (GN-COMP-03 follow-up)',
  GPUMapGeneralization:
    'lenses: pack operator, formula, scenario, directives and records (GN-CART-03 follow-up)',
  GPUMapBufferClosing:
    'lenses: pack operator, formula, narrow-gap bridge and split-on-contraction scenarios, directives and records (GN-CART-03 follow-up)',
  GPUColocationQuotient: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUColocationQuotientInference:
    'lenses: pack operator, formula, scenario, directives and records (STX-08 follow-up)',
  GPUConformalPredictionIntervals: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUExpectationBasedSpaceTimeScan: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUGeoConformalPredictionIntervals: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUGeographicalDetector: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUGeographicallyTemporallyWeightedRegression: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUHealpixCellAggregation: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUHealpixPointToCell: SPATIOTEMPORAL_REVIEW_PENDING,
  GPURasterToH3:
    'lenses: pack operator, projected area formula, partial support and center-sample scenario, directives and records (RO-RS-03 follow-up)',
  GPUH3ToRaster:
    'lenses: pack operator, pixel-center ownership formula, overlap and incomplete burn scenario, directives and records (RO-RS-03 follow-up)',
  GPULocalCategoryDependence: SPATIOTEMPORAL_REVIEW_PENDING,
  GPULocalCategoryConfiguration:
    'lenses: pack operator, formula, scenario, directives and records (STX-08 follow-up)',
  GPULocationChangePoints: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUBayesianChangeAccumulation:
    'lenses: pack operator, formula, scenario, directives and records (GN-OBJ-02 follow-up)',
  GPUMultiscaleGeographicallyTemporallyWeightedRegression: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUObjectLineage:
    'lenses: pack operator, formula, split and remerge scenario, directives and records (GN-OBJ-01 follow-up)',
  GPUObjectLineageChange:
    'lenses: pack operator, formula, split and merge with a survey coverage gap, directives and records (GN-OBJ-01 and GN-OBJ-02 follow-up)',
  GPULabelConflictGraph:
    'lenses: pack operator, formula, scenario, directives and records (GN-CART-07 follow-up)',
  GPULinearNetworkConflation:
    'lenses: pack operator, formula, road matching and attribute transfer scenario, directives and records (GN-CONF-02 follow-up)',
  GPUMeshDifferentialOperators:
    'lenses: pack operator, formula, folded mesh distance scenario, directives and records (GN-DEC-01 follow-up)',
  GPUMeshHelmholtzHodge:
    'lenses: pack operator, formula, unequal-area fan projection and residual scenario, directives and records (GN-DEC-01 follow-up)',
  GPUMeshMeasures:
    'lenses: pack operator, formula, outward and reversed tetrahedron and open mesh replay scenario, directives and records (RO-MESH-02 follow-up)',
  GPUMeshSampling:
    'lenses: pack operator, formula, unequal-area mesh to point-cloud scenario, directives and records (RO-MESH-03 follow-up)',
  GPUMeshSimplification:
    'lenses: pack operator, formula, planar and folded mesh collapse scenario, directives and records (RO-MESH-04 follow-up)',
  GPUPointLabelPlacement:
    'lenses: pack operator, formula, scenario, directives and records (GN-CART-01 follow-up)',
  GPUTemporalLabelPlacement:
    'lenses: pack operator, formula, camera replay with competing tiers and depth visibility, directives and records (GN-CART-06 follow-up)',
  GPUPointMinimumSpanningForest:
    'lenses: pack operator, formula, forest and threshold scenarios, directives and records (GN-TOPO-02 follow-up)',
  GPUPoissonDiskSample:
    'lenses: pack operator, formula, scenario, directives and records (GN-FLD-03 follow-up)',
  GPUPoissonDiskSampleElimination:
    'lenses: pack operator, formula, retained candidate indices scenario, directives and records (GN-FLD-03 follow-up)',
  GPURobustFacilityChoice:
    'lenses: pack operator, formula, scenario, directives and records (GN-ROBUST-01 follow-up)',
  GPUFacilityScenarioEvaluation:
    'lenses: pack operator, formula, scenario with distinct objective winners and original IDs, directives and records (GN-ROBUST-01 follow-up)',
  GPUPettittTest: SPATIOTEMPORAL_REVIEW_PENDING,
  GPURasterFalseDiscoveryRateMask: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUConstrainedSingleLinkageRegions: SPATIOTEMPORAL_REVIEW_PENDING,
  GPURedcapSSDRegions:
    'lenses: pack operator, formula, scenario, directives and records (STX-08 follow-up)',
  GPURedcapSSDForestCut:
    'lenses: pack operator, formula, scenario, directives and records (STX-08 follow-up)',
  GPUSinkhornDivergence: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUPointCloudSinkhorn:
    'lenses: pack operator, formula, unequal point-cloud scenario, directives and records (GN-OT-01 follow-up)',
  GPUTransportMorph:
    'lenses: pack operator, formula, point and raster morph scenarios, directives and records (GN-CART-04 follow-up)',
  GPUSparseFacilityLocation:
    'lenses: pack operator, formula, scenario, directives and records (GN-OPT-01 follow-up)',
  GPUSpaceTimeHawkes: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUSpaceTimeKernelDensity: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUSpaceTimeRelativeRisk: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUSpatialEntropy: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUSpatialSampleLocalVariance:
    'lenses: pack operator, formula, realized-stratum scenario, directives and records (PP05 follow-up)',
  GPUContinuousSurveyResponse:
    'lenses: pack operator, formula, same-stratum reserve scenario, directives and records (PP05 follow-up)',
  GPUSpatialSyntheticControl:
    'lenses: pack operator, formula, synthetic-control and spillover DiD scenarios, directives and records (GN-CAUSAL-01 follow-up)',
  GPUSpatialInterferenceSensitivity:
    'lenses: pack operator, formula, exposure-mapping scenario, directives and records (GN-CAUSAL-01 follow-up)',
  GPUTrajectoryConvoys:
    'lenses: pack operator, formula, split-and-reunion scenario, directives and records (RO-MOB-02 follow-up)',
  GPUUtilizationVolumeIsopleths: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUVecchiaFisherScoring: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUVecchiaLogLikelihood: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUVecchiaSpaceTimeLogLikelihood: SPATIOTEMPORAL_REVIEW_PENDING,
  addContiguityOrderCorrelogramRecipe: SPATIOTEMPORAL_REVIEW_PENDING
};
const GPU_NETWORK_PENDING: Readonly<Record<string, string>> = {
  GPUTensorFieldStreetTracing:
    'lenses: pack operator, formula, scenario, directives and records (GN-PROC-02 follow-up)',
  GPUStreetParcelExtraction:
    'lenses: pack operator, formula, parcel and directed-edge provenance scenario, directives and records (GN-PROC-02 follow-up)',
  GPUSyntheticRoadScene:
    'lenses: pack operator, formula, seeded walk and directed-edge ground-truth scenario, directives and records (RO-GEN-01 follow-up)',
  GPUTerrainEdgeCosts:
    'lenses: pack operator, formula, profile and directional walking-cost scenario, directives and records (RO-GEO-02 and RO-NW-04 follow-up)',
  GPUStreetParcelSubdivision:
    'lenses: pack operator, formula, paired child polygons and street-edge provenance scenario, directives and records (GN-PROC-02 follow-up)',
  GPUCapacitatedPMedian:
    'lenses: pack operator, formula, scenario, directives and records (NW05 follow-up)',
  GPUGraphSignalFilter:
    'lenses: pack operator, formula, scenario, directives and records (GN-GSP-01 follow-up)',
  GPUGraphFourier:
    'lenses: pack operator, formula, weighted-path scenario with isolated vertex, directives and records (GN-GSP-01 follow-up)',
  GPUGraphNeuralOperator:
    'lenses: pack operator, formula, directed weighted irregular graph scenario with an isolated vertex, directives and records (GN-NN-05 follow-up)',
  GPUGraphCoarsening:
    'lenses: pack operator, formula, scenario, directives and records (GN-GRAPH-01 follow-up)',
  GPUKernelFlowSmoothing: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUMapMatchedEdgeVolumes: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUNetworkNearestPOIs:
    'lenses: pack operator, formula, scenario, directives and records (GAP-03 follow-up)',
  GPUNetworkCirculation:
    'lenses: pack operator, formula, scenario, directives and records (NW03 follow-up)',
  GPULinkClosureCriticality:
    'lenses: pack operator, formula, directed bridge and parallel-link scenario, directives and records (RO-NW-07 follow-up)',
  GPUNetworkAudit:
    'lenses: pack operator, formula, source-indexed topology issue scenario, directives and records (RO-NW-06 follow-up)',
  GPUNetworkStopTour:
    'lenses: pack operator, formula, directed fixed-end stop-ordering scenario, directives and records (RO-NW-01 follow-up)',
  addNetworkStopTourLegPathRecipe:
    'lenses: pack operator, formula, directed leg with reverse CSR and clipping, directives and records (RO-NW-01 follow-up)',
  GPUTrafficAssignment:
    'lenses: pack operator, formula, directed diamond scenario with parallel arcs and unreachable demand, directives and records (RO-NW-03 follow-up)',
  GPUNetworkDeltaSteppingRouting:
    'lenses: pack operator, formula, batched routing scenario, directives and records (PP-ROUTE-02 follow-up)',
  GPUVehicleRelocation:
    'lenses: pack operator, formula, directed fleet relocation and capacity-blocked scenarios, directives and records (RO-NW-02 follow-up)',
  GPUNetworkPotentialPathArea: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUNetworkTravelTimePercentiles: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUNetworkTraversalAdapter:
    'lenses: pack operator, formula, graph adaptation scenario, directives and records (NW-GA follow-up)',
  GPURiverReaches:
    'lenses: pack operator, formula, branched D8 reach-to-CSR scenario, directives and records (RO-HYD-01 follow-up)',
  GPUStreetStatistics:
    'lenses: pack operator, formula, scenario, directives and records (GAP-03 follow-up)',
  GPUStreetSimplification:
    'lenses: pack operator, formula, scenario, directives and records (GAP-03 follow-up)',
  GPUStreetTurnAngles:
    'lenses: pack operator, formula, scenario, directives and records (GAP-03 follow-up)',
  GPURadiationFlowModel: SPATIOTEMPORAL_REVIEW_PENDING
};
const WEATHER_PENDING =
  'lenses: pack operator, formula, daily reference evapotranspiration scenario comparing two weather stations, directives and records';
const WATER_PENDING =
  'lenses: pack operator, formula, snowmelt and root-zone water balance scenario tracking irrigation thresholds, directives and records';
const SATELLITE_PENDING =
  'lenses: pack operator, formula, matched thermal and vegetation observations across a dry spell, directives and records';
const RIVER_HYDRAULICS_PENDING =
  'lenses: pack operator, formula, sediment mobility scenario across a gravel channel, directives and records';
const WATER_OPTICS_PENDING =
  'lenses: pack operator, formula, shallow coast reflectance and water clarity scenario, directives and records';
const LANDSCAPE_WINDOW_PENDING =
  'lenses: pack operator, formula, local pattern scenario comparing forest masks at two window radii, directives and records';
const RADAR_DEFORMATION_PENDING =
  'lenses: pack operator, formula, paired radar passes over a subsidence field, directives and records';
const GPU_RASTER_PENDING: Readonly<Record<string, string>> = {
  GPURasterPhaseClosure: RADAR_DEFORMATION_PENDING,
  GPURasterInterferometricPrecision: RADAR_DEFORMATION_PENDING,
  GPURasterPhaseDisplacement: RADAR_DEFORMATION_PENDING,
  GPURasterLineOfSightProjection: RADAR_DEFORMATION_PENDING,
  GPURasterEastUpObservation: RADAR_DEFORMATION_PENDING,
  GPURasterEastUpDecomposition: RADAR_DEFORMATION_PENDING,
  GPURasterOpenChannelFlow: RIVER_HYDRAULICS_PENDING,
  GPURasterManningBedShear: RIVER_HYDRAULICS_PENDING,
  GPURasterGrainSettling: RIVER_HYDRAULICS_PENDING,
  GPURasterGrainMobility: RIVER_HYDRAULICS_PENDING,
  GPURasterPlaneBedLoad: RIVER_HYDRAULICS_PENDING,
  GPURasterRouseProfile: RIVER_HYDRAULICS_PENDING,
  GPURasterOpticalBathymetry: WATER_OPTICS_PENDING,
  GPURasterSunGlintCorrection: WATER_OPTICS_PENDING,
  GPURasterDepthInvariantIndex: WATER_OPTICS_PENDING,
  GPURasterWaterTurbidity: WATER_OPTICS_PENDING,
  GPURasterOceanChlorophyll: WATER_OPTICS_PENDING,
  GPURasterDiffuseAttenuation: WATER_OPTICS_PENDING,
  GPURasterForestFragmentation: LANDSCAPE_WINDOW_PENDING,
  GPURasterLocalLacunarity: LANDSCAPE_WINDOW_PENDING,
  GPURasterLandscapeDiversity: LANDSCAPE_WINDOW_PENDING,
  GPURasterMapDisagreement: LANDSCAPE_WINDOW_PENDING,
  GPURasterDailyVaporPressure: WEATHER_PENDING,
  GPURasterDailyExtraterrestrialRadiation: WEATHER_PENDING,
  GPURasterDailySolarRadiation: WEATHER_PENDING,
  GPURasterDailyNetRadiation: WEATHER_PENDING,
  GPURasterPenmanMonteith: WEATHER_PENDING,
  GPURasterHargreaves: WEATHER_PENDING,
  GPURasterPrecipitationPhase: WATER_PENDING,
  GPURasterSnowBalance: WATER_PENDING,
  GPURasterRootZoneCapacity: WATER_PENDING,
  GPURasterCropWaterStress: WATER_PENDING,
  GPURasterRootZoneBalance: WATER_PENDING,
  GPURasterIrrigationDemand: WATER_PENDING,
  GPURasterSurfaceBlackbodyRadiance: SATELLITE_PENDING,
  GPURasterBrightnessTemperature: SATELLITE_PENDING,
  GPURasterVegetationCondition: SATELLITE_PENDING,
  GPURasterTemperatureCondition: SATELLITE_PENDING,
  GPURasterVegetationHealth: SATELLITE_PENDING,
  GPURasterThermalEvapotranspiration: SATELLITE_PENDING,
  GPUBirdsEyeViewFusion:
    'lenses: pack operator, formula, calibrated rig dropout scenario showing occupancy, camera coverage and traversal cost, directives and records (SP-MCAM-04 follow-up)',
  GPUCameraRigFrames:
    'lenses: pack operator, formula, offset-corrected replay scenario with fresh-only batch slots and capture stamps, directives and records (SP-MCAM-01 follow-up)',
  GPUCrossViewPointQuery:
    'lenses: pack operator, formula, calibrated two-view point transfer scenario with occlusion and missing-depth epipolar fallback, directives and records (SP-XVIEW-01 follow-up)',
  GPUDepthReprojection:
    'lenses: pack operator, formula, moving-camera depth carryover scenario showing holes, frame age and fresh-depth overrides, directives and records (SP-PROP-01 follow-up)',
  GPUDepthScaleConsistency:
    'lenses: pack operator, formula, monocular depth alignment scenario with metric landmarks and a frame gap, directives and records (SP-SCALE-01 follow-up)',
  GPUDepthTSDFFusion:
    'lenses: pack operator, formula, calibrated depth frames fusing a plane into one persistent voxel grid, directives and records (PP-MAP-01 follow-up)',
  GPUDepthUnprojection:
    'lenses: pack operator, formula, calibrated range-to-world XYZ scenario retaining source pixel rows, directives and records (PP-GEOM-01 follow-up)',
  GPUEpipolarFeatureSearch:
    'lenses: pack operator, formula, two-view patch matching scenario with a competing peak on the epipolar line, directives and records (SP-XVIEW-01 follow-up)',
  GPUFlorence2:
    'lenses: pack operator, formula, image and caption grounding scenario tracing cached decoding to phrase-labelled pixel boxes, directives and records (SP-GROUND-01 follow-up)',
  GPULoopPoseCorrespondences:
    'lenses: pack operator, formula, LightGlue loop-match scenario pairing candidate depth lifted to world XYZ with current image pixels, directives and records (PP-SLAM-01 follow-up)',
  GPULoopPoseEdge:
    'lenses: pack operator, formula, loop-edge qualification scenario comparing absolute pose fits against inlier and reprojection-cost thresholds, directives and records (PP-SLAM-01 follow-up)',
  GPUNearshoreWaves:
    'lenses: pack operator, formula, plane-beach breaking-wave scenario showing wetting and drying and gauge heights, directives and records (RO-COAST-07 follow-up)',
  GPUObjectPropagation:
    'lenses: pack operator, formula, backward-flow scenario carrying an object box and label mask through a skipped detection, directives and records (SP-PROP-01 follow-up)',
  GPUPerceptionLabelMaskStack:
    'lenses: pack operator, formula, label-to-binary-mask scenario preserving slot zero and excluding background before mask IoU, directives and records (SP-EVAL-01 follow-up)',
  GPUPerceptionMaskLabelStack:
    'lenses: pack operator, formula, overlapping SAM-logit clip scenario resolving slot ties and carrying completeness into 3D tracking, directives and records (SP-TRACK3D-01 follow-up)',
  GPUPerceptionMetrics:
    'lenses: pack operator, formula, paired depth raster scenario comparing metric errors before and after scale alignment, directives and records (SP-EVAL-01 follow-up)',
  GPUPlaceRecognition:
    'lenses: pack operator, formula, keyframe revisit scenario excluding recent frames from cosine top-k retrieval, directives and records (PP-SLAM-01 follow-up)',
  GPUPointAttributeSample:
    'lenses: pack operator, formula, two pixel queries on a MoGe-2 point map showing axial depth and 3D pair distance, directives and records (SP-OBJ3D-01 follow-up)',
  GPUPoseGraphOptimization:
    'lenses: pack operator, formula, drifting odometry loop scenario showing pose correction with the gauge fixed, directives and records (PP-OPT-01 follow-up)',
  GPURigExtrinsicCalibration:
    'lenses: pack operator, formula, overlapping LightGlue camera-pair scenario scaled by a known baseline into camera-to-rig poses, directives and records (SP-MCAM-02 follow-up)',
  GPUSmolVLM:
    'lenses: pack operator, formula, image-question scenario tracing tile-token interleaving through causal prefill and generation, directives and records (SP-VLM-01 follow-up)',
  GPUSmolVLMDecodeStep:
    'lenses: pack operator, formula, cached continuation scenario emitting one token per submission until end of sequence, directives and records (SP-VLM-01 follow-up)',
  GPUSmolVLMFrameTiles:
    'lenses: pack operator, formula, widescreen frame scenario producing ordered local tiles followed by the global tile, directives and records (SP-VIDEO-01 follow-up)',
  GPUTSDFESDF:
    'lenses: pack operator, formula, observed TSDF plane scenario measuring signed metric distance to subvoxel zero crossings, directives and records (PP-MAP-01 follow-up)',
  GPUTextPointing:
    'lenses: pack operator, formula, TinyCLIP text query scenario selecting interior points from overlapping masked detections, directives and records (SP-GROUND-01 follow-up)',
  GPUVideoFrameTensor:
    'lenses: pack operator, formula, timestamped replay crop scenario producing a normalized tensor with its source-coordinate transform, directives and records (SP-VIDEO-01 follow-up)',
  addStationStackRecipe:
    'lenses: pack operator, formula, scenario, directives and records (RO-TS-01 follow-up)',
  GPURPC00BForward:
    'lenses: pack operator, formula, tile-local synthetic pinhole scenario, directives and records (CG-RPC-01 follow-up)',
  addRoadExtractionRecipe:
    'lenses: pack operator, formula, scenario, directives and records (GN-GCV-05 follow-up)',
  GPURoadTilePreparation:
    'lenses: pack operator, formula, tiled probability preparation and stitching scenario, directives and records (GN-GCV-05 follow-up)',
  addPreparedRoadExtractionRecipe:
    'lenses: pack operator, formula, prepared-core trace and stitched routing scenario, directives and records (GN-GCV-05 follow-up)',
  GPURoadEndpointStitching:
    'lenses: pack operator, formula, cross-tile junction scenario, directives and records (GN-GCV-05 follow-up)',
  GPURasterBandCalibration:
    'lenses: pack operator, formula, Sentinel-2 radiometry scenario, directives and records (RO-RS-01 / CG-S2-01 follow-up)',
  GPURasterWindow:
    'lenses: pack operator, formula, decoded-window scenario, directives and records (CG-IO-01 follow-up)',
  GPURasterMosaic:
    'lenses: pack operator, formula, scenario, directives and records (GN-GCV-14 follow-up)',
  GPURasterTopographicCorrection:
    'lenses: pack operator, formula, corrected red and NIR to SAVI scenario, directives and records (RO-RS-04 follow-up)',
  GPURasterOrthorectification:
    'lenses: pack operator, formula, tilted-camera DEM and signed geoid scenario, directives and records (CG-RPC-01 follow-up)',
  addRasterStackAlignmentRecipe:
    'lenses: pack recipe, band-kind alignment and clip replay scenario, directives and records (RO-RS-05 follow-up)',
  GPUInstanceDeduplication:
    'lenses: pack operator, formula, scenario, directives and records (GN-GCV-13 follow-up)',
  GPURasterDiffusion:
    'lenses: pack operator, formula, scenario, directives and records (GN-SIM-01 follow-up)',
  GPUAcousticWaveField:
    'lenses: pack operator, formula, scenario, directives and records (GN-WAV-02 follow-up)',
  GPURasterSpectralPoisson:
    'lenses: pack operator, formula, scenario, directives and records (GN-MG-02 follow-up)',
  GPURasterTerrainWind:
    'lenses: pack operator, formula, periodic wind-to-tracer scenario, directives and records (RO-SIM-01 follow-up)',
  GPUViewFactorHits:
    'lenses: pack operator, formula, canyon scenario, directives and records (GN-RAY-03 follow-up)',
  GPURadiositySolve:
    'lenses: pack operator, formula, diffuse exchange scenario, directives and records (GN-RAY-03 follow-up)',
  GPURasterFireSpread:
    'lenses: pack operator, formula, scenario, directives and records (GN-SIM-03 follow-up)',
  GPURasterFireSpreadEnsemble:
    'lenses: pack operator, formula, Parallel Worlds scenario, directives and records (GN-TWIN-01 follow-up)',
  GPURasterFireFuel:
    'lenses: pack operator, formula, fuel-to-arrival scenario, directives and records (GN-SIM-03 follow-up)',
  GPURasterTravelTime:
    'lenses: pack operator, formula, scenario, directives and records (GN-FLD-04 follow-up)',
  GPUSplineTrajectoryFit:
    'lenses: pack operator, formula, corridor scenario, directives and records (PP-MP-02 follow-up)',
  GPUCrowdSimulation:
    'lenses: pack operator, formula, scenario, directives and records (GN-SIM-04 follow-up)',
  GPUMPPIController:
    'lenses: pack operator, formula, obstacle-course rollout prefixes, normalized weights, effective support and all-inadmissible status (PP-MP-01 follow-up)',
  GPUReactionDiffusion:
    'lenses: pack operator, formula, scenario, directives and records (GN-SIM-05 follow-up)',
  GPURasterCellularAutomaton:
    'lenses: pack operator, formula, scenario, directives and records (GN-SIM-01 cellular follow-up)',
  GPUWaveFunctionCollapse:
    'lenses: pack operator, formula, scenario, directives and records (GN-PROC-03 follow-up)',
  GPUWaveFunctionCollapsePropagation:
    'lenses: pack operator, formula, scenario, directives and records (GN-PROC-03 follow-up)',
  GPUNeuralCellularAutomaton:
    'lenses: pack operator, formula, scenario, directives and records (GN-NCA-01 follow-up)',
  GPUPhysarumNetwork:
    'lenses: pack operator, formula, scenario, directives and records (GN-SIM-05 Physarum follow-up)',
  addPhysarumTrailNetworkRecipe:
    'lenses: pack operator, formula, scenario, directives and records (GN-SIM-05 trail network follow-up)',
  GPUSignedDistanceField:
    'lenses: pack operator, formula, scenario, directives and records (GN-FLD-01 follow-up)',
  GPUVolumeOccupancyFusion:
    'lenses: pack operator, formula, signed log-odds slice composed with occupancy frontiers, directives and records (PP-MAP-01 dense occupancy follow-up)',
  GPUVolumeVoxelization:
    'lenses: pack operator, formula, scenario, directives and records (GN-FLD-05 follow-up)',
  GPUSemanticVoxelFusion:
    'lenses: pack operator, formula, calibrated axial-depth fusion scenario, directives and records (PP-SEM-01 and PP-SEG-06 follow-up)',
  GPUWeightedVoronoiField:
    'lenses: pack operator, formula, scenario, directives and records (GN-FLD-12 follow-up)',
  GPUScalarFieldPersistence:
    'lenses: pack operator, formula, scenario, directives and records (GN-TOPO-01 follow-up)',
  GPUContourBoxplot:
    'lenses: pack operator, formula, scenario, directives and records (GN-TOPO-04 follow-up)',
  addContourBoxplotVectorRecipe:
    'lenses: pack recipe, formula, common-support median and uncertainty band polygon scenario, directives and records (GN-TOPO-04 follow-up)',
  GPUWaveRefraction:
    'lenses: pack operator, formula, refracting shoal and flux scenario, directives and records (RO-COAST-02 follow-up)',
  GPUWaveBreaking:
    'lenses: pack operator, formula, depth-limited breaking of combined wave trains scenario, directives and records (RO-COAST-02 follow-up)',
  GPUSurfZoneMetrics:
    'lenses: pack operator, formula, beach slope and breaker metrics scenario, directives and records (RO-COAST-02 follow-up)',
  GPUWaveKinematicBathymetry:
    'lenses: pack operator, formula, paired wave images and depth inversion scenario, directives and records (RO-COAST-02 follow-up)',
  GPUSegmentationTopologyCleanup:
    'lenses: pack operator, formula, scenario, directives and records (GN-TOPO-03 follow-up)',
  GPUTiledSegmentationTopologyCleanup:
    'lenses: pack operator, formula, four-core segmentation scenario, directives and records (GN-SEAM-01 and GN-TOPO-03 follow-up)',
  GPURasterConnectedComponents:
    'lenses: pack operator, formula, scenario, directives and records (GN-FLD-09 follow-up)',
  GPURasterSuperpixels:
    'lenses: pack operator, formula, aligned two-compactness stripe scenario with separate validity, directives and records (PP-SEG-04 follow-up)',
  addRasterObjectClassificationRecipe:
    'lenses: pack recipe, sparse-segment feature and class polygon scenario, directives and records (RO-RS-06 follow-up)',
  GPURasterOccupancyFrontiers:
    'lenses: pack operator, formula, sealed pocket and connected frontier scenario with equivalent categorical and signed log-odds inputs, directives and records (PP-EXP-01 follow-up)',
  GPUTileSeamReconciliation:
    'lenses: pack operator, formula, four-tile checkerboard scenario, directives and records (GN-SEAM-01 follow-up)',
  GPURasterWatershedSeamEvidence:
    'lenses: pack operator, formula, two marked tiles with matching and conflicting keys, directives and records (GN-SEAM-01 follow-up)',
  GPURasterMaskPolygons:
    'lenses: pack operator, formula, scenario, directives and records (GN-GCV-11 follow-up)',
  GPUPolygonAttributeBurn:
    'lenses: pack operator, formula, overlapping footprints with a hole and valid zero, directives and records (RO-RS-02 follow-up)',
  GPURasterToPoints:
    'lenses: pack operator, formula, masked affine tile with bounded point capacity, directives and records (RO-RS-02 follow-up)',
  GPURasterZonalDistribution:
    'lenses: pack operator, formula, whole-cell histogram scenario, directives and records (GAP-02 follow-up)',
  GPURasterWindowReduction:
    'lenses: pack operator, formula, owned-core histogram with nodata halo, directives and records (CG-OOC-01 follow-up)',
  RasterWindowExecution:
    'lenses: pack operator, formula, ordered fold across ragged windows, directives and records (CG-OOC-01 follow-up)',
  GPURasterQualityMask:
    'lenses: pack operator, formula, QA bit-mask scenario, directives and records (GAP-02 follow-up)',
  GPURasterSkeletonNetwork:
    'lenses: pack operator, formula, scenario, directives and records (GN-GCV-12 follow-up)',
  GPURasterStructureTensor:
    'lenses: pack operator, formula, scenario, directives and records (GN-RS-01 follow-up)',
  GPURasterBackscatter:
    'lenses: pack operator, formula, masked intensity and dB scenario, directives and records (RO-SAR-01 follow-up)',
  GPURasterLeeSpeckleFilter:
    'lenses: pack operator, formula, fixed-look and masked window scenario, directives and records (RO-SAR-01 follow-up)',
  GPUTesseraRadarPack:
    'lenses: pack operator, formula, masked orbit packing scenario, directives and records (RO-SAR-01 follow-up)',
  GPUGalileoRadarNormalize:
    'lenses: pack operator, formula, VV and VH normalization scenario, directives and records (RO-SAR-01 follow-up)',
  GPURasterCurvilinearConservativeRemapping:
    'lenses: pack operator, formula, masked slanted-grid scenario, directives and records (RS03 follow-up)',
  GPURasterDenseDisplacement:
    'lenses: pack operator, formula, shifted raster-pair scenario, directives and records (GN-RS-02 follow-up)',
  GPURasterSimilarityRegistration:
    'lenses: pack operator, formula, scenario, directives and records (GN-RS-03 follow-up)',
  GPURasterInterferometricCoherence:
    'lenses: pack operator, formula, masked complex-pair scenario, directives and records (RO-SAR-02 follow-up)',
  GPURasterGCPWarp:
    'lenses: pack operator, formula, sheared-grid scenario with a withheld control and destination replay, directives and records (CG-RPC-03 follow-up)',
  GPURasterPansharpen:
    'lenses: pack operator, formula, reduced-resolution scenario, directives and records (GN-RS-04 follow-up)',
  GPURasterDarkObjectCorrection:
    'lenses: pack operator, formula, calibration and two-band haze-to-NBR scenario with path reflectance and validity, directives and records (CG-S2-02 follow-up)',
  GPURasterEndmemberDiscovery:
    'lenses: pack operator, formula, candidate tile scenario, directives and records (RS10 follow-up)',
  GPURasterSpectralISRA:
    'lenses: pack operator, formula, supplied-endmember scenario, directives and records (RS10 follow-up)',
  GPURasterSpectralNMF:
    'lenses: pack operator, formula, two-factor tile scenario, directives and records (RS10 follow-up)',
  GPURasterSpectralClassification:
    'lenses: pack operator, formula, labelled-zone scenario comparing distance and angle, directives and records (RO-RS-01 follow-up)',
  GPURasterFillProvenance:
    'lenses: pack operator, formula, scenario, directives and records (GN-INP-01 follow-up)',
  GPUVolumeIsosurface:
    'lenses: pack operator, formula, scenario, directives and records (GN-FLD-02 follow-up)',
  GPUVolumeGradient:
    'lenses: pack operator, formula, analytic quadratic and short-axis scenarios with masked edge coverage, directives and records (GN-VIS-01 follow-up)',
  GPUEmptySpaceSkipField:
    'lenses: pack operator, formula, line-of-sight scenario, directives and records (GN-FLD-06 follow-up)',
  GPUNestedEmptySpaceSkipTraversal:
    'lenses: pack operator, formula, corner-hit and residency replay scenario, directives and records (GN-FLD-06 follow-up)',
  GPULabelSurfaceNets:
    'lenses: pack operator, formula, closed-ball and three-material scenarios, directives and records (GN-FLD-07 follow-up)',
  GPUVectorFieldTopology:
    'lenses: pack operator, formula, scenario, directives and records (GN-VIS-04 follow-up)',
  GPUTensorFieldEigen:
    'lenses: pack operator, formula, scenario, directives and records (GN-VIS-03 follow-up)',
  GPUFiniteTimeLyapunovExponent: SPATIOTEMPORAL_REVIEW_PENDING,
  GPULagrangianFlowMap: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUFlowPathlines:
    'lenses: pack operator, formula, time-sliced flow scenario, directives and records (GN-VIS-02 follow-up)',
  GPUFlowRibbonFrames:
    'lenses: pack operator, formula, helical ribbon scenario, directives and records (GN-VIS-02 follow-up)',
  GPUDifferentiableFieldSampling:
    'lenses: pack operator, Jacobian formula, signed affine field scenario, directives and records (GN-DIFF-01 follow-up)',
  GPUFlowParameterInverse:
    'lenses: pack operator, scalar fit formula, backtracking scenario, directives and records (GN-DIFF-01 follow-up)',
  GPULagrangianVortexBoundaries:
    'lenses: pack operator, formula, double-gyre scenario, directives and records (GN-LAG-03 follow-up)',
  GPUVariationalHyperbolicLCS:
    'lenses: pack operator, formula, analytic ridge scenario, directives and records (GN-LAG-04 follow-up)',
  GPUResidenceTime:
    'lenses: pack operator, formula, masked reversal scenario, directives and records (GN-LAG-01 follow-up)',
  GPUParticleFootprint:
    'lenses: pack operator, source-receptor formula, rotating-current scenario, directives and records (GN-LAG-05 follow-up)',
  GPURasterBFASTMonitor: SPATIOTEMPORAL_REVIEW_PENDING,
  GPURasterBFASTBreakpoints: SPATIOTEMPORAL_REVIEW_PENDING,
  GPURasterBestAvailablePixel: SPATIOTEMPORAL_REVIEW_PENDING,
  GPURasterCOLDMonitor: SPATIOTEMPORAL_REVIEW_PENDING,
  GPURasterClimateAnomaly: SPATIOTEMPORAL_REVIEW_PENDING,
  GPURasterClimateRunAccumulator: SPATIOTEMPORAL_REVIEW_PENDING,
  GPURasterEOFProjection: SPATIOTEMPORAL_REVIEW_PENDING,
  GPURasterOpticalFlow:
    'lenses: pack operator, formula, image-pair scenario, directives and records (GN-NN-10 follow-up)',
  GPURasterMaskWarp:
    'lenses: pack operator, inverse-warp formula, two-instance translation scenario with background and occlusion, directives and records (PP-SEG-05 follow-up)',
  GPURasterSceneFlow:
    'lenses: pack operator, formula, integer-centered calibrated moving-foreground scenario and captured records (PP-DYN-01 follow-up)',
  GPUVideoPointTracking:
    'lenses: pack operator, formula, offline clip scenario, directives and records (GN-NN-24 follow-up)',
  GPURasterMonocularDepth:
    'lenses: pack operator, formula, scenario, directives and records (GN-NN-11 follow-up)',
  GPUImageMultiviewDepth:
    'lenses: pack operator, formula, multiview RGB and calibrated camera conditioning scenario, directives and records (GN-NN-16 follow-up)',
  GPUImagePlaneSweepDepth:
    'lenses: pack operator, formula, calibrated stereo scenario with nonadjacent ambiguity, directives and records (PP-RECON-01 follow-up)',
  GPUTwoViewTriangulation:
    'lenses: pack operator, formula, integer-centered known-pose stereo scenario, directives and records (PP-GEOM-01 and PP-SFM-01 follow-up)',
  GPUImageSegmentAnything:
    'lenses: pack operator, formula, encode and decode scenarios, directives and records (GN-NN-12 follow-up)',
  GPUImageSegmentAnything2:
    'lenses: pack operator, formula, encode and decode scenarios, directives and records (GN-NN-25 follow-up)',
  GPUVideoSegmentAnything2:
    'lenses: pack operator, formula, initialize and track scenario with ordered-frame refusal and retry, directives and records (GN-NN-25 follow-up)',
  GPUVideoSegmentAnything:
    'lenses: pack operator, formula, ordered-frame segmentation scenario, directives and records (GN-NN-18 follow-up)',
  addPromptExtractionImageRecipe:
    'lenses: pack operator, formula, image-cache scenario, directives and records (GN-GCV-03 follow-up)',
  addPromptExtractionRecipe:
    'lenses: pack operator, formula, cached click and box replay scenario, directives and records (GN-GCV-03 follow-up)',
  addInstanceSegmentationRecipe:
    'lenses: pack recipe, tile-seam scenario, directives and records (GN-GCV-02 follow-up)',
  GPUTinyCLIPEncoder:
    'lenses: pack operator, text and RGB tower scenario, directives and records (GN-NN-19 follow-up)',
  GPUTinyCLIPDetectionSelection:
    'lenses: pack operator, compact score and object ID scenario, directives and records (GN-NN-19 follow-up)',
  addTinyCLIPPromptExtractionRecipe:
    'lenses: pack recipe, text-selected mask and object lineage scenario, directives and records (GN-GCV-03 follow-up)',
  GPUImageFeatureMatch:
    'lenses: pack operator, formula, image-pair scenario, directives and records (GN-NN-13 follow-up)',
  GPUImageFeatureMatchLightGlue:
    'lenses: pack operator, formula, image-pair scenario, directives and records (GN-RIGI-06 follow-up)',
  GPUKeyframeSelection:
    'lenses: pack operator, formula, calibrated tracks and world-to-camera poses, directives and records (PP-SLAM-01 follow-up)',
  GPUDepthOdometry:
    'lenses: pack operator, formula, matched pixels and axial depth yielding a world-to-camera path, directives and records (PP-LOC-01 follow-up)',
  GPUImageGeometryEstimate:
    'lenses: pack operator, formula, image and camera scenario, directives and records (GN-NN-14 follow-up)',
  GPUImageHeightSurface:
    'lenses: pack operator, formula, nadir and oblique scenarios, directives and records (GN-GCV-04 follow-up)',
  GPURasterSpatialSuperResolution:
    'lenses: pack operator, formula, raster refinement and reference scenarios, directives and records (GN-GCV-08 follow-up)',
  GPUImageDenseFeatures:
    'lenses: pack operator, formula, RGB feature scenario, directives and records (GN-NN-15 follow-up)',
  GPUImageObjectDetection:
    'lenses: pack operator, formula, detection scenario, directives and records (GN-NN-26 follow-up)',
  GPUDFineObjectDetectionHead:
    'lenses: pack operator, formula, decoder-tensor detection scenario, directives and records (GN-NN-26 follow-up)',
  GPUModelTensorInput:
    'lenses: pack operator, formula, prepare/infer/restore scenario, directives and records (GN-GCV-24 follow-up)',
  GPUModelTensorOutput:
    'lenses: pack operator, formula, prepare/infer/restore scenario, directives and records (GN-GCV-09 follow-up)',
  GPUModelMaskDecoder:
    'lenses: pack operator, formula, translated logit tile and confidence cutoff scenario, directives and records (PP-SEG-03 follow-up)',
  GPUTiledInference:
    'lenses: pack operator, formula, tile overlap scenario, directives and records (GN-GCV-10 follow-up)',
  GPURasterCloudMask:
    'lenses: pack operator, formula, optical cloud-mask scenario, directives and records (GN-NN-27 follow-up)',
  GPUImageSkyline:
    'lenses: pack operator, formula, photo scenario, directives and records (GN-RIGI-01 follow-up)',
  GPUImageSkySegmentation:
    'lenses: pack operator, formula, photo scenario, directives and records (GN-RIGI-02 follow-up)',
  GPURasterGuidedFilter:
    'lenses: pack operator, formula, filter scenario, directives and records (GN-RIGI-02 follow-up)',
  GPUImageHazeFit:
    'lenses: pack operator, formula, aligned color and range scenario, directives and records (GN-RIGI-09 follow-up)',
  GPUTesseraNanoEncoder:
    'lenses: pack operator, formula, scenario, directives and records (GN-NN-06 follow-up)',
  GPURasterPrithviEncoder:
    'lenses: pack operator, formula, temporal HLS scenario, directives and records (GN-NN-23 follow-up)',
  GPURasterGalileoEncoder:
    'lenses: pack operator, formula, multimodal tile scenario, directives and records (GN-NN-22 follow-up)',
  GPUFourierNeuralOperator:
    'lenses: pack operator, formula, periodic inference scenario, directives and records (GN-NN-05 follow-up)',
  GPURasterBlockCodec:
    'lenses: pack operator, formula, compression and reconstruction scenarios, directives and records (GN-COMP-02 follow-up)',
  GPURasterWaveletTransform:
    'lenses: pack operator, formula, decomposition and reconstruction scenarios, directives and records (GN-WAV-01 follow-up)',
  GPURasterTemporalWaveletTransform:
    'lenses: pack operator, formula, odd frame-stack decomposition and reconstruction scenario, directives and records (GN-WAV-01 follow-up)',
  GPURasterBlockCompressedStatistics:
    'lenses: pack operator, formula, compressed zonal, focal and bilinear scenarios, directives and records (GN-COMP-01 follow-up)',
  GPUAnalysisAwareCodecSelection:
    'lenses: pack operator, formula, downstream statistic and classification scenarios, directives and records (GN-TASK-01 follow-up)',
  GPURasterNeuralField:
    'lenses: pack operator, formula, fit and decode scenarios, directives and records (GN-NN-02 follow-up)',
  GPURasterNeuralTileCodec:
    'lenses: pack operator, formula, rate–distortion scenarios, directives and records (GN-NN-03 follow-up)',
  GPURepresentationErrorReport:
    'lenses: pack operator, formula, compression and reconstruction scenarios, directives and records (GN-NN-09 follow-up)',
  GPURasterPredictionConfidence:
    'lenses: pack operator, formula, scenario, directives and records (GN-GCV-15 follow-up)',
  GPURasterGaussianExceedance:
    'lenses: pack operator, formula, replayed threshold and calibration scenario, directives and records (RO-UNC-01 follow-up)',
  GPURasterChangeSignificance:
    'lenses: pack operator, formula, replayed covariance and calibration scenario, directives and records (RO-UNC-01 follow-up)',
  GPURasterEmbeddingTrajectory:
    'lenses: pack operator, formula, scenario, directives and records (EMB-03 follow-up)',
  GPURasterEmbeddingAnomaly:
    'lenses: pack operator, formula, scenario, directives and records (EMB-04 follow-up)',
  GPURasterEmbeddingChange: SPATIOTEMPORAL_REVIEW_PENDING,
  GPURasterEmbeddingChangeClassifier:
    'lenses: pack operator, formula, scenario, directives and records (GN-GCV-06 follow-up)',
  GPURasterEmbeddingCovariance: SPATIOTEMPORAL_REVIEW_PENDING,
  GPURasterEmbeddingDequantize: SPATIOTEMPORAL_REVIEW_PENDING,
  GPUEmbeddingFewShotClassifier:
    'lenses: live map correction and suggestion inspection use FewShotMapCorrectionLens; pack operator, formula, recorded scenario, directives and records remain pending (GN-GCV-21)',
  GPURasterEmbeddingKNearestClassifier: SPATIOTEMPORAL_REVIEW_PENDING,
  // These existing adapters previously exposed only addToGraph; getCommandNodes discovery now
  // includes them. They have no family scenario yet, rather than silently counting as covered.
  GPURasterEmbeddingKMeans:
    'lenses: pack operator, formula, scenario, directives and records (existing raster embedding adapter)',
  GPURasterEmbeddingNearestPixels:
    'lenses: pack operator, formula, scenario, directives and records (existing raster embedding adapter)',
  GPURasterEmbeddingLinearProbe: SPATIOTEMPORAL_REVIEW_PENDING,
  GPURasterEmbeddingHead:
    'lenses: pack operator, formula, inference and fit scenarios, directives and records (GN-GCV-01 and GN-GCV-07 follow-up)',
  GPURasterTrainingSamples:
    'lenses: pack operator, formula, blocked patch sampling scenario, directives and records (RO-NN-01 follow-up)',
  GPURasterTrainingFold:
    'lenses: pack operator, formula, buffered holdout scenario, directives and records (RO-NN-01 follow-up)',
  GPURasterEmbeddingProjection: SPATIOTEMPORAL_REVIEW_PENDING,
  GPURasterEmbeddingPyramidLevel: SPATIOTEMPORAL_REVIEW_PENDING,
  GPURasterEmbeddingSimilarity: SPATIOTEMPORAL_REVIEW_PENDING,
  GPURasterEmbeddingZoneMean: SPATIOTEMPORAL_REVIEW_PENDING,
  GPURasterGeometricMedianComposite: SPATIOTEMPORAL_REVIEW_PENDING,
  GPURasterHANTS: SPATIOTEMPORAL_REVIEW_PENDING,
  GPURasterHarmonicRegression: SPATIOTEMPORAL_REVIEW_PENDING,
  GPURasterLaggedCorrelation: SPATIOTEMPORAL_REVIEW_PENDING,
  GPURasterMedoidComposite: SPATIOTEMPORAL_REVIEW_PENDING,
  GPURasterPhenologyMetrics: SPATIOTEMPORAL_REVIEW_PENDING,
  GPURasterRollingMean: SPATIOTEMPORAL_REVIEW_PENDING,
  GPURasterSnapshotCovariance: SPATIOTEMPORAL_REVIEW_PENDING,
  GPURasterStandardizedIndex: SPATIOTEMPORAL_REVIEW_PENDING,
  GPURasterStandardizedIndexCalibration: SPATIOTEMPORAL_REVIEW_PENDING,
  GPURasterStreamingAccumulator: SPATIOTEMPORAL_REVIEW_PENDING,
  GPURasterTemporalResample: SPATIOTEMPORAL_REVIEW_PENDING,
  GPURasterWhittakerSmoother: SPATIOTEMPORAL_REVIEW_PENDING
};
const GPU_TERRAIN_PENDING: Readonly<Record<string, string>> = {
  addPointCloudTreeCrownsRecipe:
    'lenses: pack recipe, synthetic canopy and point-label scenario, directives and records (RO-PC-04 follow-up)',
  GPUForcingSchedule:
    'lenses: pack operator, formula, rainfall schedule scenario, directives and records (RO-SIM-02 follow-up)',
  GPUIncrementalTerrainCastShadow:
    'lenses: pack operator, formula, cross-tile edit scenario, directives and records (GN-STEER-01 follow-up)',
  GPUVirtualDepthCamera:
    'lenses: pack operator, formula, scenario, directives and records (GN-SENS-01 follow-up)',
  GPUMeanRadiantTemperature:
    'lenses: pack operator, formula, scenario, directives and records (GN-RAY-02 follow-up)',
  addMeanRadiantTemperatureRecipe:
    'lenses: pack operator, scenario, directives and records (GN-RAY-02 follow-up)',
  addRoofStatisticsRecipe:
    'lenses: pack operator, courtyard and missing-roof scenario, directives and records (RO-TER-04 follow-up)',
  addUrbanSunJourneyRecipe:
    'lenses: pack recipe, weighted daylight scenario, directives and records (RO-JRN-07 follow-up)',
  addUrbanSurfaceRecipe:
    'lenses: pack operator, courtyard and canopy scenario, directives and records (RO-TER-02 follow-up)',
  TerrainPagedDepressionFill:
    'lenses: pack operator, cross-tile spill scenario, directives and records (TE06 follow-up)',
  TerrainPagedBranchingFlow:
    'lenses: pack operator, split-and-rejoin basin scenario, directives and records (TE06 follow-up)',
  TerrainPagedD8Accumulation:
    'lenses: pack operator, D8 tile re-entry scenario, directives and records (TE06-ACCUM-PAGING follow-up)',
  GPUViewshedCoveragePlacement:
    'lenses: pack operator, formula, scenario, directives and records (GN-SENS-02 follow-up)',
  addViewshedCoverageMasksRecipe:
    'lenses: pack operator, scenario, directives and records (GN-SENS-02 follow-up)',
  GPUPhotoTerrainDrape:
    'lenses: pack operator, formula, scenario, directives and records (GN-RIGI-07 follow-up)',
  GPURasterInfiltration:
    'lenses: pack operator, formula, scenario, directives and records (GN-SIM-06 follow-up)',
  GPURasterInundationRecord:
    'lenses: pack operator, formula, scenario, directives and records (GN-ENV-03 follow-up)',
  GPURasterTracerTransport:
    'lenses: pack operator, formula, scenario, directives and records (GN-ENV-02 follow-up)',
  GPUSkylineCameraPose:
    'lenses: pack operator, formula, scenario, directives and records (GN-RIGI-04 follow-up)',
  GPUSkyVisibilityDilution:
    'lenses: pack operator, formula, scenario, directives and records (GN-RF-03 follow-up)',
  GPUTerrainAdaptiveMesh:
    'lenses: pack operator, formula, scenario, directives and records (GN-FLD-11 follow-up)',
  GPUTerrainCameraRangeImage:
    'lenses: pack operator, formula, scenario, directives and records (GN-RIGI-03 follow-up)',
  GPUTerrainHydraulicErosion:
    'lenses: pack operator, formula, scenario, directives and records (GN-PROC-01 follow-up)',
  GPUTerrainNoisePropagation:
    'lenses: pack operator, formula, scenario, directives and records (GN-AUD-01 follow-up)',
  GPUTerrainRadioCoverage:
    'lenses: pack operator, formula, scenario, directives and records (GN-RF-01 follow-up)',
  GPUTerrainSedimentTransport:
    'lenses: pack operator, formula, scenario, directives and records (GN-ENV-01 follow-up)',
  GPUTerrainDEMDifference:
    'lenses: pack operator, formula, fractional cut and fill scenario, directives and records (RO-TER-01 follow-up)',
  GPUTerrainRockfallEnsemble:
    'lenses: pack operator, formula, scenario, directives and records (GN-TWIN-02 follow-up)',
  GPUTerrainSlopeStability:
    'lenses: pack operator, formula, dry and saturated scenarios, directives and records (RO-TER-03 follow-up)',
  GPUTerrainPourPointSnap:
    'lenses: pack operator, formula, scenario, directives and records (GAP-02 follow-up)',
  GPUTerrainStreamPowerErosion:
    'lenses: pack operator, formula, scenario, directives and records (GN-PROC-05 follow-up)',
  GPUTerrainSurfaceRunoff:
    'lenses: pack operator, formula, scenario, directives and records (GN-SIM-02 follow-up)',
  addTerrainStaticInundationRecipe:
    'lenses: pack recipe, levee basin and HAND profile scenarios, directives and records (RO-HYD-02 follow-up)',
  GPUTerrainRunoffMultilevelMonteCarlo:
    'lenses: pack operator, paired storage scenario, native ledgers, directives and records (GN-MF-01 follow-up)',
  GPUTerrainRunoffEnsemble:
    'lenses: pack operator, runoff worlds, accepted depth exceedance, directives and records (GN-TWIN-01 follow-up)',
  GPUTerrainShallowWaterRunoff:
    'lenses: pack operator, formula, still-water, wet-front and rollback scenarios, directives and records (GN-SIM-02 and GN-ADAPT-02 follow-up)',
  GPUVegetationStandModel:
    'lenses: pack operator, formula, scenario, directives and records (GN-PROC-04 follow-up)',
  GPUTerrainTraversabilityCost:
    'lenses: pack operator, formula, scenario, directives and records (GN-TRAV-01 follow-up)'
};

const BLOCKED_SPLAT_TRANSPORT_PENDING = {
  GPUSplatBlockedTransportMorph:
    'lenses: pack operator, formula, scenario, directives and records (GN-SPL-03 follow-up)'
};
const SPLAT_TRAINING_PROJECTION_PENDING = {
  GPUSplatTrainingProjection:
    'lenses: pack operator, formula, image-loss scenario, directives and records (SPL-08 follow-up)',
  GPUSplatTrainingProjectionAdjoint:
    'lenses: pack operator, formula, 3D and camera gradient readbacks, directives and records (SPL-08 follow-up)'
};

/**
 * Entries whose coordinators declared lens coverage complete. Wave-2 coordinators append their entry here
 * when their docs, pack and scenarios are in place; from then on every check below is enforced for it.
 */
export const COVERED_ENTRIES: readonly CoveredEntry[] = [
  {
    entry: 'analysis-core-ensemble-kalman',
    barrel: 'modules/analysis/src/analysis-core/ensemble-kalman/index.ts',
    docs: ['docs/api/analysis-core/ensemble-kalman-filter.md'],
    loadPack: async () => ({id: 'analysis-core-ensemble-kalman', operators: {}}),
    pending: {
      GPUEnsembleKalmanFilter:
        'lenses: pack operator, formula, scenario, directives and records (GN-DA-01 follow-up)',
      GPUParticleFilterLocalization:
        'lenses: pack operator, formula, landmark-range scenario, directives and records (PP-LOC-02 follow-up)'
    }
  },
  {
    entry: 'splat-transport-morph',
    barrel: 'modules/analysis/src/splat-analysis/transport-morph/index.ts',
    docs: ['docs/api/splat-analysis.md'],
    loadPack: async () => ({id: 'splat-transport-morph', operators: {}}),
    pending: {
      GPUSplatTransportMorph:
        'lenses: pack operator, formula, scenario, directives and records (GN-SPL-03 follow-up)',
      ...BLOCKED_SPLAT_TRANSPORT_PENDING
    }
  },
  {
    entry: 'splat-triplet',
    barrel: 'modules/analysis/src/splat-analysis/operations/splat-triplet/index.ts',
    docs: ['docs/api/splat-analysis.md'],
    loadPack: async () => ({id: 'splat-triplet', operators: {}}),
    pending: {
      GPUSplatToTriplet:
        'lenses: pack operator, axis selection formula, synthetic deformation scenario, directives and records (GN-SPL-09 follow-up)',
      GPUSplatFromTriplet:
        'lenses: pack operator, orthogonalized covariance formula, synthetic deformation scenario, directives and records (GN-SPL-09 follow-up)'
    }
  },
  {
    entry: 'splat-blocked-transport-morph',
    barrel: 'modules/analysis/src/splat-analysis/transport-morph/blocked/index.ts',
    docs: ['docs/api/splat-analysis.md'],
    loadPack: async () => ({id: 'splat-blocked-transport-morph', operators: {}}),
    pending: BLOCKED_SPLAT_TRANSPORT_PENDING
  },
  {
    entry: 'splat-semantic-components',
    barrel: 'modules/analysis/src/splat-analysis/feature-lifting/semantic-components/index.ts',
    docs: ['docs/api/splat-analysis.md'],
    loadPack: async () => ({id: 'splat-semantic-components', operators: {}}),
    pending: {
      GPUSplatSemanticComponents:
        'lenses: pack operator, formula, grouping scenario, directives and records (GN-SPL-02 follow-up)'
    }
  },
  {
    entry: 'analysis-core-active-sets',
    barrel: 'modules/analysis/src/analysis-core/active-set/index.ts',
    docs: ['docs/api/analysis-core/active-sets.md'],
    loadPack: async () => ({id: 'analysis-core-active-sets', operators: {}}),
    pending: {
      GPUActiveSet:
        'lenses: pack operator, formula, mask and truncated-prefix scenario, directives and records (GN-ADAPT-01 follow-up)',
      GPUActiveSetPropagation:
        'lenses: pack operator, formula, sparse and adaptive frontier scenarios, directives and records (GN-ADAPT-01 follow-up)'
    }
  },
  {
    entry: 'analysis-core',
    barrel: 'modules/analysis/src/analysis-core/certified-decision/index.ts',
    docs: ['docs/api/analysis-core/certified-decision.md'],
    loadPack: async () => ({id: 'analysis-core', operators: {}}),
    pending: {
      GPUCertifiedDecision:
        'lenses: pack operator, formula, scenario, directives and records (GN-RIGI-11 follow-up)'
    }
  },
  {
    entry: 'geospatial-analysis',
    barrel: 'modules/analysis/src/geospatial-analysis/a5-cells/index.ts',
    docs: ['docs/api/geospatial.md'],
    loadPack: async () => ({id: 'geospatial-analysis', operators: {}}),
    pending: {
      GPUA5PointToCell:
        'lenses: pack operator, formula, scenario, directives and records (RTS-08 follow-up)',
      GPUA5CellAggregation:
        'lenses: pack operator, formula, scenario, directives and records (RTS-08 follow-up)'
    }
  },
  {
    entry: 'gpu-dataframe',
    barrel: 'modules/analysis/src/dataframe-analysis/index.ts',
    docs: ['docs/api/gpu-dataframe-analysis.md', 'docs/api/variable-standardization.md'],
    loadPack: async () =>
      (await import('../../src/gpu-dataframe/computation-pack/pack')).createDataFramePackData(),
    exempt: {
      GPUWideNumericScan:
        'Low-level word-phase executor shared by exact aggregates and narrowing diagnostics; the domain contracts are documented in reused-analysis-preparation.md.'
    },
    pending: GPU_DATAFRAME_PENDING
  },
  {
    entry: 'gpu-spatial-analysis',
    barrel: 'modules/analysis/src/gpu-spatial-analysis/index.ts',
    docs: ['docs/api/gpu-spatial-analysis'],
    requireVariableKinds: true,
    // These three chunked weights variants share the demonstrated whole-CSR computation.
    // Chunked algebra has its own row-local subgraph scenario.
    familyScenarios: {
      addBuildingTessellationReferenceRecipe: {
        scenarioId: 'gpu-spatial-analysis.building-tessellation-recipe',
        reason:
          'The legacy reference lens calls the named reference entry and captures its per-building polygon overlays; it does not demonstrate the local sample-cell-union route.'
      },
      GPUChunkedSpatialWeightsValidation: {
        scenarioId: 'gpu-spatial-analysis.spatial-weights-validation',
        reason: 'Per-chunk dispatch of the whole-CSR validation kernels.'
      },
      GPUChunkedSpatialWeightsTranspose: {
        scenarioId: 'gpu-spatial-analysis.spatial-weights-transpose',
        reason: 'Per-chunk dispatch of the whole-CSR transpose kernels.'
      },
      GPUChunkedSpatialWeightsTransform: {
        scenarioId: 'gpu-spatial-analysis.spatial-weights-transform',
        reason: 'Per-chunk dispatch of the whole-CSR transform kernels.'
      }
    },
    loadPack: async () =>
      (
        await import('../../src/gpu-spatial-analysis/computation-pack/pack')
      ).createSpatialPackData(),
    pending: GPU_SPATIAL_ANALYSIS_PENDING
  },
  {
    entry: 'gpu-network',
    barrel: 'modules/analysis/src/gpu-network/index.ts',
    docs: ['docs/api/gpu-network'],
    loadPack: async () =>
      (await import('../../src/gpu-network/computation-pack/network-pack-data'))
        .GPU_NETWORK_PACK_DATA,
    pending: GPU_NETWORK_PENDING
  },
  {
    entry: 'pointcloud-analysis',
    barrel: 'modules/analysis/src/pointcloud-analysis/ground-interpolation/index.ts',
    docs: ['docs/api/pointcloud-analysis.md'],
    loadPack: async () => ({id: 'pointcloud-analysis', operators: {}}),
    pending: {
      GPUPointCloudGroundHeight:
        'lenses: pack operator, formula, masked scattered-ground comparison scenario, directives and records (PC03 follow-up)'
    }
  },
  {
    entry: 'pointcloud-analysis',
    barrel: 'modules/analysis/src/pointcloud-analysis/copc-pages/index.ts',
    docs: ['docs/api/pointcloud-analysis.md'],
    loadPack: async () => ({id: 'pointcloud-analysis', operators: {}}),
    pending: {
      GPUCOPCPageOctree:
        'lenses: pack operator, formula, per-page ownership scenario, directives and records (RO-IO-03 follow-up)'
    }
  },
  {
    entry: 'pointcloud-analysis',
    barrel: 'modules/analysis/src/pointcloud-analysis/cloth-ground/index.ts',
    docs: ['docs/api/pointcloud-analysis.md'],
    loadPack: async () => ({id: 'pointcloud-analysis', operators: {}}),
    pending: {
      GPUPointCloudClothGround:
        'lenses: pack operator, formula, roof and gap classification scenario, directives and records (GAP-05 follow-up)'
    }
  },
  {
    entry: 'pointcloud-analysis',
    barrel: 'modules/analysis/src/pointcloud-analysis/operation-forms/index.ts',
    scope: 'pack-operators',
    docs: ['docs/api/pointcloud-analysis.md'],
    loadPack: async () =>
      (
        await import('../../src/computation-lenses/scenarios/pointcloud-analysis/pack')
      ).getPointCloudViewPack(),
    pending: {
      GPUPointCloudSurfacesOperation:
        'lenses: central scenario registration, directives and GPU record (RO-FORM-02 follow-up)'
    }
  },
  {
    entry: 'pointcloud-analysis',
    barrel: 'modules/analysis/src/pointcloud-analysis/rule-classification/index.ts',
    docs: ['docs/api/pointcloud-analysis.md'],
    loadPack: async () => ({id: 'pointcloud-analysis', operators: {}}),
    pending: {
      GPUPointCloudRuleClassification:
        'lenses: pack operator, rule formula, withheld-row scenario, directives and records (RO-PC-06 follow-up)',
      addPointCloudRuleClassificationRecipe:
        'lenses: pack operator, agreement formula, asymmetric confusion fixture with plane status, directives and records (RO-PC-06 follow-up)'
    }
  },
  {
    entry: 'pointcloud-analysis',
    barrel: 'modules/analysis/src/pointcloud-analysis/plot-metrics/index.ts',
    docs: ['docs/api/pointcloud-analysis.md'],
    loadPack: async () => ({id: 'pointcloud-analysis', operators: {}}),
    pending: {
      GPUPointCloudPlotMetrics:
        'lenses: pack operator, formulas, overlapping plots and cell-bin scenarios, directives and records (RO-PC-03 follow-up)'
    }
  },
  {
    entry: 'pointcloud-analysis',
    barrel: 'modules/analysis/src/pointcloud-analysis/coordinate-views/index.ts',
    docs: ['docs/api/pointcloud-analysis.md'],
    loadPack: async () => ({id: 'pointcloud-analysis', operators: {}}),
    pending: {
      GPUPointCloudCoordinateViews:
        'lenses: pack operator, formula, closed triangle crop and DEM lookup scenario, directives and records (RO-PC-01 follow-up)'
    }
  },
  {
    entry: 'pointcloud-analysis',
    barrel: 'modules/analysis/src/pointcloud-analysis/las-columns/index.ts',
    docs: ['docs/api/pointcloud-analysis.md'],
    contributorMethods: ['addToGraph'],
    loadPack: async () => ({id: 'pointcloud-analysis', operators: {}}),
    pending: {
      LASPointCloud:
        'lenses: pack operator, LAS ingestion scenario, directives and records (RO-IO-03 follow-up)'
    }
  },
  {
    entry: 'gpu-raster',
    barrel: 'modules/analysis/src/raster-analysis/index.ts',
    docs: ['docs/api/gpu-raster'],
    contributorMethods: ['getCommandNodes', 'run'],
    loadPack: async () =>
      (await import('../../src/gpu-raster/computation-pack/pack')).getRasterViewPack(),
    pending: GPU_RASTER_PENDING
  },
  {
    entry: 'splat-analysis',
    barrel: [
      'modules/analysis/src/splat-analysis/measurement/index.ts',
      'modules/analysis/src/splat-analysis/relight/index.ts',
      'modules/analysis/src/splat-analysis/walkable-surface/index.ts',
      'modules/analysis/src/splat-analysis/training/index.ts',
      'modules/analysis/src/splat-analysis/collision-query/index.ts'
    ],
    docs: ['docs/api/splat-analysis.md'],
    loadPack: async () =>
      (
        await import('../../src/computation-lenses/scenarios/splat-analysis/pack')
      ).getSplatViewPack(),
    pending: {
      GPUSplatMeasurement:
        'lenses: pack operator, formula, scenario, directives and records (GN-SPL-07 follow-up)',
      GPUSplatClearanceCorridor:
        'lenses: pack operator, formula, turning-path scenario, directives and records (PP-SPL-NAV follow-up)',
      ...SPLAT_TRAINING_PROJECTION_PENDING
    }
  },
  {
    entry: 'splat-codebook-retrieval',
    barrel: 'modules/analysis/src/splat-analysis/feature-lifting/codebook-query/index.ts',
    docs: ['docs/api/splat-analysis.md'],
    loadPack: async () => ({id: 'splat-codebook-retrieval', operators: {}}),
    pending: {
      GPUSplatCodebookEncode:
        'lenses: pack operator, formula, quantization scenario, directives and records (GN-SPL-08 follow-up)',
      GPUSplatCodebookQuery:
        'lenses: pack operator, formula, decoded ranking scenario, directives and records (GN-SPL-08 follow-up)'
    }
  },
  {
    entry: 'splat-mesh-conversion',
    barrel: 'modules/analysis/src/splat-analysis/mesh-weld/index.ts',
    docs: ['docs/api/splat-analysis.md'],
    loadPack: async () => ({id: 'splat-mesh-conversion', operators: {}}),
    pending: {
      GPUMeshWeld:
        'lenses: pack operator, formula, quantized soup scenario, directives and records (RO-MESH-01 follow-up)',
      GPUMeshExpansion:
        'lenses: pack operator, formula, live indexed prefix scenario, directives and records (RO-MESH-01 follow-up)'
    }
  },
  {
    entry: 'splat-depth-camera',
    barrel: 'modules/analysis/src/splat-analysis/operations/splat-depth-camera/index.ts',
    docs: ['docs/api/splat-analysis.md'],
    loadPack: async () => ({id: 'splat-depth-camera', operators: {}}),
    pending: {
      GPUSplatDepthCamera:
        'lenses: pack operator, formula, off-axis range and axial depth scenario with uncovered rays, directives and records (GN-SENS-01 follow-up)'
    }
  },
  {
    entry: 'splat-volume-fit-sequence',
    barrel: 'modules/analysis/src/splat-analysis/volume-fit/sequence/index.ts',
    docs: ['docs/api/splat-analysis.md'],
    loadPack: async () => ({id: 'splat-volume-fit-sequence', operators: {}}),
    pending: {
      GPUVolumeSplatFitSequence:
        'lenses: pack operator, formula, translated-field scenario with a masked frame, RMSE directives and records (GN-SPL-06 follow-up)'
    }
  },
  {
    entry: 'splat-training-projection',
    barrel: 'modules/analysis/src/splat-analysis/training/projection/index.ts',
    docs: ['docs/api/splat-analysis.md'],
    loadPack: async () => ({id: 'splat-training-projection', operators: {}}),
    pending: SPLAT_TRAINING_PROJECTION_PENDING
  },
  {
    entry: 'analysis-core-adaptive-time-step',
    barrel: 'modules/analysis/src/analysis-core/adaptive-time-step/index.ts',
    docs: ['docs/api/analysis-core/fitting-kernels.md'],
    loadPack: async () => ({id: 'analysis-core-adaptive-time-step', operators: {}}),
    pending: {
      GPUAdaptiveTimeStep:
        'lenses: pack operator, formula, rollback scenario, directives and records (GN-ADAPT-02 follow-up)'
    }
  },
  {
    entry: 'gpu-pointcloud',
    barrel: 'modules/analysis/src/pointcloud-analysis/normal-orientation/index.ts',
    docs: ['docs/api/pointcloud-analysis.md'],
    loadPack: async () => ({id: 'gpu-pointcloud', operators: {}}),
    pending: {
      GPUPointCloudNormalOrientation:
        'lenses: pack operator, formula, scenario, directives and records (PC01 follow-up)'
    }
  },
  {
    entry: 'pointcloud-analysis',
    barrel: 'modules/analysis/src/pointcloud-analysis/plane-segmentation/index.ts',
    docs: ['docs/api/pointcloud-analysis.md'],
    loadPack: async () => ({id: 'pointcloud-analysis', operators: {}}),
    pending: {
      GPUPointCloudPlaneSegmentation:
        'lenses: pack operator, formula, synthetic roof extraction scenario, directives and records (RO-PC-02 follow-up)'
    }
  },
  {
    entry: 'gpu-terrain',
    barrel: 'modules/analysis/src/gpu-terrain/index.ts',
    docs: ['docs/api/gpu-terrain'],
    contributorMethods: ['getCommandNodes', 'run'],
    loadPack: async () =>
      (await import('../../src/gpu-terrain/computation-pack/pack')).getTerrainViewPack(),
    pending: GPU_TERRAIN_PENDING
  },
  {
    entry: 'geospatial-analysis',
    barrel: [
      'modules/analysis/src/geospatial-analysis/datum-grid-transform/index.ts',
      'modules/analysis/src/geospatial-analysis/s2-adaptive/index.ts'
    ],
    docs: ['docs/api/geospatial.md'],
    loadPack: async () =>
      (
        await import('../../src/computation-lenses/scenarios/geospatial-analysis/pack')
      ).getGeospatialViewPack(),
    pending: {
      GPUDatumGridTransform:
        'lenses: central scenario registration, directives and GPU record for the forward combined case (RO-FORM-02 follow-up)',
      GPUS2CoveringMinimization:
        'lenses: pack operator, formula, cross-face cell-budget scenario, directives and records (CR05 follow-up)',
      GPUAdaptiveS2PredicateFilter:
        'lenses: pack operator, formula, scenario, directives and records (CR04 follow-up)'
    }
  }
];

/**
 * Recorded records are written only by the main session's headless capture run. Until it has run, missing
 * `docs/lens-records/<scenario>.json` files are allowed; set LENS_COVERAGE_REQUIRE_RECORDS=1 to enforce.
 */
const ALLOW_MISSING_RECORDS = process.env['LENS_COVERAGE_REQUIRE_RECORDS'] !== '1';

it('tracks the pending multilevel Monte Carlo lens slot', () => {
  const name = 'GPUMultilevelMonteCarlo';
  const {contributors} = listEntryElements('modules/analysis/src/analysis-core/index.ts');
  const markers = scanLensMarkers(join(DOCS_ROOT, 'api/analysis-core/fitting-kernels.md'));
  expect(contributors).toContain(name);
  expect(markers.filter(marker => marker.name === name)).toHaveLength(1);
  expect(listLensScenarios().some(scenario => scenario.element === name)).toBe(false);
});

// Analysis core has no shared lens pack. Track the two GN-DIFF-02 slots without enrolling its
// other infrastructure and fitting kernels in a domain pack.
const ANALYSIS_CORE_ENSEMBLE_PENDING = {
  GPUEnsembleCMAES:
    'lenses: pack operator, formula, hosted scenario, directives and records (GN-DIFF-02 follow-up)',
  GPUEnsembleCMAESBatch:
    'lenses: pack operator, formula, batch scenario, directives and records (GN-DIFF-02 follow-up)'
} as const;

it('tracks the pending ensemble optimization lens slots', () => {
  const {contributors} = listEntryElements('modules/analysis/src/analysis-core/index.ts');
  const markers = scanLensMarkers(join(DOCS_ROOT, 'api/analysis-core/fitting-kernels.md'));
  for (const [name, reason] of Object.entries(ANALYSIS_CORE_ENSEMBLE_PENDING)) {
    expect(reason).toContain('GN-DIFF-02');
    expect(contributors).toContain(name);
    expect(markers.filter(marker => marker.name === name)).toHaveLength(1);
    expect(listLensScenarios().some(scenario => scenario.element === name)).toBe(false);
  }
});

// PP-OPT-01 lens follow-up: pack operator, formula, reprojection scenario, directives and records.
it('tracks the pending pose least-squares lens slot', () => {
  const name = 'GPUPoseLeastSquares';
  const {contributors} = listEntryElements('modules/analysis/src/analysis-core/index.ts');
  const markers = scanLensMarkers(join(DOCS_ROOT, 'api/analysis-core/fitting-kernels.md'));
  expect(contributors).toContain(name);
  expect(markers.filter(marker => marker.name === name)).toHaveLength(1);
  expect(listLensScenarios().some(scenario => scenario.element === name)).toBe(false);
});

it('shared discovery retains exact sibling exports, inherited methods and method-specific caches', () => {
  const first = 'modules/lenses/test/computation-docs/discovery-first.fixture.ts';
  const second = 'modules/lenses/test/computation-docs/discovery-second.fixture.ts';
  const discover = createEntryElementDiscovery([first, second]);
  expect(discover(first)).toEqual({
    contributors: ['GPUInherited'],
    recipes: ['addFixtureRecipe'],
    otherClasses: []
  });
  expect(discover(second)).toEqual({contributors: [], recipes: [], otherClasses: ['GPUPass']});
  expect(discover(second, ['getPasses'])).toEqual({
    contributors: ['GPUPass'],
    recipes: [],
    otherClasses: []
  });
  // An exported sibling must never supply a contributor to the first barrel or its method query.
  expect(discover(first, ['getPasses'])).toEqual({
    contributors: [],
    recipes: ['addFixtureRecipe'],
    otherClasses: ['GPUInherited']
  });
  expect(discover(first).contributors).toEqual(['GPUInherited']);
});

// Build lazily, once, so the coverage gate shares inherited type information across barrels.
let discoverCoveredEntries: ReturnType<typeof createEntryElementDiscovery> | undefined;
function listCoveredEntryElements(barrel: string, methods?: readonly string[]) {
  discoverCoveredEntries ??= createEntryElementDiscovery(
    COVERED_ENTRIES.flatMap(entry =>
      typeof entry.barrel === 'string' ? [entry.barrel] : [...entry.barrel]
    )
  );
  return discoverCoveredEntries(barrel, methods);
}

type CoveredEntry = {
  /** Entry id, also the scenario id prefix, e.g. `gpu-spatial-analysis`. */
  entry: string;
  /** Repo-relative barrel(s) whose exports are the elements. */
  barrel: string | readonly string[];
  /**
   * `pack-operators`: the elements are the pack's operator keys instead of every barrel contributor.
   * For entries whose barrel also exports infrastructure that is documented without lenses
   * (gpu-core command graphs and programs, gpu-raster filters and residency).
   */
  scope?: 'pack-operators';
  /** Repo-relative doc pages (directories allowed) that hold the element sections. */
  docs: readonly string[];
  /** Loads the domain pack data (plain data; must not import GPU code). */
  loadPack: () => Promise<PackCoverageData>;
  /** Require `variableKinds` on every operator descriptor (spatial pack). */
  requireVariableKinds?: boolean;
  /** Exported contributor classes intentionally without a lens, with the reason. */
  exempt?: Readonly<Record<string, string>>;
  /** Variants demonstrated by a named family scenario, with an explicit justification. */
  familyScenarios?: Readonly<Record<string, {scenarioId: string; reason: string}>>;
  /** Instance methods that make an exported class a contributor (default `getCommandNodes`). */
  contributorMethods?: readonly string[];
  /**
   * The resume list: element → what is still missing (from the stream handoffs). Pending elements
   * skip checks (b)–(e); (a) still applies unless the reason names the `pack`. A pending element
   * that passes every check fails the spec, so the list only shrinks.
   */
  pending?: Readonly<Record<string, string>>;
};
/** The pack fields the contract reads (ViewPackData plus `formulas`, see V.done). */
type PackCoverageData = Pick<ViewPackData, 'id' | 'operators'> & {
  formulas?: Readonly<Record<string, GPUComputationFormulaRef | {formula: 'none'; reason: string}>>;
};

// Wave 2 may author directives before scenarios land. Once any entry is covered, all must register.
const ALLOW_UNREGISTERED_SCENARIOS = COVERED_ENTRIES.length === 0;
const OPERATOR_SCOPES: readonly OperatorScope[] = [
  'local',
  'focal',
  'block',
  'zonal',
  'global',
  'frontier',
  'pairwise',
  'solver'
];
const OPERATOR_REDUCTIONS: readonly OperatorReduction[] = [
  'none',
  'count',
  'sum',
  'weighted-mean',
  'argmin',
  'histogram',
  'mode',
  'select',
  'scan-sort',
  'solve'
];
const DIRECTIVE_RUNGS: readonly LensRungId[] = LENS_RUNG_IDS;
const ATTRIBUTE_NAMES = ['scenario', 'rung', 'bind', 'datum', 'iteration', 'caption', 'view'];
const SLOT_ENTRIES = ['gpu-spatial-analysis', 'gpu-network', 'gpu-terrain'];

it('enrolls the four covered splat operators and tracks pending contributors', async () => {
  const entries = COVERED_ENTRIES.filter(({entry}) => entry === 'splat-analysis');
  expect(entries).toHaveLength(1);
  expect(COVERED_ENTRIES.some(({entry}) => entry === 'splat-relight')).toBe(false);
  const [entry] = entries;
  const pack = await entry.loadPack();
  const covered = [
    'GPUSplatCollisionQuery',
    'GPUSplatRelight',
    'GPUSplatTrainingStep',
    'GPUSplatWalkableSurface'
  ];
  const pending = [
    'GPUSplatClearanceCorridor',
    'GPUSplatMeasurement',
    'GPUSplatTrainingProjection',
    'GPUSplatTrainingProjectionAdjoint'
  ];
  expect(pack.id).toBe(entry.entry);
  expect(Object.keys(pack.operators ?? {}).sort()).toEqual(covered);
  expect(getCoveredElements(entry, pack).contributors).toEqual([...covered, ...pending].sort());
  expect(Object.keys(entry.pending ?? {}).sort()).toEqual(pending);
});

type ScannedPage = {file: string; markers: LensMarker[]; directives: ScannedLensDirective[]};

function isNonEmpty(value: unknown): value is string {
  return typeof value === 'string' && value.trim().length > 0;
}

function collectDirectiveFailures(
  attributes: Record<string, string>,
  scenarios: readonly LensScenarioDescriptor[],
  allowUnregistered: boolean
): string[] {
  const failures: string[] = [];
  for (const name of Object.keys(attributes)) {
    if (!ATTRIBUTE_NAMES.includes(name)) failures.push(`unknown attribute ${name}`);
  }
  const scenario = attributes['scenario'];
  const rung = attributes['rung'];
  if (!scenario || !/^[a-z0-9-]+(\.[a-z0-9-]+){1,2}$/.test(scenario)) {
    failures.push(`invalid scenario ${scenario}`);
  }
  if (!DIRECTIVE_RUNGS.some(candidate => candidate === rung)) failures.push(`invalid rung ${rung}`);
  for (const name of ['datum', 'iteration']) {
    const value = attributes[name];
    if (value !== undefined && (!/^\d+$/.test(value) || !Number.isSafeInteger(Number(value)))) {
      failures.push(`${name} must be a non-negative safe integer`);
    }
  }
  if (failures.length === 0) {
    try {
      parseLensDirective({...attributes, scenario, rung});
    } catch (error) {
      failures.push(String(error));
    }
  }
  const descriptor = scenarios.find(candidate => candidate.id === scenario);
  if (!descriptor && !allowUnregistered && !isDroppedScenario(scenario))
    failures.push(`unregistered scenario ${scenario}`);
  if (descriptor && !descriptor.rungs.some(candidate => candidate === rung)) {
    failures.push(`scenario ${scenario} does not list rung ${rung}`);
  }
  return failures;
}

function collectSlotFailures(
  elements: ReturnType<typeof listEntryElements>,
  pages: readonly ScannedPage[],
  conceptsFile: string,
  pending: Readonly<Record<string, string>> = {}
): string[] {
  const failures: string[] = [];
  const markers = pages.flatMap(page => page.markers.map(marker => ({...marker, file: page.file})));
  const required = [...elements.contributors, ...elements.recipes];
  const exported = new Set([...required, ...elements.otherClasses]);
  for (const name of required) {
    const count = markers.filter(marker => marker.name === name).length;
    // Reuse the element pending list for an explicitly absent marker only. Keep discovery,
    // duplicate markers, unknown markers and all siblings strict; entry coverage retires it.
    if (count === 0 && /\bmarker\b/.test(pending[name] ?? '')) continue;
    if (count !== 1) failures.push(`${name}: expected exactly one marker, found ${count}`);
  }
  for (const marker of markers) {
    if (marker.name === 'execution-model') {
      if (marker.file !== conceptsFile) {
        failures.push(`${marker.file}:${marker.line}: execution-model belongs in concepts.md`);
      }
    } else if (!exported.has(marker.name)) {
      failures.push(`${marker.file}:${marker.line}: marker ${marker.name} is not exported`);
    }
  }
  const conceptsCount = markers.filter(
    marker => marker.name === 'execution-model' && marker.file === conceptsFile
  ).length;
  if (conceptsCount !== 1)
    failures.push(`execution-model: expected one concepts.md marker, found ${conceptsCount}`);
  return failures;
}

function collectEntryFailures(
  entry: CoveredEntry,
  elements: ReturnType<typeof listEntryElements>,
  pack: PackCoverageData,
  pages: readonly ScannedPage[],
  scenarios: readonly LensScenarioDescriptor[],
  allowMissingRecords: boolean,
  hasRecord: (scenario: string) => boolean
): string[] {
  const failures: string[] = [];
  const names = [...elements.contributors, ...elements.recipes];
  for (const [name, coverage] of Object.entries(entry.familyScenarios ?? {})) {
    // This named example executes a cross-row frontier, not the row-local algebra subset.
    if (
      name === 'GPUChunkedSpatialWeightsAlgebra' &&
      coverage.scenarioId === 'gpu-spatial-analysis.spatial-weights-algebra'
    ) {
      failures.push(
        `${name}: family ${coverage.scenarioId} exercises unsupported operation higherOrder`
      );
    }
    const family = scenarios.find(scenario => scenario.id === coverage.scenarioId);
    if (
      !names.includes(name) ||
      !isNonEmpty(coverage.reason) ||
      family?.entry !== entry.entry ||
      !names.includes(family.element)
    ) {
      failures.push(`${name}: invalid family scenario coverage`);
    }
  }
  for (const [name, reason] of Object.entries(entry.exempt ?? {})) {
    if (!elements.contributors.includes(name) || !isNonEmpty(reason)) {
      failures.push(`${name}: invalid exemption (requires an exported contributor and a reason)`);
    }
  }
  for (const [name, reason] of Object.entries(entry.pending ?? {})) {
    if (!names.includes(name) || !isNonEmpty(reason)) {
      failures.push(`${name}: invalid pending entry (requires an element and what is missing)`);
    }
  }
  for (const name of names) {
    if (elements.contributors.includes(name) && isNonEmpty(entry.exempt?.[name])) continue;
    const familyScenarioId = entry.familyScenarios?.[name]?.scenarioId;
    const family = scenarios.find(scenario => scenario.id === familyScenarioId);
    if (familyScenarioId !== undefined && !family) continue; // Reported above.
    const elementFailures = collectElementFailures(
      entry,
      name,
      pack,
      pages,
      family ? [family] : scenarios,
      allowMissingRecords,
      hasRecord,
      family?.element
    ).map(failure => (family ? `${name}: family ${family.id}: ${failure}` : failure));
    const pending = entry.pending?.[name];
    if (pending === undefined) {
      failures.push(...elementFailures);
    } else if (elementFailures.length === 0) {
      // The resume list must shrink honestly: a finished element leaves `pending`.
      failures.push(`${name}: listed as pending (${pending}) but complete; remove it from pending`);
    } else if (!/\bpack\b/.test(pending)) {
      // A pending element whose pack entry landed must keep a valid operator descriptor.
      failures.push(...elementFailures.filter(failure => failure.startsWith(`${name}: (a)`)));
    }
  }
  return failures;
}

/** Serialized scenario-ID slugs kept for exports renamed in wave 6 (NAM-14, UDF-14). */
const RENAMED_EXPORT_SCENARIO_SLUGS: Readonly<Partial<Record<string, string>>> = {
  GPUKeyLookup: 'key-join',
  GPUDBSCAN: 'spatial-clustering',
  GPUHDBSCAN: 'hierarchical-density-clustering'
};

/** Checks (a)–(e) for one element; every failure string starts with `<name>: (<check>)`. */
function collectElementFailures(
  entry: CoveredEntry,
  name: string,
  pack: PackCoverageData,
  pages: readonly ScannedPage[],
  scenarios: readonly LensScenarioDescriptor[],
  allowMissingRecords: boolean,
  hasRecord: (scenario: string) => boolean,
  evidenceElement = name
): string[] {
  const failures: string[] = [];
  const operator = pack.operators?.[name];
  if (!operator) failures.push(`${name}: (a) missing operator`);
  else {
    if (!OPERATOR_SCOPES.includes(operator.scope)) failures.push(`${name}: (a) invalid scope`);
    if (!OPERATOR_REDUCTIONS.includes(operator.reduction))
      failures.push(`${name}: (a) invalid reduction`);
    if (entry.requireVariableKinds && Object.keys(operator.variableKinds ?? {}).length === 0) {
      failures.push(`${name}: (a) missing variableKinds`);
    }
  }
  const elementScenarios = scenarios.filter(
    scenario => scenario.entry === entry.entry && scenario.element === evidenceElement
  );
  const selectedScenarioIds = new Set(elementScenarios.map(scenario => scenario.id));
  const directives = pages.flatMap(page =>
    page.directives.filter(
      directive =>
        directive.sectionClasses.includes(evidenceElement) &&
        selectedScenarioIds.has(directive.attributes['scenario'])
    )
  );
  const formula = pack.formulas?.[name];
  if (!formula) failures.push(`${name}: (b) missing formula`);
  else if ('formula' in formula && formula.formula === 'none') {
    if (!isNonEmpty(formula.reason)) failures.push(`${name}: (b) missing formula exemption reason`);
    if (
      !directives.some(directive => ['iterations', 'graph'].includes(directive.attributes['rung']))
    ) {
      failures.push(`${name}: (b) formula:none needs an iterations or graph directive`);
    }
  } else if (
    !('tex' in formula) ||
    !isNonEmpty(formula.tex) ||
    !isNonEmpty(formula.ascii) ||
    !Array.isArray(formula.symbols) ||
    !['curated', 'derived'].includes(formula.derivation)
  )
    failures.push(`${name}: (b) invalid formula`);
  // `element` is the exported name; the kebab form is only the scenario id's second segment.
  // Scenario IDs are serialized and keep their spelling after an export rename (wave 6).
  const scenarioSlug =
    RENAMED_EXPORT_SCENARIO_SLUGS[evidenceElement] ?? getLensElementId(evidenceElement);
  if (elementScenarios.length === 0) {
    failures.push(`${name}: (c) missing registered scenario`);
  } else if (!elementScenarios.some(scenario => scenario.id.split('.')[1] === scenarioSlug)) {
    failures.push(`${name}: (c) no scenario id ${entry.entry}.${scenarioSlug}[.variant]`);
  }
  const markerCount = pages
    .flatMap(page => page.markers)
    .filter(marker => marker.name === evidenceElement).length;
  if (markerCount !== 1)
    failures.push(`${name}: (d) expected exactly one marker, found ${markerCount}`);
  if (
    !directives.some(directive =>
      elementScenarios.some(
        scenario =>
          scenario.id === directive.attributes['scenario'] && scenario.entry === entry.entry
      )
    )
  )
    failures.push(`${name}: (d) missing directive for its registered scenario`);
  if (!allowMissingRecords) {
    for (const directive of directives) {
      const scenario = directive.attributes['scenario'];
      if (!hasRecord(scenario))
        failures.push(
          `${name}: (e) missing record ${scenario} (${directive.file}:${directive.line})`
        );
    }
  }
  return failures;
}

/** The entry's elements: barrel contributors and recipes, or the pack's operator keys. */
function getCoveredElements(
  entry: CoveredEntry,
  pack: PackCoverageData
): ReturnType<typeof listEntryElements> {
  if (entry.scope === 'pack-operators') {
    return {contributors: Object.keys(pack.operators ?? {}).sort(), recipes: [], otherClasses: []};
  }
  const barrels = typeof entry.barrel === 'string' ? [entry.barrel] : entry.barrel;
  const listed = barrels.map(barrel => listCoveredEntryElements(barrel, entry.contributorMethods));
  return {
    contributors: listed.flatMap(elements => elements.contributors).sort(),
    recipes: listed.flatMap(elements => elements.recipes).sort(),
    otherClasses: listed.flatMap(elements => elements.otherClasses).sort()
  };
}

function selectPages(pages: readonly ScannedPage[], paths: readonly string[]): ScannedPage[] {
  const absolutePaths = paths.map(path => resolve(REPOSITORY_ROOT, path));
  return pages.filter(page =>
    absolutePaths.some(path => page.file === path || page.file.startsWith(`${path}${sep}`))
  );
}

describe('lens coverage contract', () => {
  it.todo('GPUVolumeSplatFit has a pack, formula, fit scenario, directives and records');
  it('keeps a pending lens slot for the scenario ensemble', () => {
    const file = join(DOCS_ROOT, 'api/analysis-core/fitting-kernels.md');
    const text = readFileSync(file, 'utf8');
    const slots = scanLensMarkers(file, text).filter(({name}) => name === 'GPUScenarioEnsemble');
    expect(slots).toHaveLength(1);
    const {start, end} = slots[0].section;
    const section = text
      .split('\n')
      .slice(start - 1, end)
      .join('\n');
    expect(section).toContain('Computation lens coverage is pending (GN-TWIN-01).');
  });

  const files = listDocsMarkdownFiles();
  const scanFailures: string[] = [];
  const pages = files.map(file => {
    const text = readFileSync(file, 'utf8');
    let directives: ScannedLensDirective[] = [];
    try {
      directives = scanLensDirectives(file, text);
    } catch (error) {
      scanFailures.push(String(error));
    }
    return {file, markers: scanLensMarkers(file, text), directives};
  });

  it('tracks pending geospatial lenses at exported contributors and their API slots', () => {
    const {contributors} = listEntryElements('modules/analysis/src/geospatial-analysis/index.ts', [
      'getCommandNodes',
      'upload'
    ]);
    const geospatialPages = selectPages(pages, ['docs/api/geospatial.md']);
    for (const [name, reason] of Object.entries(GEOSPATIAL_PENDING)) {
      expect(reason, name).toMatch(/\S/);
      expect(contributors, reason).toContain(name);
      expect(
        geospatialPages.flatMap(page => page.markers).filter(marker => marker.name === name),
        reason
      ).toHaveLength(1);
    }
  });

  it('validates every authored directive and its registered rungs', () => {
    expect(files.length).toBeGreaterThan(0);
    const failures = [...scanFailures];
    const scenarios = listLensScenarios();
    for (const page of pages) {
      for (const directive of page.directives) {
        const location = `${relative(REPOSITORY_ROOT, page.file)}:${directive.line}`;
        failures.push(
          ...collectDirectiveFailures(
            directive.attributes,
            scenarios,
            ALLOW_UNREGISTERED_SCENARIOS
          ).map(failure => `${location}: ${failure}`)
        );
      }
    }
    expect(failures).toEqual([]);
  });

  it('tracks the pending analysis-core dirty-region lens', () => {
    const file = join(DOCS_ROOT, 'api/analysis-core/dirty-region-invalidation.md');
    const operator = 'GPUDirtyRegionInvalidation';
    // Analysis core has no view pack. Keep the slot discoverable until the pack and scenario land.
    expect(scanLensMarkers(file).map(marker => marker.name)).toEqual([operator]);
    expect(listLensScenarios().some(scenario => scenario.element === operator)).toBe(false);
  });
  it('allows only explicitly pending captures and retires their entries on capture', () => {
    expect(scanFailures).toEqual([]);
    const scenarioIds = new Set(
      pages.flatMap(page => page.directives.map(directive => directive.attributes['scenario']))
    );
    expect(
      collectPendingRecordFailures(scenarioIds, PENDING_LENS_RECORDS, scenarioId =>
        existsSync(join(DOCS_ROOT, 'lens-records', `${scenarioId}.json`))
      )
    ).toEqual([]);
  });

  for (const entry of SLOT_ENTRIES) {
    it(`${entry} has exactly one slot for every contributor and recipe`, () => {
      const directory = join(DOCS_ROOT, 'api', entry);
      const elements = listCoveredEntryElements(`modules/analysis/src/${entry}/index.ts`);
      expect(elements.contributors.length).toBeGreaterThan(0);
      expect(
        collectSlotFailures(
          elements,
          selectPages(pages, [directory]),
          join(directory, 'concepts.md'),
          COVERED_ENTRIES.find(covered => covered.entry === entry)?.pending
        )
      ).toEqual([]);
    }, 120_000);
  }

  for (const entry of COVERED_ENTRIES) {
    it(`${entry.entry} covers every contributor and recipe with a pack, scenario and lens`, async () => {
      const failures = [...scanFailures];
      try {
        const pack = await entry.loadPack();
        const elements = getCoveredElements(entry, pack);
        failures.push(
          ...collectEntryFailures(
            entry,
            elements,
            pack,
            selectPages(pages, entry.docs),
            listLensScenarios(),
            ALLOW_MISSING_RECORDS,
            scenario => existsSync(join(DOCS_ROOT, 'lens-records', `${scenario}.json`))
          )
        );
      } catch (error) {
        failures.push(`${entry.entry}: pack coverage failed: ${String(error)}`);
      }
      expect(failures).toEqual([]);
    }, 120_000);
  }

  it('validates every captured record and its scenario identity', () => {
    const directory = join(DOCS_ROOT, 'lens-records');
    const failures: string[] = [];
    const scenarios = listLensScenarios();
    for (const file of existsSync(directory) ? readdirSync(directory, {withFileTypes: true}) : []) {
      if (!file.isFile() || !file.name.endsWith('.json')) continue;
      try {
        const record = fromRecordedLensFile(
          JSON.parse(readFileSync(join(directory, file.name), 'utf8'))
        );
        if (record.scenarioId !== basename(file.name, '.json'))
          failures.push(`${file.name}: scenarioId does not match filename`);
        if (
          !ALLOW_UNREGISTERED_SCENARIOS &&
          !scenarios.some(scenario => scenario.id === record.scenarioId)
        ) {
          failures.push(`${file.name}: unregistered scenario ${record.scenarioId}`);
        }
      } catch (error) {
        failures.push(`${file.name}: ${String(error)}`);
      }
    }
    expect(failures).toEqual([]);
  });
});

describe('coverage helpers', () => {
  it('registers own-name operators and formulas for the three demonstrated chunked weights variants', () => {
    for (const name of [
      'GPUChunkedSpatialWeightsValidation',
      'GPUChunkedSpatialWeightsTranspose',
      'GPUChunkedSpatialWeightsTransform'
    ]) {
      expect(WEIGHTS_OPERATORS[name], name).toBeDefined();
      expect(WEIGHTS_OPERATORS[name]?.formula, name).toBeDefined();
    }
  });
  it('rejects higherOrder algebra as coverage for the chunked row-local variant', () => {
    expect(
      readFileSync(
        join(
          REPOSITORY_ROOT,
          'modules/lenses/src/computation-lenses/scenarios/gpu-spatial-analysis/spatial-weights-algebra.example.ts'
        ),
        'utf8'
      )
    ).toContain("operation: 'higherOrder'");
    const covered = COVERED_ENTRIES.find(entry => entry.entry === 'gpu-spatial-analysis')!;
    const family = listLensScenarios().find(
      scenario => scenario.id === 'gpu-spatial-analysis.spatial-weights-algebra'
    )!;
    expect(
      collectEntryFailures(
        {
          ...covered,
          pending: {},
          exempt: {},
          familyScenarios: {
            GPUChunkedSpatialWeightsAlgebra: {scenarioId: family.id, reason: 'Algebra family'}
          }
        },
        {
          contributors: ['GPUChunkedSpatialWeightsAlgebra', 'GPUSpatialWeightsAlgebra'],
          recipes: [],
          otherClasses: []
        },
        {id: 'fixture'},
        [],
        [family],
        true,
        () => true
      )
    ).toContain(
      'GPUChunkedSpatialWeightsAlgebra: family gpu-spatial-analysis.spatial-weights-algebra exercises unsupported operation higherOrder'
    );
  });
  it('rejects unlisted capture gaps, unexplained entries and obsolete pending entries', () => {
    expect(
      collectPendingRecordFailures(
        new Set(['test.lost', 'test.pending', 'test.captured']),
        {
          'test.pending': '',
          'test.captured': 'Awaiting capture',
          'test.removed': 'Awaiting capture'
        },
        scenarioId => scenarioId === 'test.captured'
      )
    ).toEqual([
      'test.captured: captured; remove pending entry',
      'test.lost: missing record without a documented pending entry',
      'test.pending: missing record without a documented pending entry',
      'test.pending: pending entry needs a reason',
      'test.removed: pending entry has no directive'
    ]);
  });
  const elements = {contributors: ['GPUExample'], recipes: [], otherClasses: []};
  const entry: CoveredEntry = {
    entry: 'test',
    barrel: 'unused.ts',
    docs: ['inline.md'],
    loadPack: async () => ({id: 'test', operators: {}})
  };
  const scenario: LensScenarioDescriptor = {
    id: 'test.example',
    entry: 'test',
    element: 'GPUExample',
    title: 'Example',
    audience: 'analyst',
    rungs: ['graph'],
    defaultRung: 'graph',
    load: async () => {
      throw new Error('Coverage must never load GPU code');
    }
  };
  it('does not borrow a sibling graph for a formula exemption', () => {
    const own = {...scenario, rungs: ['result', 'graph'] as LensRungId[]};
    const sibling = {...scenario, id: 'test.other', element: 'GPUOther'};
    const pack: PackCoverageData = {
      id: 'test',
      operators: {GPUExample: {scope: 'local', reduction: 'none'}},
      formulas: {GPUExample: {formula: 'none', reason: 'Structural operator'}}
    };
    const page = makePage(
      '### Example\n<!-- lens:GPUExample -->\n::lens{scenario=test.example rung=result}\n::lens{scenario=test.other rung=graph}'
    );
    expect(
      collectEntryFailures(entry, elements, pack, [page], [own, sibling], true, () => true)
    ).toContain('GPUExample: (b) formula:none needs an iterations or graph directive');
  });
  function makePage(text: string, file = 'inline.md'): ScannedPage {
    return {file, markers: scanLensMarkers(file, text), directives: scanLensDirectives(file, text)};
  }

  it('reports a missing marker and rejects unknown or duplicate slots', () => {
    const concepts = makePage('## Execution\n<!-- lens:execution-model -->', 'concepts.md');
    expect(collectSlotFailures(elements, [concepts], 'concepts.md')).toEqual([
      'GPUExample: expected exactly one marker, found 0'
    ]);
    const page = makePage(
      '### Example\n<!-- lens:GPUExample -->\n<!-- lens:GPUExample -->\n<!-- lens:Unknown -->'
    );
    expect(collectSlotFailures(elements, [concepts, page], 'concepts.md')).toEqual([
      'GPUExample: expected exactly one marker, found 2',
      'inline.md:4: marker Unknown is not exported'
    ]);
  });

  it('rejects bad rungs, unknown attributes, invalid pins and unregistered scenarios', () => {
    expect(collectDirectiveFailures({scenario: 'test.example', rung: 'bogus'}, [], true)).toContain(
      'invalid rung bogus'
    );
    expect(
      collectDirectiveFailures(
        {scenario: 'test.example', rung: 'graph', datum: '-1', surprise: 'yes'},
        [],
        true
      )
    ).toEqual(['unknown attribute surprise', 'datum must be a non-negative safe integer']);
    expect(collectDirectiveFailures({scenario: 'test.example', rung: 'graph'}, [], false)).toEqual([
      'unregistered scenario test.example'
    ]);
    expect(
      collectDirectiveFailures({scenario: 'test.example', rung: 'datum'}, [scenario], false)
    ).toEqual(['scenario test.example does not list rung datum']);
  });

  it('reports all coverage failures for an empty pack', async () => {
    expect(
      collectEntryFailures(entry, elements, await entry.loadPack(), [], [], true, () => false)
    ).toEqual([
      'GPUExample: (a) missing operator',
      'GPUExample: (b) missing formula',
      'GPUExample: (c) missing registered scenario',
      'GPUExample: (d) expected exactly one marker, found 0',
      'GPUExample: (d) missing directive for its registered scenario'
    ]);
  });

  it('enforces formula fallbacks, variable kinds and the capture gate', () => {
    const pack: PackCoverageData = {
      id: 'test',
      operators: {GPUExample: {scope: 'local', reduction: 'none'}},
      formulas: {GPUExample: {formula: 'none', reason: 'Structural operator'}}
    };
    const page = makePage(
      '### Example\n<!-- lens:GPUExample -->\n::lens{scenario=test.example rung=graph}'
    );
    expect(
      collectEntryFailures(entry, elements, pack, [page], [scenario], true, () => false)
    ).toEqual([]);
    expect(
      collectEntryFailures(
        {...entry, requireVariableKinds: true},
        elements,
        pack,
        [page],
        [scenario],
        false,
        () => false
      )
    ).toEqual([
      'GPUExample: (a) missing variableKinds',
      'GPUExample: (e) missing record test.example (inline.md:3)'
    ]);
    const noFallback = makePage(
      '### Example\n<!-- lens:GPUExample -->\n::lens{scenario=test.example rung=datum}'
    );
    expect(
      collectEntryFailures(entry, elements, pack, [noFallback], [scenario], true, () => false)
    ).toContain('GPUExample: (b) formula:none needs an iterations or graph directive');
  });

  it('rejects a sibling scenario in an element section', () => {
    const pack: PackCoverageData = {
      id: 'test',
      operators: {GPUExample: {scope: 'local', reduction: 'none'}},
      formulas: {GPUExample: {formula: 'none', reason: 'Structural operator'}}
    };
    const sibling = {...scenario, id: 'test.other', element: 'GPUOther'};
    const page = makePage(
      '### Example\n<!-- lens:GPUExample -->\n::lens{scenario=test.other rung=graph}'
    );
    expect(
      collectEntryFailures(entry, elements, pack, [page], [scenario, sibling], true, () => false)
    ).toContain('GPUExample: (d) missing directive for its registered scenario');
  });

  it('covers a variant only through its explicitly named family scenario', () => {
    const familyEntry: CoveredEntry = {
      ...entry,
      familyScenarios: {
        GPUVariant: {scenarioId: scenario.id, reason: 'Same observable family computation'}
      }
    };
    const familyElements = {...elements, contributors: ['GPUExample', 'GPUVariant']};
    const pack: PackCoverageData = {
      id: 'test',
      operators: {
        GPUExample: {scope: 'local', reduction: 'none'},
        GPUVariant: {scope: 'local', reduction: 'none'}
      },
      formulas: {
        GPUExample: {formula: 'none', reason: 'Structural operator'},
        GPUVariant: {formula: 'none', reason: 'Structural variant'}
      }
    };
    const page = makePage(
      '### Example\n<!-- lens:GPUExample -->\n::lens{scenario=test.example rung=graph}'
    );
    expect(
      collectEntryFailures(familyEntry, familyElements, pack, [page], [scenario], true, () => true)
    ).toEqual([]);
    expect(
      collectEntryFailures(
        {
          ...familyEntry,
          familyScenarios: {
            GPUVariant: {scenarioId: 'test.missing', reason: 'Same computation'}
          }
        },
        familyElements,
        pack,
        [page],
        [scenario],
        true,
        () => true
      )
    ).toContain('GPUVariant: invalid family scenario coverage');
    expect(
      collectEntryFailures(familyEntry, familyElements, pack, [], [scenario], true, () => true)
    ).toContain(
      'GPUVariant: family test.example: GPUVariant: (d) missing directive for its registered scenario'
    );
  });

  it('S2: named tessellation routes require their own constructed-pack operator and formula with family evidence intact', async () => {
    const {createSpatialPackData} = await import(
      '../../src/gpu-spatial-analysis/computation-pack/pack'
    );
    const pack = createSpatialPackData();
    const reference = 'addBuildingTessellationReferenceRecipe';
    const legacy = 'addBuildingTessellationRecipe';
    const local = 'addLocalBuildingTessellationRecipe';
    const covered: CoveredEntry = {
      entry: 'gpu-spatial-analysis',
      barrel: 'unused',
      docs: [],
      loadPack: async () => pack,
      requireVariableKinds: true,
      familyScenarios: {
        [reference]: {
          scenarioId: 'gpu-spatial-analysis.building-tessellation-recipe',
          reason: 'Calls the named reference entry'
        }
      }
    };
    const elements = {contributors: [], recipes: [legacy, reference, local], otherClasses: []};
    const pages = [
      makePage(
        `## Reference\n<!-- lens:${legacy} -->\n<!-- lens:${reference} -->\n::lens{scenario=gpu-spatial-analysis.building-tessellation-recipe rung=graph}\n## Local\n<!-- lens:${local} -->\n::lens{scenario=gpu-spatial-analysis.local-building-tessellation-recipe rung=graph}`
      )
    ];
    const registered = listLensScenarios().filter(scenario =>
      [legacy, local].includes(scenario.element)
    );
    expect(
      collectEntryFailures(covered, elements, pack, pages, registered, true, () => true)
    ).toEqual([]);
    const formulas = {...pack.formulas};
    delete formulas[reference];
    expect(formulas[legacy]).toBeDefined();
    expect(
      collectEntryFailures(
        covered,
        elements,
        {...pack, formulas},
        pages,
        registered,
        true,
        () => true
      )
    ).toContain(
      `${reference}: family gpu-spatial-analysis.building-tessellation-recipe: ${reference}: (b) missing formula`
    );
  });

  async function expectStopCubePendingFixtures(spatialEntry: CoveredEntry) {
    const name = 'addStopValueCubeRecipe';
    const productionPack = await spatialEntry.loadPack();
    expect(getCoveredElements(spatialEntry, productionPack).recipes).toContain(name);
    const pack: PackCoverageData = {id: spatialEntry.entry, operators: {}};
    const pending = {
      [name]: 'fixture: missing pack, formula, scenario, marker, directives and recording'
    };
    const stopElements = {contributors: [], recipes: [name], otherClasses: []};
    const concepts = makePage('## Execution\n<!-- lens:execution-model -->', 'concepts.md');
    expect(collectSlotFailures(stopElements, [concepts], 'concepts.md', pending)).toEqual([]);
    expect(
      collectSlotFailures(
        {...stopElements, contributors: ['GPUExample']},
        [concepts],
        'concepts.md',
        pending
      )
    ).toEqual(['GPUExample: expected exactly one marker, found 0']);
    const duplicate = makePage(`## Stop cube\n<!-- lens:${name} -->\n<!-- lens:${name} -->`);
    expect(
      collectSlotFailures(stopElements, [concepts, duplicate], 'concepts.md', pending)
    ).toEqual([`${name}: expected exactly one marker, found 2`]);
    expect(
      collectEntryFailures(
        {...spatialEntry, familyScenarios: {}, pending},
        stopElements,
        pack,
        [],
        [],
        false,
        () => false
      )
    ).toEqual([]);
    const stopScenario = {
      ...scenario,
      id: 'gpu-spatial-analysis.stop-value-cube-recipe',
      entry: spatialEntry.entry,
      element: name
    };
    const completed: PackCoverageData = {
      id: spatialEntry.entry,
      operators: {
        [name]: {
          scope: 'zonal',
          reduction: 'sum',
          variableKinds: {counts: {level: 'ratio', extent: 'extensive'}}
        }
      },
      formulas: {[name]: {formula: 'none', reason: 'Recipe composition shown by its graph'}}
    };
    const page = makePage(
      `### Stop cube\n<!-- lens:${name} -->\n::lens{scenario=${stopScenario.id} rung=graph}`
    );
    const isolatedEntry = {
      ...spatialEntry,
      familyScenarios: {},
      pending
    };
    expect(
      collectEntryFailures(
        isolatedEntry,
        stopElements,
        completed,
        [page],
        [stopScenario],
        false,
        () => true
      )
    ).toEqual([
      `${name}: listed as pending (${pending[name]}) but complete; remove it from pending`
    ]);
    expect(
      collectEntryFailures(
        {...isolatedEntry, pending: {}},
        stopElements,
        completed,
        [page],
        [stopScenario],
        false,
        () => true
      )
    ).toEqual([]);
    expect(
      collectEntryFailures(
        {...isolatedEntry, pending: {}},
        stopElements,
        completed,
        [page],
        [stopScenario],
        false,
        () => false
      )
    ).toEqual([`${name}: (e) missing record ${stopScenario.id} (inline.md:3)`]);
  }

  it('CMP-12: stop-cube pending coverage is element-specific and retires when complete', async () => {
    const spatialEntry = COVERED_ENTRIES.find(
      candidate => candidate.entry === 'gpu-spatial-analysis'
    )!;
    await expectStopCubePendingFixtures(spatialEntry);
    const retiredPending = {...spatialEntry.pending};
    delete retiredPending['addStopValueCubeRecipe'];
    await expectStopCubePendingFixtures({...spatialEntry, pending: retiredPending});
  });

  it('skips pending elements honestly and fails once they are complete', async () => {
    const page = makePage(
      '### Example\n<!-- lens:GPUExample -->\n::lens{scenario=test.example rung=graph}'
    );
    const pack: PackCoverageData = {
      id: 'test',
      operators: {GPUExample: {scope: 'local', reduction: 'none'}},
      formulas: {GPUExample: {formula: 'none', reason: 'Structural operator'}}
    };
    const pending = (reason: string) => ({...entry, pending: {GPUExample: reason}});
    // Missing scenario, docs and formula are skipped; the landed operator is still checked.
    expect(
      collectEntryFailures(
        pending('docs card'),
        elements,
        await entry.loadPack(),
        [],
        [],
        true,
        () => false
      )
    ).toEqual(['GPUExample: (a) missing operator']);
    expect(
      collectEntryFailures(
        pending('pack + formula + scenario'),
        elements,
        await entry.loadPack(),
        [],
        [],
        true,
        () => false
      )
    ).toEqual([]);
    expect(
      collectEntryFailures(
        pending('docs card'),
        elements,
        pack,
        [page],
        [scenario],
        true,
        () => false
      )
    ).toEqual(['GPUExample: listed as pending (docs card) but complete; remove it from pending']);
    expect(
      collectEntryFailures(
        {...entry, pending: {GPUOther: 'docs card'}},
        elements,
        pack,
        [page],
        [scenario],
        true,
        () => false
      )
    ).toEqual(['GPUOther: invalid pending entry (requires an element and what is missing)']);
  });

  it('parses quoted attributes and rejects malformed lists', () => {
    expect(
      parseDirectiveAttributes(
        'scenario=test.example rung=graph caption="A quoted caption" bind=\'page\''
      )
    ).toEqual({scenario: 'test.example', rung: 'graph', caption: 'A quoted caption', bind: 'page'});
    for (const text of [
      'rung=graph trailing',
      'rung="graph',
      'rung=graph rung=datum',
      'caption=unquoted'
    ]) {
      expect(() => parseDirectiveAttributes(text)).toThrow();
    }
  });

  it.each([
    'html',
    'mdx'
  ])('ignores fences and associates %s markers before and after directives', format => {
    const marker = (name: string) =>
      format === 'html' ? `<!-- lens:${name} -->` : `{/* lens:${name} */}`;
    const text = [
      '```md',
      '### Fake',
      marker('Fake'),
      '::lens{rung=bad}',
      '```',
      '~~~md',
      '::lens{rung=bad}',
      '~~~',
      '### Shared',
      '::lens{scenario=test.example rung=graph}',
      marker('GPUExample'),
      '#### How it computes',
      marker('GPUOther'),
      '::lens{scenario=test.example rung=datum}',
      '## Boundary',
      '::lens{scenario=test.example rung=graph}',
      '### Next',
      marker('GPUNext'),
      '::lens{scenario=test.example rung=graph}'
    ].join('\n');
    expect(
      scanLensDirectives('inline.md', text).map(directive => ({
        line: directive.line,
        classes: directive.sectionClasses
      }))
    ).toEqual([
      {line: 10, classes: ['GPUExample', 'GPUOther']},
      {line: 14, classes: ['GPUExample', 'GPUOther']},
      {line: 16, classes: []},
      {line: 19, classes: ['GPUNext']}
    ]);
    expect(scanLensMarkers('inline.md', text)[0]).toEqual({
      name: 'GPUExample',
      line: 11,
      section: {start: 9, end: 14}
    });
  });
});
