// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUAnalysisQuestion} from './analysis-experience-types';
import {
  HYDROCLIMATE_OPERATORS,
  WATER_OPTICS_OPERATORS,
  RIVER_HYDRAULICS_OPERATORS,
  LANDSCAPE_WINDOW_OPERATORS,
  RADAR_DEFORMATION_OPERATORS
} from '../all-entry-points/environmental-raster-metadata';

/**
 * Operators whose question the rules below get wrong or cannot see. The first question is the
 * primary one. Overrides also bypass the stage veto, so an analysis that lives in a transforming
 * family is named here. A second question is listed only where a user asking it would be glad to
 * be offered the operator.
 */
export const OPERATOR_QUESTION_OVERRIDES: ReadonlyMap<string, readonly GPUAnalysisQuestion[]> =
  new Map<string, readonly GPUAnalysisQuestion[]>([
    // These models estimate a local value, even when the name includes solar radiation.
    ...Object.keys(HYDROCLIMATE_OPERATORS).map(name => [name, ['what-is-at-each-place']] as const),
    ...Object.keys(WATER_OPTICS_OPERATORS).map(name => [name, ['what-is-at-each-place']] as const),
    ...Object.keys(RIVER_HYDRAULICS_OPERATORS).map(
      name => [name, ['how-it-moves', 'what-is-at-each-place']] as const
    ),
    ...Object.keys(LANDSCAPE_WINDOW_OPERATORS).map(
      name => [name, ['what-is-at-each-place']] as const
    ),
    ...Object.keys(RADAR_DEFORMATION_OPERATORS).map(
      name => [name, ['what-changed', 'what-is-at-each-place']] as const
    ),
    ['GPUSplatRayGrid', ['prepare-data']],
    ['GPUSplatCrossSection', ['shape-of-the-surface']],
    ['GPUSplatChangeDetection', ['what-changed']],
    ['GPUTerrainDEMDifference', ['what-changed']],
    ['GPUBayesianChangeAccumulation', ['what-changed']],
    ['GPUSplatOutlierDetection', ['where-significant']],
    ['GPUSplatClustering', ['which-groups-or-regions']],
    ['GPUSplatSemanticComponents', ['which-groups-or-regions']],
    ['GPUSplatTrainingStep', ['what-is-at-each-place']],
    ['GPUSplatWalkableSurface', ['which-groups-or-regions', 'shape-of-the-surface']],
    ['GPUSplatFeatureLifting', ['what-is-at-each-place']],
    ['GPUSplatCodebookEncode', ['prepare-data']],
    ['GPUSplatCodebookQuery', ['what-is-at-each-place']],
    ['GPUSplatRelight', ['what-is-at-each-place']],
    // Methods where the statistic is a test but the user wants a map of places.
    ['GPUEmergingHotSpots', ['what-changed', 'where-significant']],
    ['GPUSpaceTimeLocalMoran', ['where-significant', 'what-changed']],
    ['GPUSegregationChange', ['what-changed', 'where-significant']],
    ['CPUPairwiseResistanceOperation', ['what-is-near-or-reachable']],
    ['GPUSpaceTimeRelativeRisk', ['where-concentrated', 'where-significant']],
    ['GPUExpectationBasedSpaceTimeScan', ['where-significant', 'what-changed']],
    ['addSpaceTimeHotSpotsRecipe', ['where-significant', 'what-changed']],
    ['addRateClusterMapRecipe', ['where-significant', 'how-much-per-area']],
    ['addExcessRiskRecipe', ['how-much-per-area', 'where-significant']],
    ['GPUSpatialScanStatistic', ['where-significant', 'where-concentrated']],
    ['GPUDBSCAN', ['which-groups-or-regions', 'where-concentrated']],
    ['GPUHDBSCAN', ['which-groups-or-regions', 'where-concentrated']],
    ['GPUEmbeddingMixture', ['which-groups-or-regions']],
    ['GPUPointMinimumSpanningForest', ['which-groups-or-regions']],
    ['GPUOPTICS', ['which-groups-or-regions', 'where-concentrated']],
    ['GPUSpaceTimeHawkes', ['where-concentrated', 'what-changed']],
    // A utilisation distribution is a density of where a tracked animal or vehicle spends time.
    ['GPUBrownianBridgeUtilization', ['where-concentrated', 'how-it-moves']],
    ['GPUUtilizationVolumeIsopleths', ['where-concentrated', 'how-it-moves']],
    ['GPUVariationalHyperbolicLCS', ['how-it-moves']],
    // Joins: only the polygon join is an aggregation; the rest relate or prepare.
    ['GPUSpatialJoinCandidates', ['prepare-data']],
    ['GPUSpatialJoinPrepared', ['prepare-data']],
    // A key join that lines population rows up with their support units, not a per-area measure.
    ['GPUPopulationSupportAlignment', ['prepare-data']],
    ['GPUPairGather', ['prepare-data']],
    ['GPUOffsetExpansion', ['prepare-data']],
    ['GPUBoundsFilter', ['prepare-data']],
    ['GPUSpatialPredicateJoin', ['what-is-near-or-reachable']],
    ['GPUProbabilisticGeometry', ['what-is-near-or-reachable']],
    ['GPUPointInPolygonJoin', ['how-much-per-area']],
    // Change of support moves totals between areas; it lives in a transforming family.
    ['GPUArealInterpolation', ['how-much-per-area']],
    ['GPUPycnophylacticInterpolation', ['how-much-per-area', 'value-where-unmeasured']],
    ['GPULocalRegressionPrediction', ['value-where-unmeasured']],
    ['GPUKrigingVarianceReduction', ['what-is-at-each-place']],
    ['GPUKrigingMutualInformation', ['what-is-at-each-place']],
    ['GPUSpatialSampleLocalVariance', ['how-much-per-area']],
    ['GPUContinuousSurveyResponse', ['prepare-data']],
    ['GPUSpatialCrossValidatedOLS', ['how-related']],
    ['GPUSpatialPanelErrorRandomEffectsMaximumLikelihood', ['how-related']],
    ['GPUSensitivityIndices', ['how-related']],
    ['GPUMultimodalAnalogueSearch', ['how-related']],
    ['GPUSpatialInteraction', ['how-it-moves', 'how-related']],
    ['GPUSpatialSyntheticControl', ['what-changed', 'how-related']],
    ['GPUSpatialInterferenceSensitivity', ['what-changed', 'how-related']],
    ['GPUAdaptiveTimeStep', ['how-it-moves']],
    ['GPUActiveSetPropagation', ['how-it-moves']],
    ['GPUFlowPathlines', ['how-it-moves']],
    ['GPUFlowRibbonFrames', ['how-it-moves']],
    // Raster layers that say what is on the ground, or how a place scores, sit in transforming families.
    ['GPUWeightedOverlay', ['what-is-at-each-place']],
    ['GPUCompositeScore', ['what-is-at-each-place']],
    ['GPUParetoRanking', ['what-is-at-each-place']],
    ['GPUAreaAdjustedAccuracy', ['how-much-per-area']],
    ['GPURobustFacilityChoice', ['what-is-at-each-place']],
    ['GPUFacilityScenarioEvaluation', ['what-is-at-each-place']],
    // Reductions across arbitrary bands describe each cell; dates are not part of the input contract.
    ['GPURasterCellStatistics', ['what-is-at-each-place']],
    ['GPURasterBlockCompressedStatistics', ['how-much-per-area', 'what-is-at-each-place']],
    ['GPURepresentationErrorReport', ['what-is-at-each-place']],
    ['GPURasterEmbeddingHead', ['what-is-at-each-place']],
    ['GPURasterEmbeddingAnomaly', ['what-is-at-each-place']],
    ['GPURasterPredictionConfidence', ['what-is-at-each-place']],
    ['GPURasterGaussianExceedance', ['what-is-at-each-place']],
    ['GPURasterChangeSignificance', ['what-changed', 'where-significant']],
    ['GPUImageObjectDetection', ['what-is-at-each-place']],
    ['GPUDFineObjectDetectionHead', ['what-is-at-each-place']],
    ['GPUContourBoxplot', ['shape-of-the-surface']],
    ['GPUEnsembleKalmanFilter', ['value-where-unmeasured']],
    ['GPUEmbeddingFewShotClassifier', ['what-is-at-each-place']],
    ['GPUPredictionReconciliation', ['what-changed']],
    // Mean-difference merging produces groups of adjacent raster regions.
    ['GPURasterRegionGraph', ['which-groups-or-regions']],
    ['GPURasterSuperpixels', ['which-groups-or-regions']],
    ['GPUTileSeamReconciliation', ['which-groups-or-regions']],
    // Cell minima/maxima measure terrain, surface and canopy; height measures distance above ground.
    ['GPUPointCloudSurfaces', ['shape-of-the-surface']],
    ['GPUPointCloudHeight', ['shape-of-the-surface']],
    ['GPUPointCloudGroundHeight', ['shape-of-the-surface']],
    ['GPUPointCloudClothGround', ['shape-of-the-surface', 'what-is-at-each-place']],
    ['GPUPointCloudRuleClassification', ['what-is-at-each-place']],
    ['GPUMeshDifferentialOperators', ['what-is-near-or-reachable', 'shape-of-the-surface']],
    ['GPUMeshHelmholtzHodge', ['how-it-moves']],
    ['GPUMeshMeasures', ['shape-of-the-surface']],
    // These contributors reduce rows to cell counts, sums and means, rather than construct cell keys.
    ['GPUHealpixCellAggregation', ['how-much-per-area']],
    ['GPUValueCube', ['how-much-per-area']],
    ['GPURasterFocalPairs', ['how-related']],
    // A transport distance between two mass fields compares them, as a period comparison does.
    ['GPUSinkhornDivergence', ['what-changed']],
    ['GPURasterSnapshotCovariance', ['how-related', 'what-changed']],
    ['GPURasterEOFProjection', ['what-changed', 'how-related']],
    ['GPURasterEmbeddingTrajectory', ['what-changed']],
    ['GPUObjectLineage', ['what-changed']],
    ['GPUObjectLineageChange', ['what-changed']],
    ['GPUGeographicDistribution', ['where-concentrated']],
    ['GPUNetworkCentrality', ['what-is-near-or-reachable']],
    ['GPUNetworkCirculation', ['how-it-moves']],
    ['GPUTrafficAssignment', ['how-it-moves']],
    ['GPUNetworkLouvain', ['which-groups-or-regions']],
    ['GPUGraphNeuralOperator', ['what-is-at-each-place']],
    ['GPUTerrainWatersheds', ['how-it-moves', 'which-groups-or-regions']],
    ['TerrainPagedBranchingFlow', ['how-it-moves']],
    ['GPUCrowdSimulation', ['how-it-moves', 'where-concentrated']],
    ['GPUParticleFootprint', ['how-it-moves', 'where-concentrated']],
    ['GPUTerrainCatchmentSummary', ['how-much-per-area']],
    ['GPUTerrainTraversabilityCost', ['what-is-near-or-reachable']],
    ['GPUTerrainRockfallEnsemble', ['how-it-moves', 'what-is-near-or-reachable']],
    ['createGPUTerrainRunoffCMAESModel', ['how-related', 'how-it-moves']],
    ['GPUTerrainRunoffMultilevelMonteCarlo', ['how-it-moves']],
    ['GPUTerrainRunoffEnsemble', ['how-it-moves', 'what-is-at-each-place']],
    ['GPUVegetationStandModel', ['what-is-at-each-place']],
    ['GPUPointCloudChange', ['what-changed']],
    ['GPUSolarPosition', ['prepare-data']],
    ['addLandscapeMetricsRecipe', ['how-much-per-area']],
    ['addClusterAndOutlineRecipe', ['which-groups-or-regions']],
    ['addBuildingTessellationRecipe', ['prepare-data']],
    ['addBuildingTessellationReferenceRecipe', ['prepare-data']],
    ['addLocalBuildingTessellationRecipe', ['prepare-data']],
    ['addFleetDwellRecipe', ['how-it-moves', 'how-much-per-area']],
    ['addPointsInPolygonsChoroplethRecipe', ['how-much-per-area']]
  ]);
