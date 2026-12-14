// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// dev-docs/contributor-contract.md section 14: a CPU twin is exported from its family entry point
// together with the operation form of its contributor and the function that does the computation.

import {AnalysisCommandOperation} from '../../../src/analysis-core/operations/cpu-analysis-operation';
import {CPUAnalysisOperation} from '@luma-contributors/analysis/analysis-core';
import {expect, it} from 'vitest';
import * as analysisCore from '../../../src/analysis-core/index';
import * as dataframeAnalysis from '../../../src/dataframe-analysis/index';
import * as geospatialAnalysis from '../../../src/geospatial-analysis/index';
import * as networkAnalysis from '../../../src/gpu-network/index';
import * as spatialAnalysis from '../../../src/gpu-spatial-analysis/index';
import * as terrainAnalysis from '../../../src/gpu-terrain/index';
import * as pointcloudAnalysis from '../../../src/pointcloud-analysis/index';
import * as rasterAnalysis from '../../../src/raster-analysis/index';
import * as splatAnalysis from '../../../src/splat-analysis/index';

const FAMILIES: Record<string, Record<string, unknown>> = {
  'analysis-core': analysisCore,
  'dataframe-analysis': dataframeAnalysis,
  'geospatial-analysis': geospatialAnalysis,
  'gpu-network': networkAnalysis,
  'gpu-spatial-analysis': spatialAnalysis,
  'gpu-terrain': terrainAnalysis,
  'raster-analysis': rasterAnalysis,
  'pointcloud-analysis': pointcloudAnalysis,
  'splat-analysis': splatAnalysis
};

// Independent expected complete-form stems from the reviewed operation matrix (FRM-14), plus
// the merged SpatialPanelErrorMaximumLikelihood family. Do not derive this list from exports:
// deleting every form of a subject must still fail. Case is part of each public name.
const COMPLETE_FORMS: Record<string, readonly string[]> = {
  'analysis-core': ['EnsembleCMAESBatch', 'PoseLeastSquares'],
  'geospatial-analysis': [],
  'pointcloud-analysis': [],
  'splat-analysis': [],
  'dataframe-analysis': `
    ClassBreaks ColumnQuantiles CoregionalizationFit Inequality RipleyEnvelope SpaceTimeDiggleTest
    ParetoRanking
    VariogramModelFit
  `
    .trim()
    .split(/\s+/),
  'gpu-network': `
    AlternativeRoutes KShortestPaths MapMatching NetworkCentrality NetworkCostMatrix
    NetworkCirculation NetworkCostTable NetworkFlow NetworkLouvain NetworkPathExtraction NetworkPointRouting
    NetworkRationalAccess NetworkReachability NetworkServiceAreas NetworkStructure
    NetworkStopTour
    NetworkTimeRouting NetworkTravelTimePercentiles RadiationFlowModel
    TrafficAssignment
  `
    .trim()
    .split(/\s+/),
  'gpu-spatial-analysis': `
    AZPRegions BrownianBridgeUtilization CellMeasures ConditionalGaussianSimulation
    ConstrainedDelaunayTriangulation ContiguityWeights ContinuousSpatialSample
    ContinuousSurveyResponse
    ConvexStraightSkeleton DelaunayTessellation EnsembleScores GeodesicPairs HealpixPointToCell
    KrigingMutualInformation
    KrigingVarianceReduction
    LabelPoint LineLoopRemoval LineSimplification LocalFrameProjection LocalRegressionPrediction LocationAllocation
    LocationChangePoints MantelTest MapColoring MaxPRegions MaximumInscribedCircle MinimumBounds
    MobilityIndicators ModalSplit MultimodalAnalogueSearch MultipleTestingAdjustment
    MultiscaleGeographicallyWeightedRegression NeighborhoodSummary NestedInterpolationValidation
    NormalizeGeometry NormalizePolygons OPTICS OffsetCurveComponents OrdinaryLeastSquares
    PettittTest PointPatternEnvelope PointToCell PoissonDiskSampleElimination PolygonTriangulation PopulationSupportAlignment
    ProbitRegression RankMarkov RatioConcaveHull RestrictedRegimeRegression S2CapCovering
    S2PolygonCovering SeeminglyUnrelatedRegression SegmentSnap ShapeDescriptors SinkhornDivergence
    SkaterRegions SpaceTimeHawkes SpatialBalancedSample SpatialCrossValidation SpatialErrorGM
    SpatialErrorMaximumLikelihood SpatialInteraction SpatialInterferenceSensitivity
    SpatialLagImpacts SpatialLagMaximumLikelihood
    SpatialPanelErrorMaximumLikelihood SpatialPanelErrorRandomEffectsMaximumLikelihood
    DynamicSpatialPanelRegression
    GlobalPoissonGLM
    SpatialPanelLagMaximumLikelihood SpatialRegressionDiagnostics
    SpatialSampleLocalVariance
    SpatialSyntheticControl
    SpatialTwoStageLeastSquares SpatialWeightsAlgebra SpatialWeightsTraces SpatialWeightsValidation
    SphericalArcOverlay TrackSimilarity TrajectoryKalman TrajectoryLocations TrajectoryRecursions
    TrajectoryRestriction TrajectorySegments TrajectorySplit TrajectoryStaypoints TrajectoryThinning
    TransitionDiagnostics VecchiaFisherScoring VecchiaLogLikelihood VecchiaSpaceTimeLogLikelihood
    VectorStraightSkeleton WardRegions
  `
    .trim()
    .split(/\s+/),
  'gpu-terrain': `
    ProfilePeaks SolarPosition TerrainBranchingFlow TerrainBreach TerrainCatchmentSummary
    TerrainDepressionHierarchy TerrainFlow TerrainFlowDistance TerrainPeakProminence
    TerrainStreamOrder TerrainWatersheds
  `
    .trim()
    .split(/\s+/),
  'raster-analysis': `
    CostDistance CostDistancePath Isolines RasterFillHoles RasterFractionalZonalDistribution
    RasterFractionalZonalStatistics RasterGeometricMedianComposite RasterMedoidComposite
    RasterReconstruction RasterRegionGraph RasterWalkingCost RasterWatershedSegmentation Streamlines
  `
    .trim()
    .split(/\s+/)
};

// These deliberately have no complete named class pair. Keep the partial and prepared-only
// routes explicit so that extra exports cannot conceal a missing complete form.
const PARTIAL_FORMS = [
  ['GPUBufferSelection', 'computeBufferSelectionOnCPU'],
  ['GPUGaussianPredictiveScores', 'computeGaussianPredictiveScoresOnCPU'],
  ['GPULineLengthPerPolygon', 'computeLineLengthPerPolygonOnCPU'],
  ['GPUNearestFeatureJoin', 'computeNearestFeatureJoinOnCPU'],
  ['GPUPointInPolygonJoin', 'computePointInPolygonJoinOnCPU', 'computePointInPolygonCountsOnCPU'],
  [
    'addPointsInPolygonsChoroplethRecipe',
    'computePointsInPolygonsChoroplethOnCPU',
    'createPointsInPolygonsChoroplethOperation',
    'createCPUPointsInPolygonsChoroplethOperation'
  ],
  ['GPUSpatialPredicateJoin', 'computeSpatialPredicateJoinOnCPU']
] as const;
const PREPARED_ONLY_FORMS = [
  'GPUContiguityWeights',
  'preparePolygonContiguityTopology',
  'computePolygonContiguityOnCPU'
] as const;

// Public graph adapters for GPU workloads without a supported CPU operation. Keep these
// independent of the live exports so either a missing adapter or an unreviewed twin fails.
const GPU_ONLY_FORMS: Record<string, readonly string[]> = {
  'geospatial-analysis': ['A5CellAggregation', 'A5PointToCell'],
  'gpu-spatial-analysis': [
    'FlowCartogram',
    'IndicatorKriging',
    'LocalKriging',
    'MeshDifferentialOperators',
    'MeshHelmholtzHodge',
    'MeshSignedDistanceField',
    'TINGrid',
    'MeshSimplification',
    'PoissonDiskSample'
  ],
  'splat-analysis': ['SplatDepthCamera', 'SplatCrossSection'],
  'pointcloud-analysis': [
    'ObjectRelations',
    'ObjectTracks3D',
    'PointCloudPlaneSegmentation',
    'PointCloudSurfaces'
  ],
  'raster-analysis': [
    'CrowdSimulation',
    'CrossViewPointQuery',
    'DFineObjectDetectionHead',
    'DepthReprojection',
    'DepthUnprojection',
    'ImageDenseFeatures',
    'ImageFeatureMatch',
    'ImageFeatureMatchLightGlue',
    'ImageGeometryEstimate',
    'ImageObjectDetection',
    'ImageMultiviewDepth',
    'ImagePlaneSweepDepth',
    'ImageSegmentAnything',
    'ImageSegmentAnything2',
    'MPPIController',
    'PointAttributeSample',
    'RasterBlockCodec',
    'RasterGalileoEncoder',
    'RasterBlockCompressedStatistics',
    'RasterEmbeddingChangeClassifier',
    'RasterMaskWarp',
    'RasterMonocularDepth',
    'RasterOpticalFlow',
    'RasterPrithviEncoder',
    'RasterSceneFlow',
    'RasterStructureTensor',
    'RasterTopographicCorrection',
    'RasterTravelTime',
    'RepresentationErrorReport',
    'ScalarFieldPersistence',
    'SegmentationTopologyCleanup',
    'SignedDistanceField',
    'TensorFieldEigen',
    'TesseraNanoEncoder',
    'TwoViewTriangulation',
    'VideoPointTracking',
    'VideoSegmentAnything',
    'VariationalHyperbolicLCS'
  ]
};

function qualifyForm(family: string, name: string): string {
  return `@luma-contributors/analysis/${family}:${name}`;
}

function getExpectedForms(): Set<string> {
  const expected = new Set<string>();
  expected.add(qualifyForm('analysis-core', 'computeEnsembleCMAESOnCPU'));
  for (const [family, stems] of Object.entries(COMPLETE_FORMS)) {
    for (const stem of stems) {
      for (const name of [
        `GPU${stem}`,
        stem === 'LocationAllocation'
          ? 'GPULocationAllocationGraphOperation'
          : `GPU${stem}Operation`,
        `CPU${stem}Operation`,
        `compute${stem}OnCPU`
      ]) {
        expected.add(qualifyForm(family, name));
      }
    }
  }
  for (const name of [...PARTIAL_FORMS.flat(), ...PREPARED_ONLY_FORMS]) {
    expected.add(qualifyForm('gpu-spatial-analysis', name));
  }
  expected.add(qualifyForm('gpu-spatial-analysis', 'computeSpatialDifferenceInDifferencesOnCPU'));
  expected.add(qualifyForm('gpu-network', 'computeNearestSegmentOnCPU'));
  for (const name of [
    'GPUSegregationCounterfactualTables',
    'GPUSegregationCounterfactualOperation',
    'CPUSegregationCounterfactualOperation',
    'computeSegregationCounterfactualOnCPU',
    'GPUSegregationChange',
    'GPUTwoGroupSegregationChangeOperation'
  ]) {
    expected.add(qualifyForm('gpu-spatial-analysis', name));
  }
  for (const name of [
    'CPUPairwiseResistanceOperation',
    'computePairwiseResistanceOnCPU',
    'CPUResistanceConnectivityOperation',
    'computeResistanceConnectivityOnCPU',
    'computeResistanceCellCurrentsOnCPU'
  ]) {
    expected.add(qualifyForm('gpu-spatial-analysis', name));
  }
  for (const [family, stems] of Object.entries(GPU_ONLY_FORMS)) {
    for (const stem of stems) {
      expected.add(qualifyForm(family, `GPU${stem}`));
      expected.add(qualifyForm(family, `GPU${stem}Operation`));
    }
  }
  for (const name of [
    'GPUInstanceDeduplication',
    'GPUInstanceDeduplicationOperation',
    'CPUInstanceDeduplicationOperation',
    'GPURPC00BForward',
    'CPURPCGeographicToPixelOperation',
    'CPURPCPixelToGeographicOperation',
    'computeRPCGeographicToPixelOnCPU',
    'computeRPCPixelToGeographicOnCPU',
    'computeBoxInstanceDeduplicationOnCPU'
  ]) {
    expected.add(qualifyForm('raster-analysis', name));
  }
  // Perception metrics run on the GPU; HOTA association is a standalone host reference.
  expected.add(qualifyForm('raster-analysis', 'GPUPerceptionMetrics'));
  expected.add(qualifyForm('raster-analysis', 'computePerceptionHOTAOnCPU'));
  // Wave raster contributors pair with standalone CPU references. The nearshore step
  // uses resident state across encodings, outside the mixed-execution operation bridge.
  for (const stem of [
    'NearshoreWaves',
    'WaveRefraction',
    'WaveBreaking',
    'SurfZoneMetrics',
    'WaveKinematicBathymetry'
  ]) {
    expected.add(qualifyForm('raster-analysis', `GPU${stem}`));
    expected.add(qualifyForm('raster-analysis', `compute${stem}OnCPU`));
  }
  for (const name of [
    'GPUAdaptiveS2PredicateFilter',
    'createAdaptiveS2PredicateOperations',
    'CPUAdaptiveS2PredicateOperation',
    'computeAdaptiveS2PredicatesOnCPU',
    'CPUS2CoveringMinimizationOperation',
    'GPUS2CoveringMinimization',
    'GPUS2CoveringMinimizationOperation',
    'computeS2CoveringMinimizationOnCPU'
  ]) {
    expected.add(qualifyForm('geospatial-analysis', name));
  }
  for (const name of ['CPUA5PointToCellOperation', 'computeA5PointToCellOnCPU']) {
    expected.add(qualifyForm('geospatial-analysis', name));
  }
  return expected;
}

it('analysis-core exports the operation form and the CPU row helpers', () => {
  for (const name of [
    'GPUContributorOperation',
    'getCPUOperationFloat32Rows',
    'getCPUOperationInt32Rows',
    'getCPUOperationUint32Rows',
    'validateOperationGraphNames'
  ]) {
    expect((analysisCore as Record<string, unknown>)[name], name).toBeDefined();
  }
});

function assertOperationForms(families = FAMILIES): void {
  const expected = getExpectedForms();
  const observed = new Set<string>();
  for (const [family, exports] of Object.entries(families)) {
    for (const [name, value] of Object.entries(exports)) {
      const qualified = qualifyForm(family, name);
      if (qualified === qualifyForm('analysis-core', 'CPUAnalysisOperation')) {
        expect(value).toBe(CPUAnalysisOperation);
        continue;
      }
      const isGPUOperation =
        typeof value === 'function' &&
        name !== 'GPUContributorOperation' &&
        value.prototype instanceof AnalysisCommandOperation;
      if (
        expected.has(qualified) ||
        /^CPU\w+Operation$/.test(name) ||
        /^compute\w+OnCPU$/.test(name) ||
        /^create(?:CPU)?\w+Operation$/.test(name) ||
        isGPUOperation
      ) {
        observed.add(qualified);
        expect(typeof value, qualified).toBe('function');
        if (/^CPU\w+Operation$/.test(name)) {
          expect(
            (value as {prototype: unknown}).prototype instanceof CPUAnalysisOperation,
            qualified
          ).toBe(true);
        } else if (/^GPU\w+(?:Graph)?Operation$/.test(name)) {
          expect(isGPUOperation, qualified).toBe(true);
        } else if (/^GPU/.test(name)) {
          // Direct contributors implement the public command-node producer contract. A callable
          // export alone is insufficient: arrow functions and unrelated classes are not forms.
          expect(
            typeof (value as {prototype?: {getCommandNodes?: unknown}}).prototype?.getCommandNodes,
            `${qualified} implements getCommandNodes`
          ).toBe('function');
        }
      }
    }
  }
  expect(
    [...expected].filter(name => !observed.has(name)),
    'missing public forms'
  ).toEqual([]);
  expect(
    [...observed].filter(name => !expected.has(name)),
    'unexpected public forms'
  ).toEqual([]);
  expect([...observed].sort()).toEqual([...expected].sort());
}

it('every exported CPU twin comes with its GPU operation form and its compute function', () => {
  assertOperationForms();
});

it('detects complete CPU forms removed even when the former count floor still passes', () => {
  const families = Object.fromEntries(
    Object.entries(FAMILIES).map(([family, exports]) => [family, {...exports}])
  );
  delete families['gpu-network']['CPUKShortestPathsOperation'];
  delete families['dataframe-analysis']['CPUCoregionalizationFitOperation'];
  delete families['gpu-spatial-analysis']['CPUPopulationSupportAlignmentOperation'];
  expect(() => assertOperationForms(families)).toThrow();
});

it('compares form names case-sensitively and in both directions', () => {
  const families = Object.fromEntries(
    Object.entries(FAMILIES).map(([family, exports]) => [family, {...exports}])
  );
  const network = families['gpu-network'];
  network['computeNetworkFlowOnCpu'] = network['computeNetworkFlowOnCPU'];
  delete network['computeNetworkFlowOnCPU'];
  expect(() => assertOperationForms(families)).toThrow();
  network['computeNetworkFlowOnCPU'] = network['computeNetworkFlowOnCpu'];
  delete network['computeNetworkFlowOnCpu'];
  network['computeUnlistedOnCPU'] = () => {};
  expect(() => assertOperationForms(families)).toThrow();
});

it('requires the contributor side of partial forms and the command-node producer contract', () => {
  const families = Object.fromEntries(
    Object.entries(FAMILIES).map(([family, exports]) => [family, {...exports}])
  );
  delete families['gpu-spatial-analysis']['GPUNearestFeatureJoin'];
  expect(() => assertOperationForms(families)).toThrow();
});

it('rejects an arbitrary function in place of a complete-form GPU contributor', () => {
  const families = Object.fromEntries(
    Object.entries(FAMILIES).map(([family, exports]) => [family, {...exports}])
  );
  families['gpu-network']['GPUNetworkFlow'] = () => 0;
  expect(() => assertOperationForms(families)).toThrow();
});

it('checks public families with no expected forms for unexpected operations', () => {
  for (const family of [
    'analysis-core',
    'geospatial-analysis',
    'pointcloud-analysis',
    'splat-analysis'
  ]) {
    expect(Object.hasOwn(FAMILIES, family), family).toBe(true);
    const families = Object.fromEntries(
      Object.entries(FAMILIES).map(([name, exports]) => [name, {...exports}])
    );
    families[family]['CPUUnexpectedOperation'] = networkAnalysis.CPUNetworkFlowOperation;
    expect(() => assertOperationForms(families)).toThrow();
  }
});
