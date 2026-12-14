// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {GPUNetworkAudit} from '../../../src/gpu-network/index';
import {GPUNetworkDeltaSteppingRouting} from '../../../src/gpu-network/network-optimization/index';
import {GPURasterTopographicCorrection} from '../../../src/raster-analysis/topographic-correction/index';
import {
  GPU_TERRAIN_SLOPE_STABILITY_PARAMETER_LENGTH,
  GPUTerrainSlopeStability
} from '../../../src/gpu-terrain/index';
import {createDeltaSteppingRoutingAuditProps} from './cases-coverage-network-movement';
import {createNetworkAuditProps} from './cases-network';
import {createTopographicCorrectionAuditProps} from './cases-raster';
import {createTerrainSlopeStabilityAuditProps} from './cases-terrain';
import {createKernelAuditContext, getAuditResourceCounts} from './kernel-audit-context';
import {KERNEL_AUDIT_CASES} from './kernel-audit-cases';
import {KERNEL_AUDIT_REJECTIONS, type KernelAuditRejection} from './kernel-audit-rejections';
import {KERNEL_AUDIT_REJECTION_CONTRACTS} from './kernel-audit-rejection-contracts';
import {auditKernelCase, formatKernelAuditFindings} from './kernel-audit-runner';

const rejectionLabel = ({exportName, name}: KernelAuditRejection) => `${exportName} ${name}`;
const splatRejectionModules = import.meta.glob<Record<string, readonly KernelAuditRejection[]>>(
  './rejections-splat-*.ts',
  {eager: true}
);
const splatRejections = Object.entries(splatRejectionModules).flatMap(([path, exports]) => {
  const area = path.slice('./rejections-'.length, -'.ts'.length);
  const exportName = `${area.toUpperCase().replaceAll('-', '_')}_REJECTIONS`;
  return exports[exportName];
});
const splatLabels = new Set(splatRejections.map(rejectionLabel));

it('registers each splat refusal with its owner’s matcher and a structured contract', () => {
  expect(splatLabels.size).toBe(splatRejections.length);
  const registered = KERNEL_AUDIT_REJECTIONS.filter(({exportName}) =>
    exportName.startsWith('GPUSplat')
  );
  expect(registered.map(rejectionLabel).sort()).toEqual([...splatLabels].sort());

  const registeredByLabel = new Map(registered.map(row => [rejectionLabel(row), row]));
  for (const rejection of splatRejections) {
    const label = rejectionLabel(rejection);
    const registeredRejection = registeredByLabel.get(label);
    expect(registeredRejection, label).toMatchObject(rejection);
    expect(registeredRejection?.phase, label).toBeDefined();
    expect(registeredRejection?.validation, label).toBeDefined();
  }
});

it('VAL-12/13 has an exact reviewed phase and structured contract for every rejection', () => {
  const labels = KERNEL_AUDIT_REJECTIONS.map(rejectionLabel);
  expect(Object.keys(KERNEL_AUDIT_REJECTION_CONTRACTS).sort()).toEqual(labels.sort());
  // The four exact-trace command-budget refusals were reviewed after the original migration.
  const reviewedTraceLabels = [
    'GPUSpatialWeightsTraces exact gram false next batch above the command limit',
    'GPUSpatialWeightsTraces exact gram false binding-limited rows exceed the command limit',
    'GPUSpatialWeightsTraces exact gram true next batch above the command limit',
    'GPUSpatialWeightsTraces exact gram true binding-limited rows exceed the command limit'
  ];
  const structuredLabels = KERNEL_AUDIT_REJECTIONS.filter(rejection => rejection.validation).map(
    rejectionLabel
  );
  const reviewedRasterLabels = [
    'GPURasterMapDisagreement radius above the maximum',
    'GPURasterMapDisagreement one cell above the storage binding limit',
    'GPURasterPenmanMonteith one cell above the storage binding limit',
    'GPURasterZonalDistribution zones above the maximum',
    'GPURasterQualityMask one cell above the packed plane limit',
    'GPUEmbeddingFewShotClassifier edit capacity above the maximum',
    'GPUEmbeddingFewShotClassifier kNN search work above the maximum',
    'GPUCrowdSimulation one time step above the maximum graph horizon',
    'GPUSplineTrajectoryFit controls above the maximum',
    'GPUSplineTrajectoryFit samples per span above the maximum',
    'GPUSplineTrajectoryFit iterations above the maximum',
    'GPUMPPIController one step above the maximum horizon',
    'GPUMPPIController one rollout above the maximum batch',
    'GPUMPPIController contribution scratch one byte above the device binding limit',
    'GPURasterEmbeddingChangeClassifier cosine input exceeds packed binding limit',
    'GPURasterEmbeddingChangeClassifier learned total scratch exceeds budget',
    'GPURasterBlockCodec grid cell count above the maximum',
    'GPURasterBlockCodec compressed view shorter than one complete stream',
    'GPUGalileoRadarNormalize grid above the pixel maximum',
    'GPURasterLeeSpeckleFilter radius above the maximum',
    'GPURasterBackscatter grid above the pixel maximum',
    'GPURasterChangeSignificance grid cell count above the maximum',
    'GPURasterGaussianExceedance grid cell count above the maximum',
    'GPUTesseraRadarPack calendar shorter than acquisition count',
    'GPURasterToPoints positions view longer than ID capacity',
    'GPURasterToPoints placement view shorter than six words',
    'GPURasterPrithviEncoder acquisition count above the maximum',
    'GPURasterPrithviEncoder grid axis above the maximum',
    'GPURasterSceneFlow grid width above the maximum',
    'GPURasterSceneFlow grid pixel count above the maximum',
    'GPURasterTrainingFold bin count above the maximum',
    'GPURasterTrainingSamples patch radius above the maximum',
    'GPUVideoPointTracking model axis is not a multiple of sixteen',
    'GPUVideoPointTracking round budget above the configured schedule',
    'GPUVideoPointTracking backbone activation scratch above the core binding limit',
    'GPUVariationalHyperbolicLCS iteration budget above the maximum',
    'GPURoadEndpointStitching retracing window above the maximum',
    'GPURoadEndpointStitching packed affine shorter than the declared shape',
    'GPUDifferentiableFieldSampling queries above the maximum',
    'GPUFlowParameterInverse observations above the maximum',
    'GPUFlowParameterInverse trials above the maximum',
    'GPURasterBlockCompressedStatistics focal radius above the maximum',
    'GPURPC00BForward packed camera shorter than the declared shape',
    'GPURasterWindowReduction histogram edges above the maximum',
    'GPURasterWindowReduction float sum output shorter than the digit layout',
    'GPURasterWindowReduction integer preparation exceeds available storage bindings',
    'GPURasterBlockCompressedStatistics compressed view shorter than one complete stream',
    'GPUImageFeatureMatch image width above the maximum',
    'GPUImageFeatureMatch affine hypotheses above the maximum',
    'GPUDepthOdometry first grid width above the maximum',
    'GPUDepthOdometry match capacity above the maximum',
    'GPUImageHeightSurface relative oblique with ground controls above the maximum',
    'GPUImageSkyline RGB scratch above the core binding limit',
    'GPURasterOrthorectification destination cell count above the maximum',
    'GPURasterOrthorectification parameter view one word short',
    'GPUVideoSegmentAnything2 memory capacity above the maximum',
    'addPromptExtractionRecipe grid cell count above the maximum',
    'addPromptExtractionRecipe point count above the maximum',
    'addPromptExtractionRecipe prompt view shorter than the declared shape',
    'addRasterObjectClassificationRecipe band count above the maximum',
    'GPUTinyCLIPEncoder text context above the maximum',
    'GPUTinyCLIPDetectionSelection detector capacity above the maximum',
    'GPUTinyCLIPDetectionSelection pixel box view shorter than the declared shape',
    'addTinyCLIPPromptExtractionRecipe total prompt slots above the maximum',
    'GPURasterPansharpen grid cell count above the maximum',
    'GPURasterEndmemberDiscovery iteration budget above the maximum',
    'GPURasterSpectralISRA iteration budget above the maximum',
    'GPURasterSpectralNMF iteration budget above the maximum',
    'GPURasterPansharpen HPF box side above the maximum',
    'GPURasterDenseDisplacement radius above the maximum',
    'GPURasterDenseDisplacement warp budget above the maximum',
    'GPURasterDenseDisplacement moment scratch above the device binding limit',
    'GPURasterSimilarityRegistration grid width above the maximum',
    'GPURasterSimilarityRegistration pyramid depth above the short-side maximum',
    'GPURasterSimilarityRegistration tile width is not a power of two',
    'GPURasterSimilarityRegistration tile count above the maximum',
    'GPURasterGCPWarp image controls lose design rank',
    'GPURasterGCPWarp ground controls lose transform rank',
    'GPURasterMaskWarp grid width above the maximum',
    'GPURasterMaskWarp grid height above the maximum',
    'GPURasterMaskWarp grid pixel count above the maximum',
    'GPUImagePlaneSweepDepth view count above the maximum',
    'GPUImagePlaneSweepDepth plane count above the maximum',
    'GPUImagePlaneSweepDepth hypothesis count above the maximum',
    'GPUImagePlaneSweepDepth grid width above the maximum',
    'GPUImageHazeFit sample scratch above the core binding limit',
    'GPUImageHazeFit robust rounds above the iteration limit',
    'GPURepresentationErrorReport tile side above the maximum',
    'GPURepresentationErrorReport tile count above the maximum',
    'GPUScalarFieldPersistence grid cell count above the maximum',
    'GPUScalarFieldPersistence label view below the grid cell count',
    'GPUScalarFieldPersistence status view longer than one row',
    'GPUScalarFieldPersistence child table above the device binding limit',
    'GPUVectorFieldTopology interpolation cells above the maximum',
    'GPUVectorFieldTopology critical point capacity above the maximum',
    'GPUSignedDistanceField vertices above the maximum',
    'GPUSignedDistanceField cells above the maximum',
    'GPUMeshSignedDistanceField triangle count above the maximum',
    'GPUMeshSignedDistanceField tile budget above the maximum',
    'GPUMeshSignedDistanceField sample-triangle pairs above the maximum',
    'GPURasterDiffusion one cell above the core face storage limit',
    'GPUEmptySpaceSkipField volume axis above the maximum',
    'GPUEmptySpaceSkipField volume cell count above the maximum',
    'GPUNestedEmptySpaceSkipTraversal grid axis above the maximum',
    'GPUNestedEmptySpaceSkipTraversal grid cell count above the maximum',
    'GPUNestedEmptySpaceSkipTraversal brick table one octet above the maximum',
    'GPUNestedEmptySpaceSkipTraversal atlas one word above the maximum',
    'GPUNestedEmptySpaceSkipTraversal ray count above the maximum',
    'GPUNestedEmptySpaceSkipTraversal iteration budget above the grid extent sum',
    'GPUTensorFieldStreetTracing basis row count above the maximum',
    'GPUTensorFieldStreetTracing pruning rounds above the maximum',
    'GPURasterEmbeddingTrajectory emb03-years-above-maximum',
    'GPURasterEmbeddingTrajectory emb03-dimensions-above-maximum'
  ];
  const reviewedWindingLabels = [
    'GPUWindingNumber triangle count above the maximum',
    'GPUWindingNumber ring vertex count above the maximum',
    'GPUWindingNumber tile budget above the maximum'
  ];
  const reviewedDisplacementLabels = [
    'GPUFeatureDisplacement positions above the maximum',
    'GPUFeatureDisplacement grid side above the maximum',
    'GPUFeatureDisplacement candidate capacity above the maximum',
    'GPUFeatureDisplacement iteration budget above the maximum'
  ];
  const reviewedLabels = [
    'addShorelineChangeRecipe baseline BVH leaf capacity is not a power of two',
    'GPUMeshSimplification input vertex capacity above the maximum',
    'GPUColumnPCA sweeps above the maximum',
    'GPUColumnPCA components above the maximum',
    'GPUColumnPCA rows above the maximum',
    'GPUColumnPCA columns above the maximum',
    'GPUColumnCorrelation rows above the maximum',
    'GPUColumnCorrelation columns above the maximum',
    'GPUGlobalPoissonGLM response rows above the maximum',
    'GPUGlobalPoissonGLM predictor count above the maximum',
    'GPUGlobalPoissonGLM update budget above the maximum',
    'GPUFacilityScenarioEvaluation demand terms above the maximum',
    'GPUFacilityScenarioEvaluation input completeness status above one row',
    'GPUNetworkNearestPOIs POI rows above the maximum',
    'GPUNetworkNearestPOIs rank slots above the maximum',
    'GPUNetworkNearestPOIs query batches above the command budget',
    'GPUStreetStatistics endpoint distances shorter than segment lengths',
    'GPUStreetSimplification chain offsets missing terminal row',
    'GPUStreetTurnAngles signed angles shorter than turn pairs',
    ...reviewedTraceLabels,
    'GPUObjectBoxes3D object count above the maximum',
    'GPUObjectBoxes3D pixel count above the maximum',
    'GPUObjectRelations object count above the maximum',
    'GPUObjectTracks3D frame count above the maximum',
    'GPUObjectTracks3D sample count above the maximum',
    'GPUObjectBoxTransform merge count above the maximum',
    'GPUMultiCameraAssociation track capacity above the maximum',
    'GPUPointAttributeSample search radius above the maximum',
    'GPUCrossViewPointQuery first grid width above the maximum',
    'GPUCrossViewPointQuery query count above the maximum',
    'GPUCrossViewPointQuery provenance without second depth validity',
    'GPUEpipolarFeatureSearch step count above the maximum',
    'GPUDepthReprojection grid axis above the maximum',
    'GPUDepthReprojection grid pixel count above the maximum',
    'GPUDepthReprojection fill radius above the maximum',
    'GPUDepthUnprojection distortion iterations above the maximum',
    'GPUPoseGraphOptimization edge count above the maximum',
    'GPUPoseGraphOptimization linear iterations above the maximum',
    'GPUPoseRecordConvert pose count above the maximum',
    'GPUNeuralKeyValueCache append count above cache capacity',
    'GPUNeuralDecodeAttention query head count not divisible by cache heads',
    'GPUNeuralMatVec biased input width above the maximum',
    'GPUNeuralRMSNorm channel width above the maximum',
    'GPUNeuralSwiGLU up projection one row short',
    'GPUNeuralTokenSampling vocabulary above the maximum',
    'GPUSmolVLM released model initial budget above the command limit',
    'GPUSmolVLM wrong prepared image tensor format',
    'GPUFlorence2 image axis above the maximum',
    'GPUTextPointing proposal count above the maximum',
    'GPUObjectPropagation object count above the maximum',
    'GPUObjectPropagation pixel count above the maximum',
    'GPUDepthScaleConsistency affine sample count above the maximum',
    'GPUDepthScaleConsistency scale-only sample count above the maximum',
    'GPUVideoFrameTensor frame stamp without identity destination',
    'GPUCameraRigFrames camera count above the maximum',
    'GPUPerceptionMetrics compact prediction count above the maximum',
    'GPUDepthTSDFFusion image width above the maximum',
    'GPUTSDFESDF radius above the maximum',
    'GPUPlaceRecognition keyframe capacity above the maximum',
    'GPURigExtrinsicCalibration camera count above the maximum',
    'GPURigExtrinsicCalibration observation count above the maximum',
    'GPURigExtrinsicCalibration match count above the maximum',
    'GPUBirdsEyeViewFusion class count above the maximum',
    'GPUDepthScaleConsistency grid axis above the maximum',
    'GPUEpipolarFeatureSearch short per-query line view',
    'GPUPlaceRecognition patch count above the maximum',
    'GPUPlaceRecognition embedding width above the maximum',
    'GPUPlaceRecognition result count above the maximum',
    'GPUCoregionalizationFit extended-variableCount-above-maximum',
    'GPUCoregionalizationFit extended-structureCount-above-maximum',
    'GPUNearshoreWaves component count above the maximum',
    'GPUNearshoreWaves gauge sample capacity above the maximum',
    'GPUNetworkTraversalAdapter weighted dense adjacency above the binding limit',
    'GPUNetworkDeltaSteppingRouting bucket count above the maximum',
    'GPUNetworkDeltaSteppingRouting iteration budget above the maximum',
    'GPUNetworkDeltaSteppingRouting label scratch above the core storage binding limit',
    'GPUNetworkStopTour over the 2-opt stop cap',
    'GPUNetworkStopTour over the exact stop cap',
    'GPURiverReaches endpoint scratch above the core storage binding limit',
    'GPURiverReaches private CSR offsets above the core storage binding limit',
    'GPUTrafficAssignment path length above the maximum',
    'GPUVehicleRelocation matrix rows above the maximum',
    'GPUVehicleRelocation vehicles above the maximum',
    'GPUNetworkAudit node rows above the maximum',
    'GPUNetworkAudit physical edge rows above the maximum',
    'GPUNetworkAudit issue rows above the maximum',
    'GPUNetworkAudit component iterations above the maximum',
    'GPUNetworkAudit issue flags shorter than the issue table',
    'GPUKrigingVarianceReduction observation count above the maximum',
    'GPUKrigingVarianceReduction candidate count above the maximum',
    'GPUKrigingVarianceReduction target count above the maximum',
    'GPUKrigingVarianceReduction pick budget above the maximum',
    'GPUKrigingMutualInformation observation count above the maximum',
    'GPUKrigingMutualInformation candidate count above the maximum',
    'GPUKrigingMutualInformation target count above the maximum',
    'GPUKrigingMutualInformation pick budget above the maximum',
    'GPUIndicatorKriging threshold count above the maximum',
    'GPUIndicatorKriging neighbor count above the maximum',
    ...reviewedRasterLabels,
    ...reviewedWindingLabels,
    'GPUMeshMeasures position capacity above the maximum',
    'GPUMeshMeasures triangle capacity above the maximum',
    'GPUProbabilisticGeometry scalar probability interval destination',
    'GPUPointCloudRasterize projected radius one above the cell limit',
    'GPUPointCloudRasterize affine condition number above the maximum',
    'GPUPointCloudRasterize grid axis one above the maximum',
    'GPUPointCloudRasterize grid cell count one above the maximum',
    'GPUPointCloudRasterize point count one above the maximum',
    'GPUPointCloudPlotMetrics dense polygon membership one row above the maximum',
    'GPUPointCloudPlotMetrics group count one above the maximum',
    'GPUPointCloudPlotMetrics parameter view one row above the maximum',
    'GPUPointCloudSinkhorn one source point above the cloud limit',
    'GPUPointCloudSinkhorn one target point above the cloud limit',
    'GPUPointCloudSinkhorn one sweep above the iteration limit',
    'GPUPointCloudClothGround sweep budget one above the maximum',
    'GPUPointCloudClothGround cloth settings view one row short',
    'GPUPointCloudRuleClassification plane source-row capacity one above the maximum',
    'addPointCloudTreeCrownsRecipe FIFO grid cell count one above the maximum',
    'addPointCloudTreeCrownsRecipe FIFO pop budget one above the cell count',
    'addPointCloudTreeCrownsRecipe point count one above the packed position limit',
    'addPointCloudTreeCrownsRecipe settings view one row short',
    ...reviewedDisplacementLabels,
    'GPUFootprintRegularization position capacity above the maximum',
    'GPUFootprintRegularization ring offsets above the maximum',
    'GPUFootprintRegularization polygon offsets above the maximum',
    'GPUFootprintRegularization parameter view shorter than three words',
    'GPUAccessibilityInverse facilities above the maximum',
    'GPUAccessibilityInverse observations above the maximum',
    'GPUAccessibilityInverse iterations above the maximum',
    'GPUPredictionReconciliation live prediction count above one row',
    'GPUPredictionReconciliation candidate capacity above the maximum',
    'GPUPredictionReconciliation vertex bound above the maximum',
    'GPUPredictionReconciliation insufficient storage bindings',
    'GPUObjectAgreement prediction capacity above the maximum',
    'GPUObjectAgreement threshold view above one row',
    'GPUBinaryExtentAgreement event class index above one',
    'GPUMeshSampling vertex capacity above the maximum',
    'GPUMeshSampling triangle capacity above the maximum',
    'GPUMeshSampling output capacity above the maximum',
    'GPUMeshSampling sample count above the maximum',
    'GPUMeshSampling overlapping aligned count bindings',
    'GPULabelConflictGraph candidate count above the maximum',
    'GPULabelConflictGraph pair capacity above the maximum',
    'GPUEnsembleReliability one cell above the core ensemble binding limit at maximum members',
    'GPUEmbeddingMixture row count above the maximum',
    'GPUEmbeddingMixture dimensions above the maximum',
    'GPUEmbeddingMixture component count above the maximum',
    'GPUEmbeddingMixture iteration budget above the maximum',
    'GPUEmbeddingMixture sweep terms above the maximum',
    'GPUCertifiedDecision threshold rows above the maximum',
    'GPUParticleFilterLocalization particle count above the maximum',
    'GPUParticleFilterLocalization occupancy cell count above the maximum',
    'GPUAdaptiveS2PredicateFilter crossing row count above the maximum',
    'GPUAdaptiveS2PredicateFilter aligned fourth binding above the device limit',
    'GPUTrajectoryConvoys bucketCount above the maximum',
    'GPUTrajectoryConvoys trackCount above the maximum',
    'GPURasterToH3 candidateCapacity above the maximum',
    'GPUCellWeights CSR slots above the maximum',
    'GPUCellWeights radius-eight rows above the maximum',
    'GPURasterToH3 tupleCapacity above the maximum',
    'GPUH3ToRaster crossingCapacity above the maximum',
    'GPURasterTracerTransport grid above the maximum cell count',
    'GPUMeanRadiantTemperature approximation status above one row',
    'GPURasterTracerTransport iteration budget above the maximum',
    'GPUForcingSchedule timestamps above the maximum knot count',
    'GPUForcingSchedule gridded stack above the maximum value count',
    'GPUForcingSchedule grid above the maximum output cell count',
    'GPUTerrainSedimentTransport grid above the maximum cell count',
    'GPUTerrainSedimentTransport step count above the maximum',
    'GPUTerrainDEMDifference grid above the maximum cell count',
    'GPUTerrainRunoffMultilevelMonteCarlo runoff observations above the maximum',
    'GPUTerrainRunoffMultilevelMonteCarlo runoff production capacity above the maximum',
    'GPUTerrainRunoffMultilevelMonteCarlo runoff paths above the shared command limit',
    'GPUTerrainRunoffEnsemble runoff worlds above the maximum',
    'GPUTerrainShallowWaterRunoff predicted cell edges above the device binding limit',
    'GPUVegetationStandModel grid above the maximum cell count',
    'GPUVegetationStandModel species count above the maximum',
    'GPUVegetationStandModel iteration budget above the maximum',
    'GPUTerrainPourPointSnap search window above the maximum pixel radius',
    'GPUTerrainAdaptiveMesh grid side above the maximum'
  ];
  expect(structuredLabels).toEqual(expect.arrayContaining(reviewedLabels));
  expect(
    structuredLabels.filter(label => !reviewedLabels.includes(label) && !splatLabels.has(label))
  ).toHaveLength(212);
});

const cases = Object.values(KERNEL_AUDIT_CASES).flat();

it('refuses malformed terrain slope stability views before graph registration', () => {
  const context = createKernelAuditContext('terrain-slope-stability-refusals');
  try {
    const {graph, view} = context;
    const props = createTerrainSlopeStabilityAuditProps(context);
    const count = props.grid.width * props.grid.height;
    const {factorOfSafety, validity} = props.output;
    const aliasedComplete = graph.createDataView(validity.buffer, {format: 'uint32', length: 1});
    const invalidCases: [Partial<typeof props>, string][] = [
      [
        {parameters: view('float32', GPU_TERRAIN_SLOPE_STABILITY_PARAMETER_LENGTH - 1)},
        'terrain-slope-stability parameters must hold at least 7 rows'
      ],
      [
        {output: {...props.output, status: {complete: aliasedComplete}}},
        'terrain-slope-stability output.validity chunk 0 and output.status.complete chunk 0 aligned binding byte ranges must not overlap'
      ],
      [
        {
          scenarioBatch: {cellCount: count - 1, scenariosPerBatch: 1, batch: view('uint32', 2)},
          output: {factorOfSafety, validity}
        },
        `terrain-slope-stability scenarioBatch.cellCount must equal grid.width * grid.height (${count})`
      ]
    ];
    for (const [overrides, message] of invalidCases) {
      expect(() => context.construct(GPUTerrainSlopeStability, {...props, ...overrides})).toThrow(
        message
      );
      const refusal = context.rejectionObservation!;
      expect(refusal.phase).toBe('construction');
      expect(getAuditResourceCounts(context)).toEqual(refusal.before);
    }
  } finally {
    context.device.destroy();
  }
});
it('refuses aliased delta-stepping status destinations before graph registration', () => {
  const context = createKernelAuditContext('delta-stepping-alias');
  try {
    const props = createDeltaSteppingRoutingAuditProps(context);
    const status = {...props.output.status, converged: props.output.status.complete};
    expect(() =>
      context.construct(GPUNetworkDeltaSteppingRouting, {
        ...props,
        output: {...props.output, status}
      })
    ).toThrow(
      /output.status.complete.*output.status.converged.*logical byte ranges must not overlap/
    );
    const refusal = context.rejectionObservation!;
    expect(refusal.phase).toBe('construction');
    expect(getAuditResourceCounts(context)).toEqual(refusal.before);
  } finally {
    context.device.destroy();
  }
});

it('refuses overlapping writable topographic correction views at construction', () => {
  const context = createKernelAuditContext('topographic-correction-alias');
  try {
    const props = createTopographicCorrectionAuditProps(context, true);
    expect(() =>
      context.construct(GPURasterTopographicCorrection, {
        ...props,
        output: {...props.output, values: props.terrain.slope}
      })
    ).toThrow(/raster-topographic-correction .*logical byte ranges must not overlap/);
    const refusal = context.rejectionObservation!;
    expect(refusal.phase).toBe('construction');
    expect(getAuditResourceCounts(context)).toEqual(refusal.before);
  } finally {
    context.device.destroy();
  }
});

it('refuses aliased network audit status destinations before graph registration', () => {
  const context = createKernelAuditContext('network-audit-alias');
  try {
    const props = createNetworkAuditProps(context);
    const status = {...props.output.status, overflow: props.output.status.count};
    expect(() =>
      context.construct(GPUNetworkAudit, {...props, output: {...props.output, status}})
    ).toThrow(
      /^network-audit output\.status\.count chunk 0 and output\.status\.overflow chunk 0 aligned binding byte ranges must not overlap$/
    );
    const refusal = context.rejectionObservation!;
    expect(refusal.phase).toBe('construction');
    expect(getAuditResourceCounts(context)).toEqual(refusal.before);
  } finally {
    context.device.destroy();
  }
});

for (const rejection of KERNEL_AUDIT_REJECTIONS) {
  it(`VAL-12/13 ${rejection.exportName} ${rejection.name}`, () => {
    const auditCase = cases.find(
      entry => entry.exportName === rejection.exportName && entry.name === rejection.name
    )!;
    const result = auditKernelCase(auditCase);
    expect(result.rejectionObservation?.phase, formatKernelAuditFindings(result.findings)).toBe(
      rejection.phase
    );
    expect(result.findings).toEqual([]);
    expect(result.rejected).toBe(true);
    expect(result.rejectionObservation!.after).toEqual(result.rejectionObservation!.before);
  });
}
