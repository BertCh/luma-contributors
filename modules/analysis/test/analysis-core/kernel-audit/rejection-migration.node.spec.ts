// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {GPUNetworkDeltaSteppingRouting} from '../../../src/gpu-network/network-optimization/index';
import {createDeltaSteppingRoutingAuditProps} from './cases-coverage-network-movement';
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
    'GPURasterPrithviEncoder acquisition count above the maximum',
    'GPURasterPrithviEncoder grid axis above the maximum',
    'GPURasterSceneFlow grid width above the maximum',
    'GPURasterSceneFlow grid pixel count above the maximum',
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
    'GPURasterBlockCompressedStatistics compressed view shorter than one complete stream',
    'GPUImageFeatureMatch image width above the maximum',
    'GPUImageFeatureMatch affine hypotheses above the maximum',
    'GPUDepthOdometry first grid width above the maximum',
    'GPUDepthOdometry match capacity above the maximum',
    'GPUImageHeightSurface relative oblique with ground controls above the maximum',
    'GPUImageSkyline RGB scratch above the core binding limit',
    'GPUVideoSegmentAnything2 memory capacity above the maximum',
    'addPromptExtractionRecipe grid cell count above the maximum',
    'addPromptExtractionRecipe point count above the maximum',
    'addPromptExtractionRecipe prompt view shorter than the declared shape',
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
    'GPUFacilityScenarioEvaluation demand terms above the maximum',
    'GPUFacilityScenarioEvaluation input completeness status above one row',
    'GPUNetworkNearestPOIs POI rows above the maximum',
    'GPUNetworkNearestPOIs rank slots above the maximum',
    'GPUNetworkNearestPOIs query batches above the command budget',
    'GPUStreetStatistics endpoint distances shorter than segment lengths',
    'GPUStreetSimplification chain offsets missing terminal row',
    'GPUStreetTurnAngles signed angles shorter than turn pairs',
    ...reviewedTraceLabels,
    'GPUCoregionalizationFit extended-variableCount-above-maximum',
    'GPUCoregionalizationFit extended-structureCount-above-maximum',
    'GPUNetworkTraversalAdapter weighted dense adjacency above the binding limit',
    'GPUNetworkDeltaSteppingRouting bucket count above the maximum',
    'GPUNetworkDeltaSteppingRouting iteration budget above the maximum',
    'GPUNetworkDeltaSteppingRouting label scratch above the core storage binding limit',
    'GPUKrigingVarianceReduction observation count above the maximum',
    'GPUKrigingVarianceReduction candidate count above the maximum',
    'GPUKrigingVarianceReduction target count above the maximum',
    'GPUKrigingVarianceReduction pick budget above the maximum',
    'GPUKrigingMutualInformation observation count above the maximum',
    'GPUKrigingMutualInformation candidate count above the maximum',
    'GPUKrigingMutualInformation target count above the maximum',
    'GPUKrigingMutualInformation pick budget above the maximum',
    ...reviewedRasterLabels,
    ...reviewedWindingLabels,
    'GPUProbabilisticGeometry scalar probability interval destination',
    'GPUPointCloudRasterize projected radius one above the cell limit',
    'GPUPointCloudRasterize affine condition number above the maximum',
    'GPUPointCloudRasterize grid axis one above the maximum',
    'GPUPointCloudRasterize grid cell count one above the maximum',
    'GPUPointCloudRasterize point count one above the maximum',
    'GPUPointCloudSinkhorn one source point above the cloud limit',
    'GPUPointCloudSinkhorn one target point above the cloud limit',
    'GPUPointCloudSinkhorn one sweep above the iteration limit',
    'GPUPointCloudClothGround sweep budget one above the maximum',
    'GPUPointCloudClothGround cloth settings view one row short',
    ...reviewedDisplacementLabels,
    'GPUAccessibilityInverse facilities above the maximum',
    'GPUAccessibilityInverse observations above the maximum',
    'GPUAccessibilityInverse iterations above the maximum',
    'GPUPredictionReconciliation live prediction count above one row',
    'GPUPredictionReconciliation candidate capacity above the maximum',
    'GPUPredictionReconciliation vertex bound above the maximum',
    'GPUPredictionReconciliation insufficient storage bindings',
    'GPULabelConflictGraph candidate count above the maximum',
    'GPULabelConflictGraph pair capacity above the maximum',
    'GPUEnsembleReliability one cell above the core ensemble binding limit at maximum members',
    'GPUCertifiedDecision threshold rows above the maximum',
    'GPUParticleFilterLocalization particle count above the maximum',
    'GPUParticleFilterLocalization occupancy cell count above the maximum',
    'GPUAdaptiveS2PredicateFilter crossing row count above the maximum',
    'GPUAdaptiveS2PredicateFilter aligned fourth binding above the device limit',
    'GPURasterTracerTransport grid above the maximum cell count',
    'GPUMeanRadiantTemperature approximation status above one row',
    'GPURasterTracerTransport iteration budget above the maximum',
    'GPUTerrainSedimentTransport grid above the maximum cell count',
    'GPUTerrainSedimentTransport step count above the maximum',
    'GPUTerrainRunoffMultilevelMonteCarlo runoff observations above the maximum',
    'GPUTerrainRunoffMultilevelMonteCarlo runoff production capacity above the maximum',
    'GPUTerrainRunoffMultilevelMonteCarlo runoff paths above the shared command limit',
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
    ).toThrow(/output.status.complete.*output.status.converged.*logical byte ranges must not overlap/);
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
