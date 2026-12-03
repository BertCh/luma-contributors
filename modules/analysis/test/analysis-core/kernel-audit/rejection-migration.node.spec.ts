// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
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
    'GPUEmbeddingFewShotClassifier edit capacity above the maximum',
    'GPUEmbeddingFewShotClassifier kNN search work above the maximum',
    'GPUCrowdSimulation one time step above the maximum graph horizon',
    'GPURasterEmbeddingChangeClassifier cosine input exceeds packed binding limit',
    'GPURasterEmbeddingChangeClassifier learned total scratch exceeds budget',
    'GPURasterBlockCodec grid cell count above the maximum',
    'GPURasterBlockCodec compressed view shorter than one complete stream',
    'GPURasterPrithviEncoder acquisition count above the maximum',
    'GPURasterPrithviEncoder grid axis above the maximum',
    'GPUVideoPointTracking model axis is not a multiple of sixteen',
    'GPUVideoPointTracking round budget above the configured schedule',
    'GPUVideoPointTracking backbone activation scratch above the core binding limit',
    'GPUVariationalHyperbolicLCS iteration budget above the maximum',
    'GPURasterBlockCompressedStatistics focal radius above the maximum',
    'GPURasterBlockCompressedStatistics compressed view shorter than one complete stream',
    'GPUImageFeatureMatch image width above the maximum',
    'GPUImageFeatureMatch affine hypotheses above the maximum',
    'GPUImageHeightSurface relative oblique with ground controls above the maximum',
    'GPUImageSkyline RGB scratch above the core binding limit',
    'addPromptExtractionRecipe grid cell count above the maximum',
    'addPromptExtractionRecipe point count above the maximum',
    'addPromptExtractionRecipe prompt view shorter than the declared shape',
    'GPURasterPansharpen grid cell count above the maximum',
    'GPURasterEndmemberDiscovery iteration budget above the maximum',
    'GPURasterSpectralISRA iteration budget above the maximum',
    'GPURasterSpectralNMF iteration budget above the maximum',
    'GPURasterPansharpen HPF box side above the maximum',
    'GPURasterDenseDisplacement radius above the maximum',
    'GPURasterDenseDisplacement warp budget above the maximum',
    'GPURasterDenseDisplacement moment scratch above the device binding limit',
    'GPURasterSimilarityRegistration grid width above the maximum',
    'GPURasterSimilarityRegistration tile width is not a power of two',
    'GPURasterSimilarityRegistration tile count above the maximum',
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
    'GPURasterDiffusion one cell above the core face storage limit',
    'GPUEmptySpaceSkipField volume axis above the maximum',
    'GPUEmptySpaceSkipField volume cell count above the maximum',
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
    'GPUNetworkNearestPOIs POI rows above the maximum',
    'GPUNetworkNearestPOIs rank slots above the maximum',
    'GPUNetworkNearestPOIs query batches above the command budget',
    'GPUStreetStatistics endpoint distances shorter than segment lengths',
    ...reviewedTraceLabels,
    'GPUCoregionalizationFit extended-variableCount-above-maximum',
    'GPUCoregionalizationFit extended-structureCount-above-maximum',
    'GPUNetworkTraversalAdapter weighted dense adjacency above the binding limit',
    'GPUKrigingVarianceReduction observation count above the maximum',
    'GPUKrigingVarianceReduction candidate count above the maximum',
    'GPUKrigingVarianceReduction target count above the maximum',
    'GPUKrigingVarianceReduction pick budget above the maximum',
    ...reviewedRasterLabels,
    ...reviewedWindingLabels,
    'GPUProbabilisticGeometry scalar probability interval destination',
    'GPUPointCloudRasterize projected radius one above the cell limit',
    'GPUPointCloudRasterize affine condition number above the maximum',
    'GPUPointCloudRasterize grid axis one above the maximum',
    'GPUPointCloudRasterize grid cell count one above the maximum',
    'GPUPointCloudRasterize point count one above the maximum',
    ...reviewedDisplacementLabels,
    'GPUAccessibilityInverse facilities above the maximum',
    'GPUAccessibilityInverse observations above the maximum',
    'GPUAccessibilityInverse iterations above the maximum',
    'GPUPredictionReconciliation candidate capacity above the maximum',
    'GPUPredictionReconciliation vertex bound above the maximum',
    'GPUPredictionReconciliation insufficient storage bindings',
    'GPULabelConflictGraph candidate count above the maximum',
    'GPULabelConflictGraph pair capacity above the maximum',
    'GPUEnsembleReliability one cell above the core ensemble binding limit at maximum members',
    'GPUCertifiedDecision threshold rows above the maximum',
    'GPUAdaptiveS2PredicateFilter crossing row count above the maximum',
    'GPUAdaptiveS2PredicateFilter aligned fourth binding above the device limit',
    'GPURasterTracerTransport grid above the maximum cell count',
    'GPUMeanRadiantTemperature approximation status above one row',
    'GPURasterTracerTransport iteration budget above the maximum',
    'GPUTerrainSedimentTransport grid above the maximum cell count',
    'GPUTerrainSedimentTransport step count above the maximum',
    'GPUVegetationStandModel grid above the maximum cell count',
    'GPUVegetationStandModel species count above the maximum',
    'GPUVegetationStandModel iteration budget above the maximum',
    'GPUTerrainAdaptiveMesh grid side above the maximum'
  ];
  expect(structuredLabels).toEqual(expect.arrayContaining(reviewedLabels));
  expect(
    structuredLabels.filter(label => !reviewedLabels.includes(label) && !splatLabels.has(label))
  ).toHaveLength(205);
});

const cases = Object.values(KERNEL_AUDIT_CASES).flat();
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
