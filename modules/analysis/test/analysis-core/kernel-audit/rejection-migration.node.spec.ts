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
    'GPURasterBlockCodec grid cell count above the maximum',
    'GPURasterBlockCodec compressed view shorter than one complete stream',
    'GPUImageFeatureMatch image width above the maximum',
    'GPUImageFeatureMatch affine hypotheses above the maximum',
    'GPUImageSkyline RGB scratch above the core binding limit',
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
    'GPURasterDiffusion one cell above the core face storage limit'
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
    ...reviewedTraceLabels,
    ...reviewedRasterLabels,
    ...reviewedWindingLabels,
    ...reviewedDisplacementLabels,
    'GPULabelConflictGraph candidate count above the maximum',
    'GPULabelConflictGraph pair capacity above the maximum',
    'GPUEnsembleReliability one cell above the core ensemble binding limit at maximum members',
    'GPURasterTracerTransport grid above the maximum cell count',
    'GPURasterTracerTransport iteration budget above the maximum',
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
