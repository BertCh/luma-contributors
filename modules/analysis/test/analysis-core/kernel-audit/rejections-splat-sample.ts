// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {KernelAuditRejection} from './kernel-audit-rejection-type';

/** Refusals for point, sample, settings and device-scratch limits. */
export const SPLAT_SAMPLE_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    exportName: 'GPUSplatToPointCloud',
    name: 'one sample per splat above the sampling cap',
    phase: 'construction',
    kind: 'dispatch',
    limit: 4096,
    rejects: /^Error: gpu-splat-to-point-cloud samplesPerSplat must be an integer in \[1, 4096\]$/
  },
  {
    exportName: 'GPUSplatToPointCloud',
    name: 'one point above the maximum request',
    phase: 'construction',
    kind: 'binding',
    limit: 8388608,
    rejects:
      /^Error: gpu-splat-to-point-cloud scene row count \* samplesPerSplat must be an integer in \[0, 8388608\]$/
  },
  {
    exportName: 'GPUSplatToPointCloud',
    name: 'one sigma above the support cap',
    phase: 'construction',
    kind: 'dispatch',
    limit: 8,
    rejects: /^Error: gpu-splat-to-point-cloud maximumSigma must be a finite number in \[0, 8\]/
  },
  {
    exportName: 'GPUSplatToPointCloud',
    name: 'seed one above the key word limit',
    phase: 'construction',
    kind: 'dispatch',
    limit: 4294967295,
    rejects: /^Error: gpu-splat-to-point-cloud seed must be an integer in \[0, 4294967295\]$/
  },
  {
    exportName: 'GPUSplatToPointCloud',
    name: 'opacity threshold one above the normalized limit',
    phase: 'construction',
    kind: 'dispatch',
    limit: 1,
    rejects: /^Error: gpu-splat-to-point-cloud minimumOpacity must be a finite number in \[0, 1\]/
  },
  {
    exportName: 'GPUSplatToPointCloud',
    name: 'fallback flags one byte above the device binding size',
    phase: 'declaration',
    kind: 'binding',
    limit: 31,
    rejects:
      /^Error: gpu-splat-to-point-cloud fallback flag scratch needs 32 bytes in one binding \(limit 31\)/
  },
  {
    exportName: 'GPUSplatToPointCloud',
    name: 'compact capacity one above a single requested sample',
    kind: 'binding',
    limit: 1,
    rejects:
      /^Error: gpu-splat-to-point-cloud output\.positions\.length must be an integer in \[0, 1\]$/
  }
];
