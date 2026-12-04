// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {KernelAuditRejection} from './kernel-audit-rejection-type';

/** Expected ID-prefixed, allocation-free construction refusals for the splat compositor. */
export const SPLAT_COMPOSITE_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    exportName: 'GPUSplatCoverage',
    name: 'width one above 8192',
    phase: 'construction',
    kind: 'dispatch',
    limit: 8192,
    rejects: /^Error: gpu-splat-coverage width must be an integer in \[1, 8192\]$/
  },
  {
    exportName: 'GPUSplatCoverage',
    name: 'height one above 8192',
    phase: 'construction',
    kind: 'dispatch',
    limit: 8192,
    rejects: /^Error: gpu-splat-coverage height must be an integer in \[1, 8192\]$/
  },
  {
    exportName: 'GPUSplatCoverage',
    name: 'tile edge one above 64',
    phase: 'construction',
    kind: 'dispatch',
    limit: 64,
    rejects: /^Error: gpu-splat-coverage frame\.tileSize must be an integer in \[1, 64\]$/
  },
  {
    exportName: 'GPUSplatCoverage',
    name: 'walk cap one above 65536',
    phase: 'construction',
    kind: 'dispatch',
    limit: 65536,
    rejects: /^Error: gpu-splat-coverage maximumTileSplats must be an integer in \[1, 65536\]$/
  },
  {
    exportName: 'GPUSplatCoverage',
    name: 'first raster row above the core binding limit',
    kind: 'binding',
    limit: 128 * 1024 * 1024,
    rejects: /^Error: gpu-splat-coverage output\.validity chunk 0 .*134217728/
  },
  {
    exportName: 'GPUSplatCoverage',
    name: 'frame records one row above the core binding maximum',
    kind: 'binding',
    limit: 128 * 1024 * 1024,
    rejects:
      /^Error: gpu-splat-coverage records chunk 0 needs 134217760 bytes in one binding \(limit 134217728\)/
  },
  {
    exportName: 'GPUSplatCoverage',
    name: 'frame row count metadata one above uint32',
    kind: 'dispatch',
    limit: 0xffffffff,
    rejects: /^Error: gpu-splat-coverage frame\.rowCount must be an integer in \[0, 4294967295\]$/
  },
  {
    exportName: 'GPUSplatTrainingStep',
    name: 'width one above 256',
    phase: 'construction',
    kind: 'dispatch',
    limit: 256,
    rejects: /^Error: gpu-splat-training-step width must be an integer in \[1, 256\]$/
  },
  {
    exportName: 'GPUSplatTrainingStep',
    name: 'height one above 256',
    phase: 'construction',
    kind: 'dispatch',
    limit: 256,
    rejects: /^Error: gpu-splat-training-step height must be an integer in \[1, 256\]$/
  },
  {
    exportName: 'GPUSplatTrainingStep',
    name: 'splat count one above 256',
    phase: 'construction',
    kind: 'dispatch',
    limit: 256,
    rejects: /^Error: gpu-splat-training-step depths\.length must be an integer in \[1, 256\]$/
  },
  {
    exportName: 'GPUSplatTrainingStep',
    name: 'tile candidate cap one above 64',
    phase: 'construction',
    kind: 'dispatch',
    limit: 64,
    rejects: /^Error: gpu-splat-training-step maximumTileSplats must be an integer in \[1, 64\]$/
  },
  {
    exportName: 'GPUSplatTrainingStep',
    name: 'maximumIterations one above 10000',
    phase: 'construction',
    kind: 'dispatch',
    limit: 10000,
    rejects: /^Error: gpu-splat-training-step maximumIterations must be an integer in \[1, 10000\]$/
  },
  {
    exportName: 'GPUSplatTrainingProjection',
    name: 'splat count one above 256',
    phase: 'construction',
    kind: 'dispatch',
    limit: 256,
    rejects:
      /^Error: gpu-splat-training-projection positions\.length must be an integer in \[1, 256\]$/
  },
  {
    exportName: 'GPUSplatTrainingProjection',
    name: 'appearance one row short',
    phase: 'construction',
    kind: 'binding',
    limit: 256,
    rejects: /^Error: gpu-splat-training-projection appearance must have 256 rows$/
  },
  {
    exportName: 'GPUSplatTrainingProjectionAdjoint',
    name: 'splat count one above 256',
    phase: 'construction',
    kind: 'dispatch',
    limit: 256,
    rejects:
      /^Error: gpu-splat-training-projection-adjoint positions\.length must be an integer in \[1, 256\]$/
  },
  {
    exportName: 'GPUSplatTrainingProjectionAdjoint',
    name: 'projection validity one row short',
    phase: 'construction',
    kind: 'binding',
    limit: 256,
    rejects: /^Error: gpu-splat-training-projection-adjoint projectionValidity must have 256 rows$/
  }
];
