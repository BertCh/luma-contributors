// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {KernelAuditRejection} from './kernel-audit-rejection-type';

/** Expected allocation-free construction and declaration refusals for the orthomosaic. */
export const SPLAT_ORTHOMOSAIC_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    exportName: 'GPUSplatOrthomosaic',
    name: 'width one above 8192',
    phase: 'construction',
    kind: 'dispatch',
    limit: 8192,
    rejects: /^Error: gpu-splat-orthomosaic width must be an integer in \[1, 8192\]$/
  },
  {
    exportName: 'GPUSplatOrthomosaic',
    name: 'height one above 8192',
    phase: 'construction',
    kind: 'dispatch',
    limit: 8192,
    rejects: /^Error: gpu-splat-orthomosaic height must be an integer in \[1, 8192\]$/
  },
  {
    exportName: 'GPUSplatOrthomosaic',
    name: 'tile edge one above 64',
    phase: 'construction',
    kind: 'dispatch',
    limit: 64,
    rejects: /^Error: gpu-splat-orthomosaic frame\.tileSize must be an integer in \[1, 64\]$/
  },
  {
    exportName: 'GPUSplatOrthomosaic',
    name: 'walk cap one above 65536',
    phase: 'construction',
    kind: 'dispatch',
    limit: 65536,
    rejects: /^Error: gpu-splat-orthomosaic maximumTileSplats must be an integer in \[1, 65536\]$/
  },
  {
    exportName: 'GPUSplatOrthomosaic',
    name: 'one raster row above the core RGBA binding maximum',
    phase: 'declaration',
    kind: 'binding',
    limit: 134217728,
    rejects:
      /^Error: gpu-splat-orthomosaic colors chunk 0 needs 134348800 bytes in one binding \(limit 134217728\)/
  }
];
