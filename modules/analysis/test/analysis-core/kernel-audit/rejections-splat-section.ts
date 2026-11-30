// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {KernelAuditRejection} from './kernel-audit-rejection-type';

/** Allocation-free refusals above the cross-section image, tile and walk caps. */
export const SPLAT_SECTION_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    exportName: 'GPUSplatCrossSection',
    name: 'width one above 8192',
    phase: 'construction',
    kind: 'dispatch',
    limit: 8192,
    rejects: /^Error: gpu-splat-cross-section width must be an integer in \[1, 8192\]$/
  },
  {
    exportName: 'GPUSplatCrossSection',
    name: 'height one above 8192',
    phase: 'construction',
    kind: 'dispatch',
    limit: 8192,
    rejects: /^Error: gpu-splat-cross-section height must be an integer in \[1, 8192\]$/
  },
  {
    exportName: 'GPUSplatCrossSection',
    name: 'tile edge one above 64',
    phase: 'construction',
    kind: 'dispatch',
    limit: 64,
    rejects: /^Error: gpu-splat-cross-section frame\.tileSize must be an integer in \[1, 64\]$/
  },
  {
    exportName: 'GPUSplatCrossSection',
    name: 'walk cap one above 65536',
    phase: 'construction',
    kind: 'dispatch',
    limit: 65536,
    rejects: /^Error: gpu-splat-cross-section maximumTileSplats must be an integer in \[1, 65536\]$/
  },
  {
    exportName: 'GPUSplatCrossSection',
    name: 'first raster row above the core binding limit',
    kind: 'binding',
    limit: 128 * 1024 * 1024,
    rejects: /^Error: gpu-splat-cross-section output\.colors chunk 0 .*134217728/
  }
];
