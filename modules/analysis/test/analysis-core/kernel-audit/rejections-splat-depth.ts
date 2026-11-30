// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {KernelAuditRejection} from './kernel-audit-rejection-type';

/** Allocation-free refusals above the depth image, tile and walk caps. */
export const SPLAT_DEPTH_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    exportName: 'GPUSplatDepth',
    name: 'width one above 8192',
    phase: 'construction',
    kind: 'dispatch',
    limit: 8192,
    rejects: /^Error: gpu-splat-depth width must be an integer in \[1, 8192\]$/
  },
  {
    exportName: 'GPUSplatDepth',
    name: 'height one above 8192',
    phase: 'construction',
    kind: 'dispatch',
    limit: 8192,
    rejects: /^Error: gpu-splat-depth height must be an integer in \[1, 8192\]$/
  },
  {
    exportName: 'GPUSplatDepth',
    name: 'tile edge one above 64',
    phase: 'construction',
    kind: 'dispatch',
    limit: 64,
    rejects: /^Error: gpu-splat-depth frame\.tileSize must be an integer in \[1, 64\]$/
  },
  {
    exportName: 'GPUSplatDepth',
    name: 'walk cap one above 65536',
    phase: 'construction',
    kind: 'dispatch',
    limit: 65536,
    rejects: /^Error: gpu-splat-depth maximumTileSplats must be an integer in \[1, 65536\]$/
  },
  {
    exportName: 'GPUSplatDepth',
    name: 'first raster row above the core binding limit',
    kind: 'binding',
    limit: 128 * 1024 * 1024,
    rejects: /^Error: gpu-splat-depth depth scratch .*134217728/
  }
];
