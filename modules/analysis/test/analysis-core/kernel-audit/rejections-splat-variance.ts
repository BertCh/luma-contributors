// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {KernelAuditRejection} from './kernel-audit-rejection-type';

/** ID-prefixed, allocation-free refusals for depth-variance construction. */
export const SPLAT_VARIANCE_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    exportName: 'GPUSplatDepthVariance',
    name: 'width one above 8192',
    phase: 'construction',
    kind: 'dispatch',
    limit: 8192,
    rejects: /^Error: gpu-splat-depth-variance width must be an integer in \[1, 8192\]$/
  },
  {
    exportName: 'GPUSplatDepthVariance',
    name: 'height one above 8192',
    phase: 'construction',
    kind: 'dispatch',
    limit: 8192,
    rejects: /^Error: gpu-splat-depth-variance height must be an integer in \[1, 8192\]$/
  },
  {
    exportName: 'GPUSplatDepthVariance',
    name: 'tile edge one above 64',
    phase: 'construction',
    kind: 'dispatch',
    limit: 64,
    rejects: /^Error: gpu-splat-depth-variance frame\.tileSize must be an integer in \[1, 64\]$/
  },
  {
    exportName: 'GPUSplatDepthVariance',
    name: 'row count one above uint32',
    phase: 'construction',
    kind: 'dispatch',
    limit: 0xffffffff,
    rejects:
      /^Error: gpu-splat-depth-variance frame\.rowCount must be an integer in \[0, 4294967295\]$/
  },
  {
    exportName: 'GPUSplatDepthVariance',
    name: 'walk cap one above 65536',
    phase: 'construction',
    kind: 'dispatch',
    limit: 65536,
    rejects:
      /^Error: gpu-splat-depth-variance maximumTileSplats must be an integer in \[1, 65536\]$/
  },
  {
    exportName: 'GPUSplatDepthVariance',
    name: 'first raster row above the core binding limit',
    kind: 'binding',
    limit: 128 * 1024 * 1024,
    rejects: /^Error: gpu-splat-depth-variance output\.variance chunk 0 .*134217728/
  }
];
