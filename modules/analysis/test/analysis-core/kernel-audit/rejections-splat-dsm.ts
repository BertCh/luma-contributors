// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {KernelAuditRejection} from './kernel-audit-rejection-type';

/** Allocation-free refusals above the DSM's image, tile, walk and core raster limits. */
export const SPLAT_DSM_REJECTIONS: KernelAuditRejection[] = [
  {
    exportName: 'GPUSplatToDSM',
    name: 'width one above 8192',
    phase: 'construction',
    kind: 'dispatch',
    limit: 8192,
    rejects: /^Error: gpu-splat-to-dsm width must be an integer in \[1, 8192\]$/
  },
  {
    exportName: 'GPUSplatToDSM',
    name: 'height one above 8192',
    phase: 'construction',
    kind: 'dispatch',
    limit: 8192,
    rejects: /^Error: gpu-splat-to-dsm height must be an integer in \[1, 8192\]$/
  },
  {
    exportName: 'GPUSplatToDSM',
    name: 'tile edge one above 64',
    phase: 'construction',
    kind: 'dispatch',
    limit: 64,
    rejects: /^Error: gpu-splat-to-dsm frame\.tileSize must be an integer in \[1, 64\]$/
  },
  {
    exportName: 'GPUSplatToDSM',
    name: 'walk cap one above 65536',
    phase: 'construction',
    kind: 'dispatch',
    limit: 65536,
    rejects: /^Error: gpu-splat-to-dsm maximumTileSplats must be an integer in \[1, 65536\]$/
  },
  {
    exportName: 'GPUSplatToDSM',
    name: 'first height above the 128 MiB core raster binding',
    phase: 'declaration',
    kind: 'binding',
    limit: 134217728,
    rejects: /^Error: gpu-splat-to-dsm output\.elevations chunk 0.*134217728/
  }
];
