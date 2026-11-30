// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {KernelAuditRejection} from './kernel-audit-rejection-type';

/** Construction refusals just above the profile's shape limits. */
export const SPLAT_PROFILE_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    exportName: 'GPUSplatElevationProfile',
    name: 'width one above 8192',
    phase: 'construction',
    kind: 'dispatch',
    limit: 8192,
    rejects: /^Error: gpu-splat-elevation-profile width must be an integer in \[1, 8192\]$/
  },
  {
    exportName: 'GPUSplatElevationProfile',
    name: 'height one above 8192',
    phase: 'construction',
    kind: 'dispatch',
    limit: 8192,
    rejects: /^Error: gpu-splat-elevation-profile height must be an integer in \[1, 8192\]$/
  },
  {
    exportName: 'GPUSplatElevationProfile',
    name: 'tile edge one above 64',
    phase: 'construction',
    kind: 'dispatch',
    limit: 64,
    rejects: /^Error: gpu-splat-elevation-profile frame\.tileSize must be an integer in \[1, 64\]$/
  },
  {
    exportName: 'GPUSplatElevationProfile',
    name: 'walk cap one above 65536',
    phase: 'construction',
    kind: 'dispatch',
    limit: 65536,
    rejects:
      /^Error: gpu-splat-elevation-profile maximumTileSplats must be an integer in \[1, 65536\]$/
  },
  {
    exportName: 'GPUSplatElevationProfile',
    name: 'row count one above 4194304',
    phase: 'construction',
    kind: 'binding',
    limit: 4194304,
    rejects:
      /^Error: gpu-splat-elevation-profile frame\.rowCount must be an integer in \[0, 4194304\]$/
  },
  {
    exportName: 'GPUSplatElevationProfile',
    name: 'station count one above 1048576',
    phase: 'construction',
    kind: 'dispatch',
    limit: 1048576,
    rejects:
      /^Error: gpu-splat-elevation-profile stations\.length must be an integer in \[0, 1048576\]$/
  }
];
