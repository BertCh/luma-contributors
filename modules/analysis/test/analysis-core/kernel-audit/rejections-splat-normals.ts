// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {KernelAuditRejection} from './kernel-audit-rejection-type';

/** Expected allocation-free refusals for each normal raster or composite shape cap. */
export const SPLAT_NORMALS_REJECTIONS: readonly KernelAuditRejection[] = [
  ...(['covariance', 'depth'] as const).flatMap(method =>
    (['width', 'height'] as const).map(
      (axis): KernelAuditRejection => ({
        exportName: 'GPUSplatNormals',
        name: `${method} ${axis} one above 8192`,
        phase: 'construction',
        kind: 'dispatch',
        limit: 8192,
        rejects: new RegExp(
          `^Error: gpu-splat-normals ${axis} must be an integer in \\[1, 8192\\]$`
        )
      })
    )
  ),
  {
    exportName: 'GPUSplatNormals',
    name: 'covariance tile edge one above 64',
    phase: 'construction',
    kind: 'dispatch',
    limit: 64,
    rejects: /^Error: gpu-splat-normals frame\.tileSize must be an integer in \[1, 64\]$/
  },
  {
    exportName: 'GPUSplatNormals',
    name: 'covariance walk cap one above 65536',
    phase: 'construction',
    kind: 'dispatch',
    limit: 65536,
    rejects: /^Error: gpu-splat-normals maximumTileSplats must be an integer in \[1, 65536\]$/
  },
  {
    exportName: 'GPUSplatNormals',
    name: 'covariance output one pixel above the core binding limit',
    kind: 'binding',
    limit: 128 * 1024 * 1024,
    rejects: /^Error: gpu-splat-normals output\.normals chunk 0 .*134217728/
  },
  {
    exportName: 'GPUSplatNormals',
    name: 'depth output one pixel above the core binding limit',
    kind: 'binding',
    limit: 128 * 1024 * 1024,
    rejects: /^Error: gpu-splat-normals output\.normals chunk 0 .*134217728/
  }
];
