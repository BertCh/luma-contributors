// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {KernelAuditRejection} from './kernel-audit-rejection-type';

/** Expected refusals at one above the voxel-grid construction and scratch binding limits. */
export const SPLAT_VOXEL_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    exportName: 'GPUSplatToVoxelGrid',
    name: 'grid axis one above the cell limit',
    phase: 'construction',
    kind: 'dispatch',
    limit: 8192,
    rejects:
      /^Error: gpu-splat-to-voxel-grid grid\.dimensions\[0\] must be an integer in \[1, 8192\]$/
  },
  {
    exportName: 'GPUSplatToVoxelGrid',
    name: 'grid volume one above the cell limit',
    phase: 'construction',
    kind: 'binding',
    limit: 33554432,
    rejects:
      /^Error: gpu-splat-to-voxel-grid grid cell count must be an integer in \[1, 33554432\]$/
  },
  {
    exportName: 'GPUSplatToVoxelGrid',
    name: 'reach one above the per-axis limit',
    phase: 'construction',
    kind: 'dispatch',
    limit: 8,
    rejects: /^Error: gpu-splat-to-voxel-grid maximumReachCells must be an integer in \[1, 8\]$/
  },
  {
    exportName: 'GPUSplatToVoxelGrid',
    name: 'scene one above the row limit',
    phase: 'construction',
    kind: 'binding',
    limit: 8388608,
    rejects: /^Error: gpu-splat-to-voxel-grid scene row count must be an integer in \[0, 8388608\]$/
  },
  {
    exportName: 'GPUSplatToVoxelGrid',
    name: 'scratch one byte above the device binding limit',
    phase: 'declaration',
    kind: 'binding',
    limit: 55,
    rejects:
      /^Error: gpu-splat-to-voxel-grid voxel scratch needs 56 bytes in one binding \(limit 55\)/
  }
];
