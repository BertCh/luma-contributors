// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {KernelAuditRejection} from './kernel-audit-rejection-type';

const EXPORT_NAME = 'GPUSplatVoxelMerge';

/** Expected construction and preflight refusals one beyond the merge limits. */
export const SPLAT_MERGE_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    exportName: EXPORT_NAME,
    name: 'scene one above the row limit',
    phase: 'construction',
    kind: 'binding',
    limit: 1048576,
    rejects: /^Error: gpu-splat-voxel-merge scene row count must be an integer in \[0, 1048576\]$/
  },
  {
    exportName: EXPORT_NAME,
    name: 'output capacity one above the row limit',
    phase: 'construction',
    kind: 'binding',
    limit: 1048576,
    rejects: /^Error: gpu-splat-voxel-merge outputCapacity must be an integer in \[0, 1048576\]$/
  },
  {
    exportName: EXPORT_NAME,
    name: 'voxel walk one above the retained source limit',
    phase: 'construction',
    kind: 'dispatch',
    limit: 4096,
    rejects: /^Error: gpu-splat-voxel-merge maximumRowsPerVoxel must be an integer in \[1, 4096\]$/
  },
  {
    exportName: EXPORT_NAME,
    name: 'grid axis one above the cell limit',
    phase: 'construction',
    kind: 'dispatch',
    limit: 8192,
    rejects:
      /^Error: gpu-splat-voxel-merge grid\.dimensions\[0\] must be an integer in \[1, 8192\]$/
  },
  {
    exportName: EXPORT_NAME,
    name: 'grid volume one above the cell limit',
    phase: 'construction',
    kind: 'dispatch',
    limit: 33554432,
    rejects: /^Error: gpu-splat-voxel-merge grid cell count must be an integer in \[1, 33554432\]$/
  },
  {
    exportName: EXPORT_NAME,
    name: 'fit scratch one byte above the device binding limit',
    phase: 'declaration',
    kind: 'binding',
    limit: 119,
    rejects:
      /^Error: gpu-splat-voxel-merge fit scratch needs 120 bytes in one binding \(limit 119\)/
  }
];
