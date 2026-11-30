// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS,
  GPU_SPLAT_MAXIMUM_VOXEL_CELLS,
  GPU_SPLAT_TO_MESH_MAXIMUM_TRIANGLES
} from '@luma-contributors/analysis/splat-analysis';
import type {KernelAuditRejection} from './kernel-audit-rejection-type';

/** Expected construction refusals for the mesh shape caps. */
export const SPLAT_MESH_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    exportName: 'GPUSplatToMesh',
    name: 'voxel axis one above maximum',
    phase: 'construction',
    kind: 'dispatch',
    limit: GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS,
    rejects: /^Error: gpu-splat-to-mesh grid\.dimensions\[0\] must be an integer in \[1, 8192\]$/
  },
  {
    exportName: 'GPUSplatToMesh',
    name: 'voxel volume one above maximum',
    phase: 'construction',
    kind: 'binding',
    limit: GPU_SPLAT_MAXIMUM_VOXEL_CELLS,
    rejects: /^Error: gpu-splat-to-mesh grid cell count must be an integer in \[1, 33554432\]$/
  },
  {
    exportName: 'GPUSplatToMesh',
    name: 'triangle capacity one above maximum',
    phase: 'construction',
    kind: 'binding',
    limit: GPU_SPLAT_TO_MESH_MAXIMUM_TRIANGLES,
    rejects:
      /^Error: gpu-splat-to-mesh output\.positions\.length \/ 3 \(triangle capacity\) must be an integer in \[0, 3728270\]$/
  }
];
