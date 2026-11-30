// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
  GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS,
  GPU_SPLAT_MAXIMUM_VOXEL_CELLS
} from '@luma-contributors/analysis/splat-analysis';
import type {KernelAuditRejection} from './kernel-audit-rejection-type';

/** Above-limit TSDF shapes refused during contributor construction. */
export const SPLAT_TSDF_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    exportName: 'GPUSplatTSDFFusion',
    name: 'image width one above the axis cap',
    kind: 'dispatch',
    phase: 'construction',
    limit: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
    rejects: /^Error: gpu-splat-tsdf-fusion width must be an integer in \[1, 8192\]$/
  },
  {
    exportName: 'GPUSplatTSDFFusion',
    name: 'image height one above the axis cap',
    kind: 'dispatch',
    phase: 'construction',
    limit: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
    rejects: /^Error: gpu-splat-tsdf-fusion height must be an integer in \[1, 8192\]$/
  },
  {
    exportName: 'GPUSplatTSDFFusion',
    name: 'grid axis one above the voxel axis cap',
    kind: 'dispatch',
    phase: 'construction',
    limit: GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS,
    rejects:
      /^Error: gpu-splat-tsdf-fusion grid\.dimensions\[0\] must be an integer in \[1, 8192\]$/
  },
  {
    exportName: 'GPUSplatTSDFFusion',
    name: 'grid volume one above the voxel cell cap',
    kind: 'binding',
    phase: 'construction',
    limit: GPU_SPLAT_MAXIMUM_VOXEL_CELLS,
    rejects: /^Error: gpu-splat-tsdf-fusion grid cell count must be an integer in \[1, 33554432\]$/
  }
];
