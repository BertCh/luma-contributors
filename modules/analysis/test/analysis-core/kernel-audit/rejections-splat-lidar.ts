// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {KernelAuditRejection} from './kernel-audit-rejection-type';

function reject(name: string, limit: number, rejects: RegExp): KernelAuditRejection {
  return {
    exportName: 'GPUSplatSimulateLiDAR',
    name,
    limit,
    rejects,
    phase: 'construction',
    kind: 'dispatch'
  };
}

/** Construction refusals matching the LiDAR audit's capacity cases. */
export const SPLAT_LIDAR_REJECTIONS: readonly KernelAuditRejection[] = [
  reject(
    'ray cells one above cap',
    24576,
    /^Error: gpu-splat-simulate-lidar maximumRayCells must be an integer in \[1, 24576\]$/
  ),
  reject(
    'cell list one above cap',
    4096,
    /^Error: gpu-splat-simulate-lidar maximumCellSplats must be an integer in \[1, 4096\]$/
  ),
  reject(
    'ordered responses one above cap',
    128,
    /^Error: gpu-splat-simulate-lidar maximumCellResponses must be an integer in \[1, 128\]$/
  ),
  reject(
    'ray count one above cap',
    2097152,
    /^Error: gpu-splat-simulate-lidar ray count must be an integer in \[0, 2097152\]$/
  ),
  reject(
    'scene rows one above cap',
    2097152,
    /^Error: gpu-splat-simulate-lidar scene row count must be an integer in \[0, 2097152\]$/
  ),
  reject(
    'grid axis one above cap',
    8192,
    /^Error: gpu-splat-simulate-lidar rayGrid\.dimensions\[0\] must be an integer in \[1, 8192\]$/
  ),
  reject(
    'grid volume one above cap',
    33554432,
    /^Error: gpu-splat-simulate-lidar rayGrid cell count must be an integer in \[1, 33554432\]$/
  ),
  reject(
    'channelCount one above cap',
    2097152,
    /^Error: gpu-splat-simulate-lidar channelCount must be an integer in \[1, 2097152\]$/
  ),
  reject(
    'azimuthStepCount one above cap',
    2097152,
    /^Error: gpu-splat-simulate-lidar azimuthStepCount must be an integer in \[1, 2097152\]$/
  ),
  reject(
    'width one above cap',
    2097152,
    /^Error: gpu-splat-simulate-lidar width must be an integer in \[1, 2097152\]$/
  ),
  reject(
    'height one above cap',
    2097152,
    /^Error: gpu-splat-simulate-lidar height must be an integer in \[1, 2097152\]$/
  ),
  {
    exportName: 'GPUSplatSimulateLiDAR',
    name: 'CSR offset sentinel one word above the core binding limit',
    kind: 'binding',
    limit: 128 * 1024 * 1024,
    rejects:
      /^Error: gpu-splat-simulate-lidar offsets chunk 0 needs 134217732 bytes in one binding \(limit 134217728\)/
  }
];
