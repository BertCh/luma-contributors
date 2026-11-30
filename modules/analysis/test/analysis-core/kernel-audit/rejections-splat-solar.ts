// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {KernelAuditRejection} from './kernel-audit-rejection-type';

function reject(name: string, limit: number, rejects: RegExp): KernelAuditRejection {
  return {
    exportName: 'GPUSplatSolarExposure',
    name,
    limit,
    rejects,
    phase: 'construction',
    kind: 'dispatch'
  };
}

/** Construction-time refusal rows matching the solar audit cases. */
export const SPLAT_SOLAR_REJECTIONS: readonly KernelAuditRejection[] = [
  reject(
    'direction count one above cap',
    8192,
    /^Error: gpu-splat-solar-exposure directionCount must be an integer in \[0, 8192\]$/
  ),
  reject(
    'target-direction count one above cap',
    2097152,
    /^Error: gpu-splat-solar-exposure targets\.length \* directionCount must be an integer in \[0, 2097152\]$/
  ),
  reject(
    'ray cells one above cap',
    24576,
    /^Error: gpu-splat-solar-exposure maximumRayCells must be an integer in \[1, 24576\]$/
  ),
  reject(
    'cell list one above cap',
    4096,
    /^Error: gpu-splat-solar-exposure maximumCellSplats must be an integer in \[1, 4096\]$/
  ),
  reject(
    'scene rows one above cap',
    2097152,
    /^Error: gpu-splat-solar-exposure scene row count must be an integer in \[0, 2097152\]$/
  ),
  reject(
    'grid axis one above cap',
    8192,
    /^Error: gpu-splat-solar-exposure rayGrid\.dimensions\[0\] must be an integer in \[1, 8192\]$/
  ),
  reject(
    'grid volume one above cap',
    33554432,
    /^Error: gpu-splat-solar-exposure rayGrid cell count must be an integer in \[1, 33554432\]$/
  ),
  {
    exportName: 'GPUSplatSolarExposure',
    name: 'CSR offset sentinel one word above the core binding limit',
    kind: 'binding',
    limit: 128 * 1024 * 1024,
    rejects:
      /^Error: gpu-splat-solar-exposure rayGrid\.cellOffsets chunk 0 needs 134217732 bytes in one binding \(limit 134217728\)/
  }
];
