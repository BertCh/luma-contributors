// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {KernelAuditRejection} from './kernel-audit-rejection-type';

const exportName = 'GPUSplatRaycast';

function reject(name: string, limit: number, rejects: RegExp): KernelAuditRejection {
  return {exportName, name, limit, rejects, phase: 'construction', kind: 'dispatch'};
}

/** Allocation-free construction rejections for raycast and inherited grid limits. */
export const SPLAT_RAYCAST_REJECTIONS: readonly KernelAuditRejection[] = [
  reject(
    'ray cells one above cap',
    24576,
    /^Error: gpu-splat-raycast maximumRayCells must be an integer in \[1, 24576\]$/
  ),
  reject(
    'cell list one above cap',
    4096,
    /^Error: gpu-splat-raycast maximumCellSplats must be an integer in \[1, 4096\]$/
  ),
  reject(
    'ordered responses one above cap',
    128,
    /^Error: gpu-splat-raycast maximumCellResponses must be an integer in \[1, 128\]$/
  ),
  reject(
    'ray count one above cap',
    2097152,
    /^Error: gpu-splat-raycast ray count must be an integer in \[0, 2097152\]$/
  ),
  reject(
    'scene rows one above cap',
    2097152,
    /^Error: gpu-splat-raycast scene row count must be an integer in \[0, 2097152\]$/
  ),
  reject(
    'grid axis one above cap',
    8192,
    /^Error: gpu-splat-raycast rayGrid\.dimensions\[0\] must be an integer in \[1, 8192\]$/
  ),
  reject(
    'grid volume one above cap',
    33554432,
    /^Error: gpu-splat-raycast rayGrid cell count must be an integer in \[1, 33554432\]$/
  ),
  {
    exportName: 'GPUSplatRaycast',
    name: 'CSR offset sentinel one word above the core binding limit',
    kind: 'binding',
    limit: 128 * 1024 * 1024,
    rejects:
      /^Error: gpu-splat-raycast offsets chunk 0 needs 134217732 bytes in one binding \(limit 134217728\)/
  }
];
