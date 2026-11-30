// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {KernelAuditRejection} from './kernel-audit-rejection-type';

function reject(name: string, limit: number, prop: string, minimum = 1): KernelAuditRejection {
  const escapedProp = prop.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  return {
    exportName: 'GPUSplatSkyViewFactor',
    name,
    limit,
    rejects: new RegExp(
      `^Error: gpu-splat-sky-view-factor ${escapedProp} must be an integer in \\[${minimum}, ${limit}\\]$`
    ),
    kind: 'dispatch',
    phase: 'construction'
  };
}

/** Constructor-stage refusals at one above the documented capacity of each axis. */
export const SPLAT_SKYVIEW_REJECTIONS: readonly KernelAuditRejection[] = [
  reject('directions one above cap', 8192, 'directionCount'),
  reject('sectors one above cap', 32, 'sectorCount'),
  reject('pairs one above cap', 2097152, 'targets.length * directionCount', 0),
  reject('ray cells one above cap', 24576, 'maximumRayCells'),
  reject('cell candidates one above cap', 4096, 'maximumCellSplats'),
  reject('scene rows one above cap', 2097152, 'scene row count', 0),
  reject('grid axis one above cap', 8192, 'rayGrid.dimensions[0]'),
  reject('grid volume one above cap', 33554432, 'rayGrid cell count'),
  {
    exportName: 'GPUSplatSkyViewFactor',
    name: 'one target above the openness output binding',
    kind: 'binding',
    limit: 128 * 1024 * 1024,
    rejects: /^Error: gpu-splat-sky-view-factor .*openness.*134217728/
  },
  {
    exportName: 'GPUSplatSkyViewFactor',
    name: 'CSR offset sentinel one word above the core binding limit',
    kind: 'binding',
    limit: 128 * 1024 * 1024,
    rejects:
      /^Error: gpu-splat-sky-view-factor rayGrid\.cellOffsets chunk 0 needs 134217732 bytes in one binding \(limit 134217728\)/
  }
];
