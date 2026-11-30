// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {KernelAuditRejection} from './kernel-audit-rejection-type';

const EXPORT_NAME = 'GPUSplatSimplify';

/** Refusals immediately above the accepted row, bin, key and grid limits. */
export const SPLAT_SIMPLIFY_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    exportName: EXPORT_NAME,
    name: 'scene one above the row cap',
    phase: 'construction',
    kind: 'binding',
    limit: 1048576,
    rejects: /^Error: gpu-splat-simplify scene row count must be an integer in \[0, 1048576\]$/
  },
  {
    exportName: EXPORT_NAME,
    name: 'output one above the row cap',
    phase: 'construction',
    kind: 'binding',
    limit: 1048576,
    rejects: /^Error: gpu-splat-simplify outputCapacity must be an integer in \[0, 1048576\]$/
  },
  {
    exportName: EXPORT_NAME,
    name: 'fit walk one above the group cap',
    phase: 'construction',
    kind: 'dispatch',
    limit: 4096,
    rejects: /^Error: gpu-splat-simplify maximumRowsPerGroup must be an integer in \[1, 4096\]$/
  },
  {
    exportName: EXPORT_NAME,
    name: 'colour one above the bin cap',
    phase: 'construction',
    kind: 'dispatch',
    limit: 256,
    rejects: /^Error: gpu-splat-simplify key\.colorLevels must be an integer in \[1, 256\]$/
  },
  {
    exportName: EXPORT_NAME,
    name: 'normal one above the bin cap',
    phase: 'construction',
    kind: 'dispatch',
    limit: 256,
    rejects: /^Error: gpu-splat-simplify key\.normalLevels must be an integer in \[1, 256\]$/
  },
  {
    exportName: EXPORT_NAME,
    name: 'composite key one above the packed bit cap',
    phase: 'construction',
    kind: 'dispatch',
    limit: 62,
    rejects: /^Error: gpu-splat-simplify key combined bit count must be an integer in \[0, 62\]$/
  },
  {
    exportName: EXPORT_NAME,
    name: 'grid axis one above the cell cap',
    phase: 'construction',
    kind: 'dispatch',
    limit: 8192,
    rejects: /^Error: gpu-splat-simplify grid\.dimensions\[0\] must be an integer in \[1, 8192\]$/
  },
  {
    exportName: EXPORT_NAME,
    name: 'grid volume one above the cell cap',
    phase: 'construction',
    kind: 'dispatch',
    limit: 33554432,
    rejects: /^Error: gpu-splat-simplify grid cell count must be an integer in \[1, 33554432\]$/
  },
  {
    exportName: EXPORT_NAME,
    name: 'fit scratch one byte above the binding limit',
    phase: 'declaration',
    kind: 'binding',
    limit: 319,
    rejects: /^Error: gpu-splat-simplify fit scratch needs 320 bytes in one binding \(limit 319\)/
  }
];
