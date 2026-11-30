// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {KernelAuditRejection} from './kernel-audit-rejection-type';

/** ID-prefixed, allocation-free refusals for the viewshed construction caps. */
export const SPLAT_VIEWSHED_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    exportName: 'GPUSplatViewshed',
    name: 'target count one above 8388608',
    phase: 'construction',
    kind: 'binding',
    limit: 8388608,
    rejects: /^Error: gpu-splat-viewshed targets\.length must be an integer in \[0, 8388608\]$/
  },
  {
    exportName: 'GPUSplatViewshed',
    name: 'width one above 8192',
    phase: 'construction',
    kind: 'dispatch',
    limit: 8192,
    rejects: /^Error: gpu-splat-viewshed width must be an integer in \[1, 8192\]$/
  },
  {
    exportName: 'GPUSplatViewshed',
    name: 'height one above 8192',
    phase: 'construction',
    kind: 'dispatch',
    limit: 8192,
    rejects: /^Error: gpu-splat-viewshed height must be an integer in \[1, 8192\]$/
  },
  {
    exportName: 'GPUSplatViewshed',
    name: 'tile edge one above 64',
    phase: 'construction',
    kind: 'dispatch',
    limit: 64,
    rejects: /^Error: gpu-splat-viewshed frame\.tileSize must be an integer in \[1, 64\]$/
  },
  {
    exportName: 'GPUSplatViewshed',
    name: 'row count one above uint32',
    phase: 'construction',
    kind: 'dispatch',
    limit: 0xffffffff,
    rejects: /^Error: gpu-splat-viewshed frame\.rowCount must be an integer in \[0, 4294967295\]$/
  },
  {
    exportName: 'GPUSplatViewshed',
    name: 'walk cap one above 65536',
    phase: 'construction',
    kind: 'dispatch',
    limit: 65536,
    rejects: /^Error: gpu-splat-viewshed maximumTileSplats must be an integer in \[1, 65536\]$/
  }
];
