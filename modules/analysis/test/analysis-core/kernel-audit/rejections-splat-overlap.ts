// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY,
  GPU_SPLAT_OVERLAP_MAXIMUM_ROWS
} from '@luma-contributors/analysis/splat-analysis';
import type {KernelAuditRejection} from './kernel-audit-rejection-type';

/** Construction refusals for the row binding and single-invocation neighbor caps. */
export const SPLAT_OVERLAP_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    exportName: 'GPUSplatOverlap',
    name: 'scene row count one above the binding cap',
    phase: 'construction',
    kind: 'binding',
    limit: GPU_SPLAT_OVERLAP_MAXIMUM_ROWS,
    rejects:
      /^Error: gpu-splat-overlap scene\.positions\.length must be an integer in \[0, 524288\]$/,
    validation: {
      id: 'gpu-splat-overlap',
      contributor: 'gpu-splat-overlap',
      code: 'INTEGER_RANGE',
      path: 'scene.positions.length',
      received: GPU_SPLAT_OVERLAP_MAXIMUM_ROWS + 1,
      expected: {
        minimum: 0,
        maximum: GPU_SPLAT_OVERLAP_MAXIMUM_ROWS,
        source: 'GPU_SPLAT_OVERLAP_MAXIMUM_ROWS'
      }
    }
  },
  {
    exportName: 'GPUSplatOverlap',
    name: 'neighbor capacity one above the walk cap',
    phase: 'construction',
    kind: 'dispatch',
    limit: GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY,
    rejects: /^Error: gpu-splat-overlap neighbors\.capacity must be an integer in \[1, 64\]$/,
    validation: {
      id: 'gpu-splat-overlap',
      contributor: 'gpu-splat-overlap',
      code: 'INTEGER_RANGE',
      path: 'neighbors.capacity',
      received: GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY + 1,
      expected: {
        minimum: 1,
        maximum: GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY,
        source: 'GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY'
      }
    }
  }
];
