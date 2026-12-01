// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_SPLAT_DENSITY_MAXIMUM_ROWS,
  GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY
} from '@luma-contributors/analysis/splat-analysis';
import type {KernelAuditRejection} from './kernel-audit-rejection-type';

/** Structured construction refusals above the density binding and serial walk caps. */
export const SPLAT_DENSITY_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    exportName: 'GPUSplatDensity',
    name: 'scene row count one above the binding cap',
    phase: 'construction',
    kind: 'binding',
    limit: GPU_SPLAT_DENSITY_MAXIMUM_ROWS,
    rejects:
      /^Error: gpu-splat-density scene\.positions\.length must be an integer in \[0, 524288\]$/,
    validation: {
      id: 'gpu-splat-density',
      contributor: 'gpu-splat-density',
      code: 'INTEGER_RANGE',
      path: 'scene.positions.length',
      received: GPU_SPLAT_DENSITY_MAXIMUM_ROWS + 1,
      expected: {
        minimum: 0,
        maximum: GPU_SPLAT_DENSITY_MAXIMUM_ROWS,
        source: 'GPU_SPLAT_DENSITY_MAXIMUM_ROWS'
      }
    }
  },
  {
    exportName: 'GPUSplatDensity',
    name: 'neighbor capacity one above the serial walk cap',
    phase: 'construction',
    kind: 'dispatch',
    limit: GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY,
    rejects: /^Error: gpu-splat-density neighbors\.capacity must be an integer in \[1, 64\]$/,
    validation: {
      id: 'gpu-splat-density',
      contributor: 'gpu-splat-density',
      code: 'INTEGER_RANGE',
      path: 'neighbors.capacity',
      received: GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY + 1,
      expected: {
        minimum: 1,
        maximum: GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY,
        source: 'GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY'
      }
    }
  },
  {
    exportName: 'GPUSplatDensity',
    name: 'literal neighborCount one above the neighbor capacity',
    kind: 'dispatch',
    limit: 2,
    rejects: /^Error: gpu-splat-density neighborCount must be an integer in \[1, 2\]$/
  }
];
