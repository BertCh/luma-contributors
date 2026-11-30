// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPU_SPLAT_SHAPE_STATISTICS_MAXIMUM_ROWS} from '@luma-contributors/analysis/splat-analysis';
import type {KernelAuditRejection} from './kernel-audit-rejection-type';

/** Construction refusal for the shape statistics row cap. */
export const SPLAT_SHAPE_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    exportName: 'GPUSplatShapeStatistics',
    name: 'scene row count one above the binding cap',
    phase: 'construction',
    kind: 'binding',
    limit: GPU_SPLAT_SHAPE_STATISTICS_MAXIMUM_ROWS,
    rejects:
      /^Error: gpu-splat-shape-statistics scene\.positions\.length must be an integer in \[0, 8388608\]$/,
    validation: {
      id: 'gpu-splat-shape-statistics',
      contributor: 'gpu-splat-shape-statistics',
      code: 'INTEGER_RANGE',
      path: 'scene.positions.length',
      received: GPU_SPLAT_SHAPE_STATISTICS_MAXIMUM_ROWS + 1,
      expected: {
        minimum: 0,
        maximum: GPU_SPLAT_SHAPE_STATISTICS_MAXIMUM_ROWS,
        source: 'GPU_SPLAT_SHAPE_STATISTICS_MAXIMUM_ROWS'
      }
    }
  }
];
