// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPU_SPLAT_PRINCIPAL_AXES_MAXIMUM_ROWS} from '@luma-contributors/analysis/splat-analysis';
import type {KernelAuditRejection} from './kernel-audit-rejection-type';

/** Construction refusal immediately above the principal axes binding cap. */
export const SPLAT_AXES_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    exportName: 'GPUSplatPrincipalAxes',
    name: 'scene row count one above the binding cap',
    phase: 'construction',
    kind: 'binding',
    limit: GPU_SPLAT_PRINCIPAL_AXES_MAXIMUM_ROWS,
    rejects:
      /^Error: gpu-splat-principal-axes scene\.positions\.length must be an integer in \[0, 5592405\]$/,
    validation: {
      id: 'gpu-splat-principal-axes',
      contributor: 'gpu-splat-principal-axes',
      code: 'INTEGER_RANGE',
      path: 'scene.positions.length',
      received: GPU_SPLAT_PRINCIPAL_AXES_MAXIMUM_ROWS + 1,
      expected: {
        minimum: 0,
        maximum: GPU_SPLAT_PRINCIPAL_AXES_MAXIMUM_ROWS,
        source: 'GPU_SPLAT_PRINCIPAL_AXES_MAXIMUM_ROWS'
      }
    }
  }
];
