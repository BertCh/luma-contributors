// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {KernelAuditRejection} from './kernel-audit-rejection-type';

export const SPLAT_VIEW_COLOR_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    exportName: 'GPUSplatViewColor',
    name: 'degree 3 one row above the portable cap',
    kind: 'binding',
    phase: 'construction',
    limit: 699050,
    rejects:
      /^Error: gpu-splat-view-color coefficients\.length \/ 16 \(Gaussian rows\) must be an integer in \[0, 699050\]$/
  },
  {
    exportName: 'GPUSplatSHRotation',
    name: 'degree 3 one row above the portable cap',
    kind: 'binding',
    phase: 'construction',
    limit: 699050,
    rejects:
      /^Error: gpu-splat-sh-rotation coefficients\.length \/ 16 \(Gaussian rows\) must be an integer in \[0, 699050\]$/
  }
];
