// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_SPLAT_SELECTION_MAXIMUM_CLASSES,
  GPU_SPLAT_TRIPLET_MAXIMUM_ROWS
} from '@luma-contributors/analysis/splat-analysis';
import {GPU_SPLAT_TRANSFORM_MAXIMUM_ROWS} from '../../../src/splat-analysis/operations/gpu-splat-transform-validity';
import type {KernelAuditRejection} from './kernel-audit-rejection-type';

/** Capacity refusals for the Transform and Selection audit cases. */
export const SPLAT_TRANSFORM_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    exportName: 'GPUSplatTransform',
    name: 'one row above the portable row cap',
    kind: 'binding',
    phase: 'construction',
    limit: GPU_SPLAT_TRANSFORM_MAXIMUM_ROWS,
    rejects:
      /^Error: gpu-splat-transform scene\.positions\.length must be an integer in \[0, 8388608\]$/
  },
  {
    exportName: 'GPUSplatToTriplet',
    name: 'one row above the portable row cap',
    kind: 'binding',
    limit: GPU_SPLAT_TRIPLET_MAXIMUM_ROWS,
    rejects:
      /^Error: gpu-splat-to-triplet scene\.positions\.length must be an integer in \[0, 3728270\]$/
  },
  {
    exportName: 'GPUSplatFromTriplet',
    name: 'one row above the portable row cap',
    kind: 'binding',
    limit: GPU_SPLAT_TRIPLET_MAXIMUM_ROWS,
    rejects:
      /^Error: gpu-splat-from-triplet triplets\.sourceIds\.length must be an integer in \[0, 3728270\]$/
  },
  {
    exportName: 'GPUSplatSelection',
    name: 'one row above the portable row cap',
    kind: 'binding',
    phase: 'construction',
    limit: GPU_SPLAT_TRANSFORM_MAXIMUM_ROWS,
    rejects:
      /^Error: gpu-splat-selection scene\.positions\.length must be an integer in \[0, 8388608\]$/
  },
  {
    exportName: 'GPUSplatSelection',
    name: 'one entry above the semantic class cap',
    kind: 'dispatch',
    phase: 'construction',
    limit: GPU_SPLAT_SELECTION_MAXIMUM_CLASSES,
    rejects:
      /^Error: gpu-splat-selection criteria\.classes\.capacity must be an integer in \[0, 32\]$/
  }
];
