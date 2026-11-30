// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPU_SPLAT_CHANGE_DETECTION_MAXIMUM_PIXELS} from '../../../src/splat-analysis/operations/gpu-splat-change-detection';
import {GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS} from '../../../src/splat-analysis/operations/splat-limits';
import type {KernelAuditRejection} from './kernel-audit-rejection-type';

/** Above-maximum rejection companions of GPUSplatChangeDetection. */
export const SPLAT_CHANGE_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    exportName: 'GPUSplatChangeDetection',
    name: 'width-above-maximum',
    kind: 'dispatch',
    phase: 'construction',
    limit: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
    rejects: /^Error: gpu-splat-change-detection width must be an integer in \[1, 8192\]$/
  },
  {
    exportName: 'GPUSplatChangeDetection',
    name: 'height-above-maximum',
    kind: 'dispatch',
    phase: 'construction',
    limit: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
    rejects: /^Error: gpu-splat-change-detection height must be an integer in \[1, 8192\]$/
  },
  {
    exportName: 'GPUSplatChangeDetection',
    name: 'pixels-above-maximum',
    kind: 'binding',
    phase: 'construction',
    limit: GPU_SPLAT_CHANGE_DETECTION_MAXIMUM_PIXELS,
    rejects:
      /^Error: gpu-splat-change-detection width \* height must be an integer in \[1, 4194304\]$/
  }
];
