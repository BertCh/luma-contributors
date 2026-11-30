// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS
} from '../../../src/splat-analysis/operations/splat-limits';
import type {KernelAuditRejection} from './kernel-audit-rejection-type';

const EXPORT_NAME = 'GPUSplatDepthToPointCloud';
const AXIS_MAXIMUM = GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS;

/** Expected construction and binding refusals for the unprojection audit. */
export const SPLAT_UNPROJECT_REJECTIONS: readonly KernelAuditRejection[] = [
  ...(['width', 'height', 'stride'] as const).map(property => ({
    exportName: EXPORT_NAME,
    name: `${property}-above-maximum`,
    kind: 'binding' as const,
    phase: 'construction' as const,
    limit: AXIS_MAXIMUM,
    rejects: new RegExp(
      `^Error: gpu-splat-depth-to-point-cloud ${property} must be an integer in \\[1, ${AXIS_MAXIMUM}\\]$`
    )
  })),
  {
    exportName: EXPORT_NAME,
    name: 'capacity-above-sampled-count',
    kind: 'binding',
    phase: 'construction',
    limit: 4,
    rejects:
      /^Error: gpu-splat-depth-to-point-cloud output.positions.length must be an integer in \[0, 4\]$/
  },
  {
    exportName: EXPORT_NAME,
    name: 'camera-parameters-one-word-above-length',
    kind: 'binding',
    phase: 'construction',
    limit: GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
    rejects: /^Error: gpu-splat-depth-to-point-cloud cameraParameters must have 24 rows$/
  },
  {
    exportName: EXPORT_NAME,
    name: 'rgba-binding-one-word-above-maximum',
    kind: 'binding',
    phase: 'declaration',
    limit: 134217728,
    rejects:
      /^Error: gpu-splat-depth-to-point-cloud colors chunk 0 needs 134217732 bytes in one binding \(limit 134217728\)/
  },
  {
    exportName: 'GPUSplatDepthToPointCloud',
    name: 'compact positions one sampled pixel above the core scratch maximum',
    kind: 'binding',
    limit: 128 * 1024 * 1024,
    rejects:
      /^Error: gpu-splat-depth-to-point-cloud projected position scratch needs 134217732 bytes in one binding \(limit 134217728\)/
  }
];
