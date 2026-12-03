// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUSplatMeasurement} from '@luma-contributors/analysis/splat-analysis';
import type {KernelAuditRejection} from './kernel-audit-rejection-type';

const exportName = 'GPUSplatMeasurement';
const limits = GPUSplatMeasurement.limits;

export const SPLAT_MEASUREMENT_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    exportName,
    name: 'grid cell count above maximum',
    phase: 'construction',
    kind: 'binding',
    limit: limits.maximumCells,
    rejects: /^Error: gpu-splat-measurement grid cell count must be at most 262144$/
  },
  {
    exportName,
    name: 'triangle capacity one above maximum',
    phase: 'construction',
    kind: 'binding',
    limit: limits.maximumTriangles,
    rejects: /^Error: gpu-splat-measurement maximumTriangles must be an integer in \[1, 65536\]$/
  },
  {
    exportName,
    name: 'visit budget one above maximum',
    phase: 'construction',
    kind: 'dispatch',
    limit: limits.maximumVisitedNodes,
    rejects:
      /^Error: gpu-splat-measurement maximumVisitedNodes must be an integer in \[1, 131071\]$/
  },
  {
    exportName,
    name: 'voxel reach one above maximum',
    phase: 'construction',
    kind: 'dispatch',
    limit: limits.maximumReachCells,
    rejects: /^Error: gpu-splat-measurement maximumReachCells must be an integer in \[1, 8\]$/
  }
];
