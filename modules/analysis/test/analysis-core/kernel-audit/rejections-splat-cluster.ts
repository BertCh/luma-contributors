// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_SPLAT_CLUSTERING_MAXIMUM_ITERATIONS,
  GPU_SPLAT_CLUSTERING_MAXIMUM_ROWS,
  GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY
} from '@luma-contributors/analysis/splat-analysis';
import type {KernelAuditRejection} from './kernel-audit-rejection-type';

/** Above-cap construction refusals for the clustering cases. */
export const SPLAT_CLUSTER_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    exportName: 'GPUSplatClustering',
    name: 'scene row count one above the edge binding cap',
    phase: 'construction',
    kind: 'binding',
    limit: GPU_SPLAT_CLUSTERING_MAXIMUM_ROWS,
    rejects:
      /^Error: gpu-splat-clustering scene\.positions\.length must be an integer in \[0, 524288\]$/
  },
  {
    exportName: 'GPUSplatClustering',
    name: 'neighbor capacity one above the walk cap',
    phase: 'construction',
    kind: 'dispatch',
    limit: GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY,
    rejects: /^Error: gpu-splat-clustering neighbors\.capacity must be an integer in \[1, 64\]$/
  },
  {
    exportName: 'GPUSplatClustering',
    name: 'iteration count one above the unroll cap',
    phase: 'construction',
    kind: 'dispatch',
    limit: GPU_SPLAT_CLUSTERING_MAXIMUM_ITERATIONS,
    rejects: /^Error: gpu-splat-clustering maximumIterations must be an integer in \[0, 64\]$/
  },
  {
    exportName: 'GPUSplatClustering',
    name: 'minimum cluster size one above the scene cap',
    phase: 'construction',
    kind: 'dispatch',
    limit: GPU_SPLAT_CLUSTERING_MAXIMUM_ROWS,
    rejects: /^Error: gpu-splat-clustering minimumClusterSize must be an integer in \[1, 524288\]$/
  }
];
