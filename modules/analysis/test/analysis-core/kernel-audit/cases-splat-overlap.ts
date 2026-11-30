// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatOverlap,
  GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY,
  GPU_SPLAT_OVERLAP_MAXIMUM_ROWS,
  GPU_SPLAT_OVERLAP_PARAMETER_LENGTH
} from '@luma-contributors/analysis/splat-analysis';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

function buildOverlap(context: KernelAuditContext, rows: number, capacity: number) {
  const {graph, view} = context;
  graph.add(
    context.construct(GPUSplatOverlap, {
      scene: {
        positions: view('float32x3', rows),
        scales: view('float32x3', rows),
        rotations: view('float32x4', rows),
        opacities: view('float32', rows),
        mask: view('uint32', rows)
      },
      neighbors: {
        indices: view('uint32', rows * capacity),
        counts: view('uint32', rows),
        squaredDistances: view('float32', rows * capacity),
        status: view('uint32', rows),
        capacity
      },
      parameters: view('float32', GPU_SPLAT_OVERLAP_PARAMETER_LENGTH),
      weightedBy: 'opacity',
      output: {
        overlaps: view('float32', rows * capacity),
        maximumOverlaps: view('float32', rows),
        maximumOverlapRows: view('uint32', rows),
        overlapSums: view('float32', rows),
        overlapCounts: view('uint32', rows),
        rowStatus: view('uint32', rows),
        status: {candidateOverflow: view('uint32', 1), invalidCount: view('uint32', 1)}
      }
    })
  );
}

/** Maximum overlap shape and one-above-cap construction cases. */
export const SPLAT_OVERLAP_CASES: KernelAuditCase[] = [
  {
    exportName: 'GPUSplatOverlap',
    name: 'maximum packed scene and neighbor capacity',
    build: context =>
      buildOverlap(context, GPU_SPLAT_OVERLAP_MAXIMUM_ROWS, GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY)
  },
  {
    exportName: 'GPUSplatOverlap',
    name: 'scene row count one above the binding cap',
    build: context =>
      buildOverlap(context, GPU_SPLAT_OVERLAP_MAXIMUM_ROWS + 1, GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY)
  },
  {
    exportName: 'GPUSplatOverlap',
    name: 'neighbor capacity one above the walk cap',
    build: context => buildOverlap(context, 2, GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY + 1)
  }
];
