// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatDensity,
  GPU_SPLAT_DENSITY_MAXIMUM_ROWS,
  GPU_SPLAT_DENSITY_PARAMETER_LENGTH,
  GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY
} from '@luma-contributors/analysis/splat-analysis';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

function buildDensity(
  context: KernelAuditContext,
  rows: number,
  capacity: number,
  neighborCount?: number
) {
  const {graph, view} = context;
  graph.add(
    context.construct(GPUSplatDensity, {
      scene: {
        positions: view('float32x3', rows),
        scales: view('float32x3', rows),
        rotations: view('float32x4', rows),
        opacities: view('float32', rows),
        mask: view('uint32', rows)
      },
      neighbors: {
        capacity,
        counts: view('uint32', rows),
        indices: view('uint32', rows * capacity),
        squaredDistances: view('float32', rows * capacity),
        status: view('uint32', rows)
      },
      ...(neighborCount === undefined
        ? {parameters: view('float32', GPU_SPLAT_DENSITY_PARAMETER_LENGTH)}
        : {radius: 1, neighborCount}),
      output: {
        fieldDensities: view('float32', rows),
        neighborDensities: view('float32', rows),
        eligibleNeighborDensities: view('float32', rows),
        supportCounts: view('uint32', rows),
        kthDistances: view('float32', rows),
        kthDensities: view('float32', rows),
        rowStatus: view('uint32', rows),
        status: {candidateOverflow: view('uint32', 1), invalidCount: view('uint32', 1)}
      }
    })
  );
}

/** Maximum packed density shape and one rejection case above each construction cap. */
export const SPLAT_DENSITY_CASES: KernelAuditCase[] = [
  {
    exportName: 'GPUSplatDensity',
    name: 'maximum packed scene and neighbor capacity with every output',
    build: context =>
      buildDensity(context, GPU_SPLAT_DENSITY_MAXIMUM_ROWS, GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY)
  },
  {
    exportName: 'GPUSplatDensity',
    name: 'scene row count one above the binding cap',
    build: context => buildDensity(context, GPU_SPLAT_DENSITY_MAXIMUM_ROWS + 1, 1)
  },
  {
    exportName: 'GPUSplatDensity',
    name: 'neighbor capacity one above the serial walk cap',
    build: context => buildDensity(context, 1, GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY + 1)
  },
  {
    exportName: 'GPUSplatDensity',
    name: 'literal neighborCount one above the neighbor capacity',
    build: context => buildDensity(context, 1, 2, 3)
  },
  {
    exportName: 'GPUSplatDensity',
    name: 'literal neighborCount at the local neighbor capacity',
    build: context => buildDensity(context, 1, 2, 2)
  }
];
