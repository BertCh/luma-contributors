// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatShapeStatistics,
  GPU_SPLAT_SHAPE_STATISTICS_MAXIMUM_ROWS,
  GPU_SPLAT_SHAPE_STATISTICS_PARAMETER_LENGTH
} from '@luma-contributors/analysis/splat-analysis';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

function buildShapeStatistics(context: KernelAuditContext, rows: number) {
  const {graph, view} = context;
  graph.add(
    context.construct(GPUSplatShapeStatistics, {
      scene: {
        positions: view('float32x3', rows),
        scales: view('float32x3', rows),
        rotations: view('float32x4', rows),
        opacities: view('float32', rows),
        mask: view('uint32', rows)
      },
      parameters: view('float32', GPU_SPLAT_SHAPE_STATISTICS_PARAMETER_LENGTH),
      output: {
        normals: view('float32x3', rows),
        sortedScales: view('float32x3', rows),
        shapes: view('float32x3', rows),
        measures: view('float32x3', rows),
        rowStatus: view('uint32', rows),
        status: {flaggedCount: view('uint32', 1), invalidCount: view('uint32', 1)}
      }
    })
  );
}

/** Maximum-shape and above-cap cases for the splat shape statistics contributor. */
export const SPLAT_SHAPE_CASES: KernelAuditCase[] = [
  {
    exportName: 'GPUSplatShapeStatistics',
    name: 'maximum packed scene with all outputs',
    build: context => buildShapeStatistics(context, GPU_SPLAT_SHAPE_STATISTICS_MAXIMUM_ROWS)
  },
  {
    exportName: 'GPUSplatShapeStatistics',
    name: 'scene row count one above the binding cap',
    build: context => buildShapeStatistics(context, GPU_SPLAT_SHAPE_STATISTICS_MAXIMUM_ROWS + 1)
  }
];
