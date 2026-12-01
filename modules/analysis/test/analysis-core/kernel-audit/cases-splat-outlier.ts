// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatOutlierDetection,
  GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY,
  GPU_SPLAT_OUTLIER_DETECTION_MAXIMUM_ROWS,
  GPU_SPLAT_OUTLIER_DETECTION_PARAMETER_LENGTH,
  type GPUSplatOutlierDetectionSettings
} from '@luma-contributors/analysis/splat-analysis';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

const MAXIMUM_ROWS = GPU_SPLAT_OUTLIER_DETECTION_MAXIMUM_ROWS;
const MAXIMUM_CAPACITY = GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY;
const EXPORT_NAME = 'GPUSplatOutlierDetection';

function buildOutlier(
  {graph, view, construct}: KernelAuditContext,
  rows: number,
  capacity: number,
  settings?: GPUSplatOutlierDetectionSettings
) {
  graph.add(
    construct(GPUSplatOutlierDetection, {
      criteria: {
        isolated: true,
        sparse: true,
        unsupported: true,
        oversized: true,
        faint: true,
        needle: true,
        noOverlap: true
      },
      scene: {
        positions: view('float32x3', rows),
        scales: view('float32x3', rows),
        rotations: view('float32x4', rows),
        opacities: view('float32', rows),
        mask: view('uint32', rows)
      },
      neighbors: {
        capacity,
        indices: view('uint32', rows * capacity),
        squaredDistances: view('float32', rows * capacity),
        counts: view('uint32', rows),
        status: view('uint32', rows)
      },
      maximumOverlaps: view('float32', rows),
      overlapParameters: view('float32', 1),
      parameters: settings
        ? undefined
        : view('float32', GPU_SPLAT_OUTLIER_DETECTION_PARAMETER_LENGTH),
      ...settings,
      output: {
        reasons: view('uint32', rows),
        mask: view('uint32', rows),
        scores: view('float32', rows),
        rowStatus: view('uint32', rows),
        status: {
          flaggedCount: view('uint32', 1),
          invalidCount: view('uint32', 1),
          candidateOverflow: view('uint32', 1)
        }
      }
    })
  );
}

/** Maximum all-criteria shape and constructor refusals for the splat outlier contributor. */
export const SPLAT_OUTLIER_CASES: KernelAuditCase[] = [
  {
    exportName: EXPORT_NAME,
    name: 'maximum packed scene and nearest-64 lists with all inline evidence',
    build: context => buildOutlier(context, MAXIMUM_ROWS, MAXIMUM_CAPACITY)
  },
  {
    exportName: EXPORT_NAME,
    name: 'row count one above the list binding cap',
    build: context => buildOutlier(context, MAXIMUM_ROWS + 1, 1)
  },
  {
    exportName: EXPORT_NAME,
    name: 'list capacity one above nearest 64',
    build: context => buildOutlier(context, 2, MAXIMUM_CAPACITY + 1)
  },
  {
    exportName: EXPORT_NAME,
    name: 'literal neighborCount one above nearest 64',
    build: context =>
      buildOutlier(context, 2, MAXIMUM_CAPACITY, {neighborCount: MAXIMUM_CAPACITY + 1})
  },
  {
    exportName: EXPORT_NAME,
    name: 'literal radius count threshold one above the row cap',
    build: context =>
      buildOutlier(context, 2, MAXIMUM_CAPACITY, {minimumNeighbors: MAXIMUM_ROWS + 1})
  }
];
