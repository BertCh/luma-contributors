// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY,
  GPU_SPLAT_OUTLIER_DETECTION_MAXIMUM_ROWS
} from '@luma-contributors/analysis/splat-analysis';
import type {KernelAuditRejection} from './kernel-audit-rejection-type';

const IDENTIFIER = 'gpu-splat-outlier-detection';
const MAXIMUM_ROWS = GPU_SPLAT_OUTLIER_DETECTION_MAXIMUM_ROWS;
const MAXIMUM_CAPACITY = GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY;

function makeRejection(
  name: string,
  path: string,
  minimum: number,
  maximum: number,
  source: string,
  rejects: RegExp,
  kind: KernelAuditRejection['kind']
): KernelAuditRejection {
  return {
    exportName: 'GPUSplatOutlierDetection',
    name,
    phase: 'construction',
    kind,
    limit: maximum,
    rejects,
    validation: {
      id: IDENTIFIER,
      contributor: IDENTIFIER,
      path,
      code: 'INTEGER_RANGE',
      received: maximum + 1,
      expected: {minimum, maximum, source}
    }
  };
}

/** Expected construction refusals for the outlier list, row and parameter caps. */
export const SPLAT_OUTLIER_REJECTIONS: readonly KernelAuditRejection[] = [
  makeRejection(
    'row count one above the list binding cap',
    'scene.positions.length',
    0,
    MAXIMUM_ROWS,
    'GPU_SPLAT_OUTLIER_DETECTION_MAXIMUM_ROWS',
    /^Error: gpu-splat-outlier-detection scene\.positions\.length must be an integer in \[0, 524288\]$/,
    'binding'
  ),
  makeRejection(
    'list capacity one above nearest 64',
    'neighbors.capacity',
    1,
    MAXIMUM_CAPACITY,
    'GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY',
    /^Error: gpu-splat-outlier-detection neighbors\.capacity must be an integer in \[1, 64\]$/,
    'dispatch'
  ),
  makeRejection(
    'literal neighborCount one above nearest 64',
    'neighborCount',
    1,
    MAXIMUM_CAPACITY,
    'GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY',
    /^Error: gpu-splat-outlier-detection neighborCount must be an integer in \[1, 64\]$/,
    'dispatch'
  ),
  makeRejection(
    'literal radius count threshold one above the row cap',
    'minimumNeighbors',
    0,
    MAXIMUM_ROWS,
    'GPU_SPLAT_OUTLIER_DETECTION_MAXIMUM_ROWS',
    /^Error: gpu-splat-outlier-detection minimumNeighbors must be an integer in \[0, 524288\]$/,
    'binding'
  )
];
