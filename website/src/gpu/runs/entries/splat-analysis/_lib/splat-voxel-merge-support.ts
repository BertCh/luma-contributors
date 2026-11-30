// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUSplatVoxelGrid} from '@luma-contributors/analysis/splat-analysis';
import type {RunBuffer, RunBuilder} from '../../../define-run';
import {allocateSplatStatus} from './graph';
import type {SplatSceneData} from './scene';

const STATUS_NAMES = [
  'count',
  'requiredCount',
  'overflow',
  'candidateOverflow',
  'invalidCount',
  'approximation'
] as const;

export type SplatFitStatus = Record<(typeof STATUS_NAMES)[number], RunBuffer<'uint32'>>;

// At up to 72 m per voxel, even placing all 2,507 non-terrain rows together would leave
// space for the at most 8 × 8 terrain rows in that voxel.
export const MAXIMUM_ROWS_PER_FIT = 3072;

/** Fix dimensions at the smallest selectable cell size so the entire scene stays in bounds. */
export function getSplatFitGrid(
  data: SplatSceneData,
  cellSize: number,
  minimumCellSize: number
): GPUSplatVoxelGrid {
  // On a narrow canvas the huts and farthest forest centres can lie outside the terrain grid.
  const halfEast = Math.max(data.extent.halfEast, 400);
  const {halfNorth, bottom, top} = data.extent;
  const padding = 16;
  return {
    origin: [-halfEast - padding, -halfNorth - padding, bottom - padding],
    cellSize,
    dimensions: [
      Math.ceil((2 * halfEast + 2 * padding) / minimumCellSize),
      Math.ceil((2 * halfNorth + 2 * padding) / minimumCellSize),
      Math.ceil((top - bottom + 2 * padding) / minimumCellSize)
    ]
  };
}

/** Both fits return at most one row per input, including any individually copied rows. */
export function allocateSplatFitOutput(builder: RunBuilder, id: string, capacity: number) {
  const positions = builder.allocate(`${id}-positions`, 'float32x3', capacity);
  const scales = builder.allocate(`${id}-scales`, 'float32x3', capacity);
  const rotations = builder.allocate(`${id}-rotations`, 'float32x4', capacity);
  const opacities = builder.allocate(`${id}-opacities`, 'float32', capacity);
  const colors = builder.allocate(`${id}-colors`, 'float32x4', capacity);
  const semanticIds = builder.allocate(`${id}-semantic-ids`, 'uint32', capacity);
  const mask = builder.allocate(`${id}-mask`, 'uint32', capacity);
  const sourceCounts = builder.allocate(`${id}-source-counts`, 'uint32', capacity);
  const rowStatus = builder.allocate(`${id}-row-status`, 'uint32', capacity);
  const status = allocateSplatStatus(builder, id, STATUS_NAMES);
  return {
    positions,
    scales,
    sourceCounts,
    semanticIds,
    mask,
    status: status.buffers,
    views: {
      positions: positions.view,
      scales: scales.view,
      rotations: rotations.view,
      opacities: opacities.view,
      colors: colors.view,
      semanticIds: semanticIds.view,
      mask: mask.view,
      sourceCounts: sourceCounts.view,
      rowStatus: rowStatus.view,
      status: status.views
    }
  };
}

export function getSplatFitReadout(
  status: SplatFitStatus,
  peek: (buffer: RunBuffer<'uint32'>) => ArrayLike<number> | null
) {
  const count = peek(status.count)?.[0];
  const loss = peek(status.overflow)?.[0];
  const candidateLoss = peek(status.candidateOverflow)?.[0];
  const invalid = peek(status.invalidCount)?.[0];
  const approximation = peek(status.approximation)?.[0];
  const flags = [
    loss ? 'overflow' : '',
    candidateLoss ? 'candidate loss' : '',
    invalid ? `${invalid} invalid` : '',
    approximation ? 'approx.' : ''
  ].filter(Boolean);
  return {
    count: count?.toLocaleString('en-US') ?? '…',
    diagnostic: flags.length ? ` (${flags.join(', ')})` : ''
  };
}
