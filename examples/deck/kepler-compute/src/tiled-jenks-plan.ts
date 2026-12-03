// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity} from '@luma-contributors/analysis/analysis-core';
import {
  GPUClassBreaks,
  getGPUClassBreaksParameterLength,
  type GPUClassBreaksProps
} from '@luma-contributors/analysis/dataframe-analysis';

export const TILED_JENKS_ID = 'tiled-jenks';
// GPUClassBreaks tiled storage bounds interval summaries, split tiles and backpointers.
const MAXIMUM_ROW_COUNT = 16_384;
const MAXIMUM_CLASS_COUNT = 128;
export const TILED_JENKS_OPTIONS = {
  methods: ['natural-breaks'],
  naturalBreaksMode: 'exact',
  naturalBreaksExactStorage: 'divide-and-conquer'
} as const satisfies Pick<
  GPUClassBreaksProps,
  'methods' | 'naturalBreaksMode' | 'naturalBreaksExactStorage'
>;

/** Reserve graph buffers before worker creation, counting logical capacity before reuse. */
export function getTiledJenksGPUByteLength(rowCount: number, classCount: number): number {
  validateCapacity(TILED_JENKS_ID, 'classCount', classCount, 1, MAXIMUM_CLASS_COUNT);
  validateCapacity(TILED_JENKS_ID, 'values.length', rowCount, 0, MAXIMUM_ROW_COUNT);
  if (rowCount === 0) return 0;
  const plan = GPUClassBreaks.getExecutionPlan({
    ...TILED_JENKS_OPTIONS,
    maximumClassCount: classCount,
    rowCount
  });
  const scratchWords = Object.values(plan.scratchWordCounts).reduce((sum, words) => sum + words, 0);
  // The planner counts one sort row view. Add three more views and two radix ping-pong views.
  // Each of eight radix passes uses 16 buckets per 256 rows, with histogram and offsets and
  // up to two histogram-sized scan allowances. The run-rank scan needs at most two row views.
  const sortAndScanWords = 7 * rowCount + 8 * 4 * 16 * Math.ceil(rowCount / 256);
  const inputOutputWords = rowCount + getGPUClassBreaksParameterLength(classCount) + classCount + 2;
  // Readback staging for the count and interior edges, including an alignment prefix.
  const readbackWords = classCount + 1;
  return (scratchWords + sortAndScanWords + inputOutputWords + readbackWords) * 4;
}
