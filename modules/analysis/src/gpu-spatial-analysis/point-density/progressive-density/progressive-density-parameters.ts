// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity} from '../../../analysis-core/kernels/gpu-contributor-utils';

/** Every integer through 2^24 is exact in the published float32 density field. */
export const MAXIMUM_PROGRESSIVE_DENSITY_TOTAL = 2 ** 24;
/** Keep the grid dimensions exact when the rectangular grid primitive converts them to float32. */
export const MAXIMUM_PROGRESSIVE_DENSITY_CELL_COUNT = 2 ** 24;
export const PROGRESSIVE_DENSITY_PARAMETER_WORD_COUNT = 3;
export const PROGRESSIVE_DENSITY_PROGRESS_WORD_COUNT = 3;

export type GPUProgressiveDensityBatchParameters = {
  /** First row of the batch in the caller's population ordering. */
  rowOffset: number;
  /** Number of rows still unseen after this batch. */
  remainingRowCount: number;
  /** Maximum contribution of any row to a cell, in density units. Use 1 for unweighted counts. */
  maximumContribution: number;
};

/** Packs the three uint32 batch parameters. The GPU also checks them against the stream state. */
export function getGPUProgressiveDensityBatchParameterValues({
  rowOffset,
  remainingRowCount,
  maximumContribution
}: GPUProgressiveDensityBatchParameters): Uint32Array {
  const id = 'progressive-density';
  for (const [name, value] of [
    ['rowOffset', rowOffset],
    ['remainingRowCount', remainingRowCount],
    ['maximumContribution', maximumContribution]
  ] as const) {
    validateCapacity(id, name, value, 0, MAXIMUM_PROGRESSIVE_DENSITY_TOTAL);
  }
  return Uint32Array.of(rowOffset, remainingRowCount, maximumContribution);
}
