// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUAnalysisAwareCodecTask} from '../../../src/raster-analysis/analysis-aware-codec/index';
import {decodeBlockCodecOracle, encodeBlockCodecOracle} from '../block-codec/block-codec-oracle';
import {getFocalTaskResult, makeQuantizedFocalFixture} from './compressed-focal-reference';

export function makeCoreFocalFixture(sign = 1) {
  const {grid, source, mask} = makeQuantizedFocalFixture();
  // The upper halo holds the only usable sample in the right block. Its value is an outlier
  // relative to the 0..7 palette in the left block. The masked 999 and the nonfinite cells
  // around it stay missing.
  source[4] = 200;
  source[18] = NaN;
  const core = {column: 1, row: 1, width: 6, height: 2};
  return {grid, source: Float32Array.from(source, value => sign * value), mask, core};
}

/** Decode and evaluate the full raster first, then crop each dense CPU result by row. */
export function getCoreFocalResults(
  grid: GPURasterMetadata,
  source: Float32Array,
  mask: Uint32Array,
  {radius, statistic}: NonNullable<GPUAnalysisAwareCodecTask['compressedFocal']>,
  core?: GPUAnalysisAwareCodecTask['core']
) {
  const encoded = encodeBlockCodecOracle({...grid, values: source, validity: mask});
  const decoded = decodeBlockCodecOracle(encoded.words, grid.width, grid.height);
  const reference = getFocalTaskResult(grid, source, mask, radius, statistic);
  const result = getFocalTaskResult(grid, decoded.values, decoded.validity, radius, statistic);
  const crop = (task: typeof reference) => {
    if (!core) return task;
    const rows: typeof task.rows = [];
    for (let row = core.row; row < core.row + core.height; row++) {
      const start = row * grid.width + core.column;
      rows.push(...task.rows.slice(start, start + core.width));
    }
    return {...task, rows};
  };
  return {
    reference: crop(reference),
    result: crop(result),
    encodedByteLength: encoded.words.length * Uint32Array.BYTES_PER_ELEMENT
  };
}
