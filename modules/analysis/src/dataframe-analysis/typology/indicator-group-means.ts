// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Describe one class from the original indicator rows and matched row-major standardized values. */
export function getIndicatorGroupMeans(
  indicators: readonly (readonly number[])[],
  standardized: Float32Array,
  rows: readonly number[]
): {mean: number[]; standardizedMean: number[]} {
  const id = 'getIndicatorGroupMeans';
  validateCapacity(id, 'rows.length', rows.length, 1, indicators.length);
  const columnCount = indicators[0].length;
  validateCapacity(
    id,
    'standardized.length',
    standardized.length,
    indicators.length * columnCount,
    indicators.length * columnCount
  );
  for (const row of rows) {
    validateCapacity(id, 'group row', row, 0, indicators.length - 1);
    validateRequirement(
      id,
      indicators[row].length === columnCount,
      'indicator rows must have equal width'
    );
  }
  const mean = Array.from({length: columnCount}, (_, column) => {
    const origin = indicators[rows[0]][column];
    // Center before summing so a large common offset does not overflow a finite mean.
    return (
      origin + rows.reduce((sum, row) => sum + (indicators[row][column] - origin) / rows.length, 0)
    );
  });
  const standardizedMean = Array.from(
    {length: columnCount},
    (_, column) =>
      rows.reduce((sum, row) => sum + standardized[row * columnCount + column], 0) / rows.length
  );
  return {mean, standardizedMean};
}
