// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {getDenseFocalStatistics} from '../block-compressed-statistics/block-compressed-statistics-oracle';

export function makeQuantizedFocalFixture() {
  const grid: GPURasterMetadata = {
    width: 7,
    height: 3,
    affine: [2, 1, 10, 0, -3, 40],
    pixelInterpretation: 'area'
  };
  // The first block retains the 0..7 palette and maps 3.4 to 3 and 3.6 to 4.
  // The partial block contains two good values, a masked high value, and nonfinite cells.
  const source = Float32Array.of(
    0,
    1,
    2,
    3,
    20,
    NaN,
    Infinity,
    4,
    5,
    6,
    7,
    999,
    NaN,
    Infinity,
    3.4,
    3.6,
    0,
    7,
    22,
    NaN,
    Infinity
  );
  const mask = new Uint32Array(source.length).fill(1);
  mask[11] = 0;
  return {grid, source, mask};
}

/** Reference over a materialized raster, using the dense Chebyshev-distance oracle. */
export function getFocalTaskResult(
  grid: GPURasterMetadata,
  values: ArrayLike<number>,
  validity: ArrayLike<number>,
  radius: number,
  statistic: 'minimum' | 'maximum'
) {
  const dense = {
    grid,
    values,
    validity: Uint32Array.from(values, (value, cell) =>
      Number(validity[cell] !== 0 && Number.isFinite(value))
    ),
    blockErrors: new Float32Array(Math.ceil(grid.width / 4) * Math.ceil(grid.height / 4))
  };
  return {
    rows: getDenseFocalStatistics(dense, radius).map(row =>
      row.validity ? row[statistic] : undefined
    ),
    complete: true
  };
}
