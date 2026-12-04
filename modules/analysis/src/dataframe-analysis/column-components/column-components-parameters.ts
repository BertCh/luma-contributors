// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getFixedPointMagnitudeUnitExponent} from '../../analysis-core/kernels/fixed-point-accumulator';

/** Bounds the dense local eigensystem and the quadratic work per row. */
export const MAXIMUM_COLUMN_COMPONENTS_COLUMN_COUNT = 16;
/** Keeps the widest input binding within 64 MiB and all GPU moment counts exact in float32. */
export const MAXIMUM_COLUMN_COMPONENTS_ROW_COUNT = 2 ** 20;
/** Bounds the number of cyclic Jacobi sweeps in one invocation. */
export const MAXIMUM_COLUMN_PCA_ITERATIONS = 32;
export const DEFAULT_COLUMN_PCA_ITERATIONS = 24;

/** Relative backward-error tolerance of the row-scaled eigenpair certificate. */
export const COLUMN_PCA_EIGEN_RESIDUAL_TOLERANCE = 4e-6;
/** Rows in each bounded tile, independent of the input size. */
export const COLUMN_COMPONENTS_TILE_ROWS = 128;
/** Partial tiles read per merge invocation. */
export const COLUMN_COMPONENTS_MERGE_FAN_IN = 16;
/** One minimum and maximum per side of the pair. */
export const COLUMN_COMPONENTS_EXTENT_WORDS = 4;
/** Count, two means and three centered scatter entries. */
export const COLUMN_COMPONENTS_MOMENT_WORDS = 6;
/** A scaled, shifted observation is bounded by one in magnitude. */
export const COLUMN_COMPONENTS_MEAN_UNIT_EXPONENT = getFixedPointMagnitudeUnitExponent(
  1,
  MAXIMUM_COLUMN_COMPONENTS_ROW_COUNT
);

export function getColumnComponentsTileCounts(rowCount: number): number[] {
  const counts = [Math.max(1, Math.ceil(rowCount / COLUMN_COMPONENTS_TILE_ROWS))];
  while (counts[counts.length - 1] > 1) {
    counts.push(Math.ceil(counts[counts.length - 1] / COLUMN_COMPONENTS_MERGE_FAN_IN));
  }
  return counts;
}
