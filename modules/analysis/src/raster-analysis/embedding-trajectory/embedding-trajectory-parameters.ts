// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Bounds the dense time axis processed independently for each pixel. */
export const MAXIMUM_RASTER_EMBEDDING_TRAJECTORY_YEAR_COUNT = 64;

/** One uint32 parameter containing the zero-based index of the base year. */
export const GPU_RASTER_EMBEDDING_TRAJECTORY_PARAMETER_LENGTH = 1;

/**
 * Packs the base year index for the given stack length.
 * @param baseYearIndex Zero-based index of the reference year in chronological input order.
 * @param yearCount Number of years in the input stack; bounds the accepted base year index.
 */
export function getGPURasterEmbeddingTrajectoryParameterValues(
  baseYearIndex: number,
  yearCount: number
): Uint32Array {
  const id = 'getGPURasterEmbeddingTrajectoryParameterValues';
  validateCapacity(id, 'yearCount', yearCount, 1, MAXIMUM_RASTER_EMBEDDING_TRAJECTORY_YEAR_COUNT);
  validateCapacity(id, 'baseYearIndex', baseYearIndex, 0, yearCount - 1);
  return Uint32Array.of(baseYearIndex);
}
