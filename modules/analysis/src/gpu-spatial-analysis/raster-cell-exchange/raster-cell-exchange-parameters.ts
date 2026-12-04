// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  GPU_RASTER_FRACTIONAL_COVERAGE_PARAMETER_LENGTH,
  getGPURasterFractionalCoverageParameterValues
} from '../../raster-analysis/gpu-raster-fractional-coverage';
import {validateFiniteNumber} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Float32 words in the affine packet used by both directions. */
export const GPU_RASTER_CELL_EXCHANGE_PARAMETER_LENGTH =
  GPU_RASTER_FRACTIONAL_COVERAGE_PARAMETER_LENGTH;

/**
 * Packs the raster affine into a caller-owned GPUParameterBuffer. Subtract the same projected
 * `localOrigin` from boundary vertices and cell centers before their float32 conversion.
 * The default origin is [0, 0]. Repacking can change the affine within the declared CRS.
 */
export function getGPURasterCellExchangeParameterValues(
  grid: GPURasterMetadata,
  localOrigin: readonly [number, number] = [0, 0],
  destination = new Float32Array(GPU_RASTER_CELL_EXCHANGE_PARAMETER_LENGTH)
): Float32Array {
  const id = 'getGPURasterCellExchangeParameterValues';
  validateFiniteNumber(id, 'localOrigin[0]', localOrigin[0]);
  validateFiniteNumber(id, 'localOrigin[1]', localOrigin[1]);
  const [columnX, rowX, originX, columnY, rowY, originY] = grid.affine;
  return getGPURasterFractionalCoverageParameterValues(
    {
      ...grid,
      affine: [columnX, rowX, originX - localOrigin[0], columnY, rowY, originY - localOrigin[1]]
    },
    destination
  );
}
