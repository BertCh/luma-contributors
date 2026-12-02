// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const REPRESENTATION_ERROR_REPORT_ID = 'representation-error-report';

/** Maximum square tile side. At 64 lanes, each lane visits at most 64 cells. */
export const GPU_REPRESENTATION_ERROR_REPORT_MAXIMUM_TILE_SIZE = 64;
export const REPRESENTATION_ERROR_WORKGROUP_SIZE = 64;
/** Tile workgroups must be addressable by a uint32 linear invocation index. */
export const GPU_REPRESENTATION_ERROR_REPORT_MAXIMUM_TILE_COUNT = Math.floor(
  0xffffffff / REPRESENTATION_ERROR_WORKGROUP_SIZE
);
/** Two float32 words, in order: tolerance and data range. */
export const GPU_REPRESENTATION_ERROR_REPORT_PARAMETER_LENGTH = 2;

/** Smallest positive normal float32, where WebGPU consistently preserves nonzero magnitudes. */
export const MINIMUM_REPRESENTATION_ERROR_NORMAL = 2 ** -126;
/** Upper limit for finite settings and reported absolute errors. */
export const MAXIMUM_REPRESENTATION_ERROR_FLOAT = Math.fround(3.4028234663852886e38);

/** Per-encoding comparison settings in calibrated raster units. */
export type GPURepresentationErrorReportSettings = {
  /** Declared data range (nominal upper value minus lower value), in [2^-126, float32 max]. */
  dataRange: number;
  /** Strict exceedance threshold. Defaults to 0. Positive thresholds must be normal float32. */
  tolerance?: number;
};

/** Packs the two words for a float32 GPUParameterBuffer. Extra target capacity is untouched. */
export function getGPURepresentationErrorReportParameterValues(
  settings: GPURepresentationErrorReportSettings,
  target = new Float32Array(GPU_REPRESENTATION_ERROR_REPORT_PARAMETER_LENGTH)
): Float32Array {
  const id = REPRESENTATION_ERROR_REPORT_ID;
  const {dataRange, tolerance = 0} = settings;
  validateRequirement(
    id,
    target.length >= GPU_REPRESENTATION_ERROR_REPORT_PARAMETER_LENGTH,
    `target must hold at least ${GPU_REPRESENTATION_ERROR_REPORT_PARAMETER_LENGTH} float32 words`
  );
  validateFiniteNumber(id, 'tolerance', tolerance, 0, MAXIMUM_REPRESENTATION_ERROR_FLOAT);
  const encodedTolerance = Math.fround(tolerance);
  validateRequirement(
    id,
    encodedTolerance === 0 || encodedTolerance >= MINIMUM_REPRESENTATION_ERROR_NORMAL,
    `tolerance must encode as zero or a normal float32 at least ${MINIMUM_REPRESENTATION_ERROR_NORMAL}`
  );
  validateFiniteNumber(
    id,
    'dataRange',
    dataRange,
    MINIMUM_REPRESENTATION_ERROR_NORMAL,
    MAXIMUM_REPRESENTATION_ERROR_FLOAT
  );
  target[0] = tolerance;
  target[1] = dataRange;
  return target;
}

/** Validates tile topology after grid validation. @internal */
export function getRepresentationErrorTileLayout(
  id: string,
  width: number,
  height: number,
  tileSize: number
) {
  validateCapacity(id, 'tileSize', tileSize, 1, GPU_REPRESENTATION_ERROR_REPORT_MAXIMUM_TILE_SIZE);
  const tileColumnCount = Math.ceil(width / tileSize);
  const tileRowCount = Math.ceil(height / tileSize);
  const tileCount = tileColumnCount * tileRowCount;
  validateMaximumCount(
    id,
    'tileCount',
    tileCount,
    GPU_REPRESENTATION_ERROR_REPORT_MAXIMUM_TILE_COUNT,
    'GPU_REPRESENTATION_ERROR_REPORT_MAXIMUM_TILE_COUNT'
  );
  return {tileColumnCount, tileRowCount, tileCount};
}
