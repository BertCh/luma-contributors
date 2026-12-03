// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

// The host-side ownership sweep stores at most two row endpoints per tile. This also bounds
// tile-specific packing and publication dispatches.
export const MAXIMUM_SEAM_TILE_COUNT = 256;

// Each round records four graph commands.
export const MAXIMUM_SEAM_ITERATIONS = 1024;
export const DEFAULT_SEAM_ITERATIONS = 32;
export const SEAM_SOLVER_WORKGROUP_SIZE = 256;

/** Missing or excluded cells in either input labels or reconciled labels. */
export const GPU_TILE_SEAM_NO_LABEL = 0xffffffff;

// GPUSort accepts at most 2^31 rows. Each candidate pair requires two uint32-addressed words.
export const MAXIMUM_SEAM_CELL_COUNT = 0x80000000;
export const MAXIMUM_SEAM_PAIR_COUNT = 0x80000000;

/** Packed uint32 parameter length for one tile. */
export const GPU_TILE_SEAM_PARAMETER_LENGTH = 3;
export const TILE_SEAM_LABEL_NODATA = 1;
export const TILE_SEAM_CLASS_NODATA = 2;

export type GPUTileSeamReconciliationParameters = {
  classFormat: 'uint32' | 'sint32';
  labelNoDataValue?: number;
  classNoDataValue?: number;
};

/** Packs [flags, label nodata, native class nodata bits] for one tile. */
export function getGPUTileSeamReconciliationParameterValues(
  parameters: GPUTileSeamReconciliationParameters
): Uint32Array {
  const {classFormat, labelNoDataValue, classNoDataValue} = parameters;
  const id = 'getGPUTileSeamReconciliationParameterValues';
  const signed = classFormat === 'sint32';
  validateRequirement(
    id,
    signed || classFormat === 'uint32',
    'classFormat must be uint32 or sint32'
  );
  if (labelNoDataValue !== undefined) {
    validateCapacity(id, 'labelNoDataValue', labelNoDataValue, 0, GPU_TILE_SEAM_NO_LABEL);
  }
  if (classNoDataValue !== undefined) {
    validateCapacity(
      id,
      'classNoDataValue',
      classNoDataValue,
      signed ? -0x80000000 : 0,
      signed ? 0x7fffffff : GPU_TILE_SEAM_NO_LABEL
    );
  }
  const flags =
    (labelNoDataValue === undefined ? 0 : TILE_SEAM_LABEL_NODATA) |
    (classNoDataValue === undefined ? 0 : TILE_SEAM_CLASS_NODATA);
  return Uint32Array.of(flags, labelNoDataValue ?? 0, classNoDataValue ?? 0);
}

// Three stable radix sorts, each with at most eight digit passes and hierarchical scans.
const SEAM_SORT_NODE_ALLOWANCE = 3 * 256;

export function getSeamFlattenPassCount(cellCount: number): number {
  // Even pass count writes the final roots to the original allocation. Each pass doubles reach.
  return 2 * Math.ceil(Math.log2(cellCount) / 2);
}

export function getSeamCommandNodeEstimate(
  cellCount: number,
  tileCount: number,
  certificateCount: number,
  seamCount: number,
  maximumIterations: number
): number {
  // Five fixed nodes cover identity, anchors, control, minimum initialization and status.
  // Tiles pack, offer minima and relabel. The optional solver initializes the forest once.
  return (
    5 +
    3 * tileCount +
    certificateCount +
    seamCount +
    (seamCount > 0 ? 1 + 4 * maximumIterations + getSeamFlattenPassCount(cellCount) : 0) +
    SEAM_SORT_NODE_ALLOWANCE
  );
}
