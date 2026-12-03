// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) Robert Christie
// SPDX-FileCopyrightText: Copyright (c) Rigi contributors

import type {GPURasterPixelBounds} from '@luma.gl/graph/gpu-raster';
import {
  getCoreBindingElementLimit,
  validateCapacity,
  validateRequirement
} from '../kernels/gpu-contributor-utils';

export const DIRTY_REGION_ID = 'dirty-region-invalidation';
export const DIRTY_REGION_OPERATION = 'GPUDirtyRegionInvalidation';

/** Square 8×8 tiles allow one portable 64-invocation workgroup per tile. */
export const GPU_DIRTY_REGION_TILE_SIZE = 8;
export const DIRTY_REGION_CELLS_PER_TILE = GPU_DIRTY_REGION_TILE_SIZE ** 2;
export const DIRTY_REGION_PARAMETER_WORD_COUNT = 5;
export const DIRTY_REGION_BOUNDS_WORD_COUNT = 4;

/** Each cached surface contains 32-bit cells and fits the core 128 MiB storage binding limit. */
export const MAXIMUM_DIRTY_REGION_CELL_COUNT = getCoreBindingElementLimit(4);
/** Each stage adds four command nodes and a retained full tile mask. */
export const MAXIMUM_DIRTY_REGION_STAGE_COUNT = 64;
/** The dirty bounds occupy one of the eight core storage bindings in each raster pass. */
export const MAXIMUM_DIRTY_REGION_STAGE_BINDING_COUNT = 7;

/**
 * Packs [minimum column, minimum row, exclusive maximum column, exclusive maximum row,
 * firstStage]. Equal edges represent an empty edit. Bounds are clipped on the GPU.
 * For a changed stage parameter, use the whole raster and the first stage affected.
 */
export function getGPUDirtyRegionInvalidationParameterValues(
  pixelBounds: GPURasterPixelBounds,
  firstStage: number = 0
): Uint32Array {
  validateRequirement(
    DIRTY_REGION_ID,
    Array.isArray(pixelBounds) && pixelBounds.length === DIRTY_REGION_BOUNDS_WORD_COUNT,
    'pixelBounds must contain four half-open edges'
  );
  const [minimumColumn, minimumRow, maximumColumn, maximumRow] = pixelBounds;
  for (const [name, value] of Object.entries({
    minimumColumn,
    minimumRow,
    maximumColumn,
    maximumRow
  })) {
    validateCapacity(DIRTY_REGION_ID, `pixelBounds.${name}`, value, 0);
  }
  validateRequirement(
    DIRTY_REGION_ID,
    minimumColumn <= maximumColumn && minimumRow <= maximumRow,
    'pixelBounds must have ordered half-open edges'
  );
  validateCapacity(
    DIRTY_REGION_ID,
    'firstStage',
    firstStage,
    0,
    MAXIMUM_DIRTY_REGION_STAGE_COUNT - 1
  );
  return new Uint32Array([minimumColumn, minimumRow, maximumColumn, maximumRow, firstStage]);
}
