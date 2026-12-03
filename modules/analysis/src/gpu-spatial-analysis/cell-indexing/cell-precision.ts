// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPU_CELL_INDEX_RESOLUTION_RANGES,
  type GPUCellIndexFamily
} from './cell-index-families';

/** Supported cell arithmetic requests. Double-single GPU arithmetic uses two float32 values. */
export type CellPrecision = 'float32' | 'double-single';

/** Resolve and validate before choosing a kernel, including in named and pure CPU forms. */
export function resolveCellPrecision(
  id: string,
  precision: CellPrecision | undefined
): CellPrecision {
  validateRequirement(
    id,
    precision === undefined || precision === 'float32' || precision === 'double-single',
    `precision received ${String(precision)}; use 'float32' or 'double-single'`
  );
  return precision ?? 'float32';
}

/** The fine S2 levels covered by the extended indexing route. */
const S2_EXTENDED_MINIMUM_LEVEL = 26;

/** Shared boundary guard in unit-vector component space and in normalized S2 st space. */
export const S2_POINT_INDEX_BOUNDARY_TOLERANCE = 2 ** -38;

/** The cell-measure selector with the additional restrictions of forward point indexing. */
export function resolvePointToCellPrecision(
  id: string,
  family: GPUCellIndexFamily,
  resolution: number,
  precision: CellPrecision | undefined,
  hasUnresolvedCount = false
): CellPrecision {
  const resolved = resolveCellPrecision(id, precision);
  const usesExtendedS2 = resolved === 'double-single' && family === 's2';
  validateRequirement(
    id,
    resolved === 'float32' || family === 'h3' || usesExtendedS2,
    "precision 'double-single' requires family 'h3' or 's2'; use 'float32' for this family"
  );
  if (usesExtendedS2) {
    validateCapacity(
      id,
      "resolution for S2 precision 'double-single'",
      resolution,
      S2_EXTENDED_MINIMUM_LEVEL,
      GPU_CELL_INDEX_RESOLUTION_RANGES.s2.maximum
    );
  }
  validateRequirement(
    id,
    !hasUnresolvedCount || usesExtendedS2,
    "output.status.unresolvedCount requires family 's2' with precision 'double-single'"
  );
  return resolved;
}
