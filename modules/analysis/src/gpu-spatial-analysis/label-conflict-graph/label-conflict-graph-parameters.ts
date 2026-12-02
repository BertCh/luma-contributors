// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateFiniteNumber} from '../../analysis-core/kernels/gpu-contributor-utils';

export const LABEL_CONFLICT_GRAPH_OPERATION = 'GPULabelConflictGraph';

/** One cell side followed by the x and y origin. */
export const GPU_LABEL_CONFLICT_GRAPH_PARAMETER_LENGTH = 3;

/** Keeps the worst-case traversal (16 visits per unordered pair) below 2^32. */
export const GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_CANDIDATE_COUNT = 16_384;
/** Bounds directed-edge sort scratch independently of the number of possible overlaps. */
export const GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_PAIRS = 1_048_576;
/** Fifteen bits per signed cell axis leave room for the unused-cell sentinel. */
export const GPU_LABEL_CONFLICT_GRAPH_CELL_COORDINATE_LIMIT = 16_384;
/** Bounds hash entries per box to 16. Larger footprints take the exact fallback. */
export const GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_CELLS_PER_AXIS = 4;
/** Keeps cell-size division away from subnormal divisors. */
export const GPU_LABEL_CONFLICT_GRAPH_MINIMUM_CELL_SIZE = 2 ** -60;
/** Bounds grid origin and cell size well inside the normal float32 range. */
export const GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_PARAMETER_MAGNITUDE = 2 ** 60;

/** Cell geometry in the same planar coordinate units as the boxes. */
export type GPULabelConflictGraphParameters = {
  cellSize: number;
  gridOrigin?: readonly [number, number];
};

/** Packs cell geometry for a float32 GPUParameterBuffer. */
export function getGPULabelConflictGraphParameterValues({
  cellSize,
  gridOrigin = [0, 0]
}: GPULabelConflictGraphParameters): Float32Array<ArrayBuffer> {
  const maximum = GPU_LABEL_CONFLICT_GRAPH_MAXIMUM_PARAMETER_MAGNITUDE;
  validateFiniteNumber(
    LABEL_CONFLICT_GRAPH_OPERATION,
    'cellSize',
    cellSize,
    GPU_LABEL_CONFLICT_GRAPH_MINIMUM_CELL_SIZE,
    maximum
  );
  validateFiniteNumber(
    LABEL_CONFLICT_GRAPH_OPERATION,
    'gridOrigin[0]',
    gridOrigin[0],
    -maximum,
    maximum
  );
  validateFiniteNumber(
    LABEL_CONFLICT_GRAPH_OPERATION,
    'gridOrigin[1]',
    gridOrigin[1],
    -maximum,
    maximum
  );
  return new Float32Array([cellSize, gridOrigin[0], gridOrigin[1]]);
}
