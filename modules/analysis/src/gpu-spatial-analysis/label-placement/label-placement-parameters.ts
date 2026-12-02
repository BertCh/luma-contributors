// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateFiniteNumber} from '../../analysis-core/kernels/gpu-contributor-utils';

export const POINT_LABEL_PLACEMENT_OPERATION = 'GPUPointLabelPlacement';

/** The x/y grid origin, cell size, anchor gap, and refinement step, in that order. */
export const GPU_POINT_LABEL_PLACEMENT_PARAMETER_LENGTH = 5;

/** Keeps coordinate differences and grid quotients finite throughout the accepted range. */
export const MAXIMUM_COORDINATE_MAGNITUDE = 2 ** 60;
/** Keeps inverse cell sizes finite even for small map units. */
export const MINIMUM_CELL_SIZE = 2 ** -60;
/** Bounds each refinement displacement so the original spatial index remains conservative. */
export const MAXIMUM_REFINEMENT_STEP = 0.25;

/** Frame-varying values in the same units as the anchor positions. */
export type GPUPointLabelPlacementParameters = {
  /** Minimum corner of the grid. Rows outside the grid are indexed in its nearest edge cell. */
  gridOrigin?: readonly [number, number];
  /** Positive cell side, at least as large as both dimensions of every label and obstacle box. */
  cellSize: number;
  /** Separation from the anchor on each non-centered axis. Defaults to zero. */
  gap?: number;
  /**
   * One optional force-directed displacement, in fractions of a cell side per axis.
   * Defaults to zero. The largest step is one quarter of a cell side.
   */
  refinementStep?: number;
};

/** Packs the values to write to a float32 GPUParameterBuffer. */
export function getGPUPointLabelPlacementParameterValues({
  gridOrigin = [0, 0],
  cellSize,
  gap = 0,
  refinementStep = 0
}: GPUPointLabelPlacementParameters): Float32Array<ArrayBuffer> {
  const operation = POINT_LABEL_PLACEMENT_OPERATION;
  validateFiniteNumber(
    operation,
    'gridOrigin[0]',
    gridOrigin[0],
    -MAXIMUM_COORDINATE_MAGNITUDE,
    MAXIMUM_COORDINATE_MAGNITUDE
  );
  validateFiniteNumber(
    operation,
    'gridOrigin[1]',
    gridOrigin[1],
    -MAXIMUM_COORDINATE_MAGNITUDE,
    MAXIMUM_COORDINATE_MAGNITUDE
  );
  validateFiniteNumber(
    operation,
    'cellSize',
    cellSize,
    MINIMUM_CELL_SIZE,
    MAXIMUM_COORDINATE_MAGNITUDE
  );
  // validateFiniteNumber compares the encoded float32 gap with the encoded upper bound.
  validateFiniteNumber(operation, 'gap', gap, 0, Math.fround(cellSize));
  validateFiniteNumber(operation, 'refinementStep', refinementStep, 0, MAXIMUM_REFINEMENT_STEP);
  return new Float32Array([gridOrigin[0], gridOrigin[1], cellSize, gap, refinementStep]);
}
