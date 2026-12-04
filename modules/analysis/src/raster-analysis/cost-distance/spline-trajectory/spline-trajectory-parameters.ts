// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  resolveGPURasterContext,
  type GPURasterContextOptions
} from '../../../analysis-core/contracts/raster-grid';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {validateParameterTarget} from '../../raster-band-utils';

const ID = 'spline-trajectory-fit';

/** Float32 words in a replay parameter buffer. */
export const GPU_SPLINE_TRAJECTORY_PARAMETER_LENGTH = 8;

/** Limits the exact stencil and sampled checks to at most 465 rows per fit. */
export const GPU_SPLINE_TRAJECTORY_MAXIMUM_CONTROL_COUNT = 32;
export const GPU_SPLINE_TRAJECTORY_MAXIMUM_SAMPLES_PER_SPAN = 16;

/** Caps the unrolled iteration graph at three commands per round. */
export const GPU_SPLINE_TRAJECTORY_MAXIMUM_ITERATIONS = 128;

/** Keeps the clearance band at or below 16 MiB and cell indices exactly representable. */
const MAXIMUM_CELL_COUNT = 2 ** 22;

/** Keeps finite-coordinate products and the worst spline/clearance gradient within float32. */
export const SPLINE_MAXIMUM_MAGNITUDE = 65536;
export const SPLINE_MINIMUM_CELL_SIZE = 0.00390625;
export const SPLINE_MINIMUM_STEP = 0.00000095367431640625;
export const SPLINE_MAXIMUM_STEP = 16;
export const SPLINE_MAXIMUM_SMOOTHNESS_WEIGHT = 4096;

export type GPUSplineTrajectoryFitSettings = Omit<GPURasterContextOptions, 'grid'> & {
  /** Positive required clearance, in the grid's native linear units. */
  minimumClearance: number;
  /** Weight on squared acceleration in knot-span parameter units. Defaults to 0.1. */
  smoothnessWeight?: number;
  /** Fixed projected-gradient step size. Defaults to 0.125. */
  stepSize?: number;
  /** Maximum movement of any control for convergence, in native units. Defaults to 1e-4. */
  tolerance?: number;
};

/** Packs the two cell-center bounds independently in the local planar frame. @internal */
export function getSplineTrajectoryGrid(
  id: string,
  grid: GPURasterContextOptions['grid'],
  options: Omit<GPURasterContextOptions, 'grid'>
): Float32Array {
  validateRequirement(
    id,
    Array.isArray(grid?.affine),
    'grid.affine must contain six finite values'
  );
  const {localOrigin, cellCount} = resolveGPURasterContext(id, {
    grid,
    cellSizeMode: options.cellSizeMode,
    localOrigin: options.localOrigin
  });
  validateRequirement(
    id,
    (options.cellSizeMode ?? 'uniform') === 'uniform',
    'cellSizeMode must be uniform'
  );
  validateCapacity(id, 'grid.width', grid.width, 2, MAXIMUM_CELL_COUNT / 2);
  validateCapacity(id, 'grid.height', grid.height, 2, MAXIMUM_CELL_COUNT / 2);
  validateCapacity(id, 'grid cells', cellCount, 4, MAXIMUM_CELL_COUNT);
  validateRequirement(
    id,
    grid.affine[1] === 0 && grid.affine[3] === 0,
    'grid.affine must be axis-aligned'
  );
  const [columnStep, , originX, , rowStep, originY] = grid.affine;
  const shift = grid.pixelInterpretation === 'area' ? 0.5 : 0;
  const firstX = Math.fround(originX - localOrigin[0] + shift * columnStep);
  const firstY = Math.fround(originY - localOrigin[1] + shift * rowStep);
  const lastX = Math.fround(originX - localOrigin[0] + (grid.width - 1 + shift) * columnStep);
  const lastY = Math.fround(originY - localOrigin[1] + (grid.height - 1 + shift) * rowStep);
  for (const [axis, first, last, count] of [
    ['column', firstX, lastX, grid.width],
    ['row', firstY, lastY, grid.height]
  ] as const) {
    const maximumCoordinate = Math.max(Math.abs(first), Math.abs(last));
    validateFiniteNumber(
      id,
      `grid.affine ${axis} center magnitude relative to localOrigin`,
      maximumCoordinate,
      0,
      SPLINE_MAXIMUM_MAGNITUDE
    );
    const step = Math.fround(Math.fround(last - first) / (count - 1));
    validateFiniteNumber(
      id,
      `grid.affine ${axis} cell size`,
      Math.abs(step),
      Math.max(SPLINE_MINIMUM_CELL_SIZE, maximumCoordinate * SPLINE_MINIMUM_STEP),
      SPLINE_MAXIMUM_MAGNITUDE
    );
  }
  return Float32Array.of(firstX, firstY, lastX, lastY);
}

/**
 * Packs `[firstCenterX, firstCenterY, lastCenterX, lastCenterY, minimumClearance,
 * smoothnessWeight, stepSize, tolerance]`. The shader recovers signed cell steps from the
 * packed bounds and grid dimensions. Repack to change affine placement or settings.
 */
export function getGPUSplineTrajectoryFitParameterValues(
  settings: GPUSplineTrajectoryFitSettings,
  grid: GPURasterContextOptions['grid'],
  destination: Float32Array = new Float32Array(GPU_SPLINE_TRAJECTORY_PARAMETER_LENGTH)
): Float32Array {
  validateParameterTarget(ID, destination, GPU_SPLINE_TRAJECTORY_PARAMETER_LENGTH);
  const {minimumClearance, smoothnessWeight = 0.1, stepSize = 0.125, tolerance = 1e-4} = settings;
  validateFiniteNumber(
    ID,
    'minimumClearance',
    minimumClearance,
    SPLINE_MINIMUM_STEP,
    SPLINE_MAXIMUM_MAGNITUDE
  );
  validateFiniteNumber(
    ID,
    'smoothnessWeight',
    smoothnessWeight,
    0,
    SPLINE_MAXIMUM_SMOOTHNESS_WEIGHT
  );
  validateFiniteNumber(ID, 'stepSize', stepSize, SPLINE_MINIMUM_STEP, SPLINE_MAXIMUM_STEP);
  validateFiniteNumber(ID, 'tolerance', tolerance, 0, SPLINE_MAXIMUM_MAGNITUDE);
  destination.set(getSplineTrajectoryGrid(ID, grid, settings));
  destination.set([minimumClearance, smoothnessWeight, stepSize, tolerance], 4);
  return destination;
}
