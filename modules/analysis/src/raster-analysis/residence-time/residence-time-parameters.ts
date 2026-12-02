// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateCapacity,
  validateFiniteNumber,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Number of float32 rows in the replayable timing record. */
export const GPU_RESIDENCE_TIME_PARAMETER_LENGTH = 5;

/** Bounds the serial RK4 work of one particle. */
export const GPU_RESIDENCE_TIME_MAXIMUM_ITERATIONS = 2048;

/** Bounds the positive-duration cell visits of a single RK4 advance. */
export const GPU_RESIDENCE_TIME_MAXIMUM_CELL_VISITS_PER_ITERATION = 128;

/** Bounds each integer cell axis within the row-major indexing layout. */
export const GPU_RESIDENCE_TIME_MAXIMUM_GRID_AXIS = 65535;

/** Keeps four-word per-cell scratch addressing within uint32. */
export const GPU_RESIDENCE_TIME_MAXIMUM_CELL_COUNT = 0x3fffffff;

/** Missing source-region ID. Zero is a valid ID. */
export const GPU_RESIDENCE_TIME_NO_REGION = 0xffffffff;

const OPERATION = 'GPUResidenceTime';
const MINIMUM_NORMAL_FLOAT32 = 2 ** -126;

/** Values to pack for a caller-owned float32 GPUParameterBuffer. */
export type GPUResidenceTimeSettings = {
  /** Largest step duration, in the temporal context's units. Negative integrates backward. */
  timeStep: number;
  /** Nonnegative duration to observe. The last step may be shortened to reach it. */
  timeHorizon: number;
  /** Release instant in temporal context units, default 0. */
  startTime?: number;
  /** Increasing slice times. When omitted, the stored offsets are [0, 1] relative to release. */
  sliceTimes?: readonly [number, number];
};

/** Validates the grid and returns its pixel-from-world linear transform. @internal */
export function getResidenceTimeInverseAffine(
  id: string,
  grid: GPURasterMetadata
): readonly [number, number, number, number] {
  validateCapacity(id, 'grid.width', grid.width, 1, GPU_RESIDENCE_TIME_MAXIMUM_GRID_AXIS);
  validateCapacity(id, 'grid.height', grid.height, 1, GPU_RESIDENCE_TIME_MAXIMUM_GRID_AXIS);
  validateMaximumCount(
    id,
    'grid cell count',
    grid.width * grid.height,
    GPU_RESIDENCE_TIME_MAXIMUM_CELL_COUNT
  );
  validateRequirement(
    id,
    grid.pixelInterpretation === 'area',
    "grid.pixelInterpretation must be 'area'"
  );
  const {affine} = grid;
  validateRequirement(
    id,
    affine.length === 6 && affine.every(Number.isFinite),
    'grid.affine must contain six finite values'
  );
  const [columnX, rowX, , columnY, rowY] = affine;
  const determinant = columnX * rowY - rowX * columnY;
  validateRequirement(
    id,
    Number.isFinite(determinant) && determinant !== 0,
    'grid.affine must have a finite nonzero determinant'
  );
  const inverse = [
    Math.fround(rowY / determinant),
    Math.fround(-rowX / determinant),
    Math.fround(-columnY / determinant),
    Math.fround(columnX / determinant)
  ] as const;
  validateRequirement(
    id,
    inverse.every(
      value => Number.isFinite(value) && (value === 0 || Math.abs(value) >= MINIMUM_NORMAL_FLOAT32)
    ) && inverse[0] * inverse[3] !== inverse[1] * inverse[2],
    'grid.affine inverse must be nonsingular with normal finite float32 coefficients or zeros'
  );
  return inverse;
}

/**
 * Packs [timeStep, timeHorizon, firstSliceOffset, lastSliceOffset, nominalStepCount]. Subtracts
 * the release instant from the slice times and computes the nominal count before float32 rounding.
 *
 * @param settings Time window and signed step.
 * @param target Optional float32 destination with at least five rows.
 */
export function getGPUResidenceTimeParameterValues(
  settings: GPUResidenceTimeSettings,
  target: Float32Array = new Float32Array(GPU_RESIDENCE_TIME_PARAMETER_LENGTH)
): Float32Array {
  const {timeStep, timeHorizon, startTime = 0, sliceTimes} = settings;
  validateRequirement(
    OPERATION,
    target.length >= GPU_RESIDENCE_TIME_PARAMETER_LENGTH,
    `target must contain at least ${GPU_RESIDENCE_TIME_PARAMETER_LENGTH} float32 rows`
  );
  validateFiniteNumber(OPERATION, 'timeStep', timeStep);
  validateRequirement(
    OPERATION,
    Math.abs(Math.fround(timeStep)) >= MINIMUM_NORMAL_FLOAT32,
    'timeStep magnitude must be a positive normal float32 value'
  );
  validateFiniteNumber(OPERATION, 'timeHorizon', timeHorizon);
  validateRequirement(
    OPERATION,
    timeHorizon === 0 || Math.fround(timeHorizon) >= MINIMUM_NORMAL_FLOAT32,
    'timeHorizon must be zero or a positive normal float32 value'
  );
  validateRequirement(OPERATION, Number.isFinite(startTime), 'startTime must be finite');
  const firstSliceOffset = sliceTimes ? Math.fround(sliceTimes[0] - startTime) : 0;
  const lastSliceOffset = sliceTimes ? Math.fround(sliceTimes[1] - startTime) : 1;
  const sliceSpan = Math.fround(lastSliceOffset - firstSliceOffset);
  validateRequirement(
    OPERATION,
    sliceSpan >= MINIMUM_NORMAL_FLOAT32 && Number.isFinite(sliceSpan),
    'sliceTimes must have a positive normal finite float32 span after rebasing at startTime'
  );
  const stepRatio = timeHorizon / Math.abs(timeStep);
  const nearest = Math.round(stepRatio);
  const nominalStepCount = Math.min(
    GPU_RESIDENCE_TIME_MAXIMUM_ITERATIONS + 1,
    // Account for binary64 roundoff in decimal spans such as 0.07 / 0.01.
    nearest > 0 && Math.abs(stepRatio - nearest) <= 4 * Number.EPSILON * stepRatio
      ? nearest
      : Math.ceil(stepRatio)
  );
  target.set([timeStep, timeHorizon, firstSliceOffset, lastSliceOffset, nominalStepCount]);
  return target;
}
