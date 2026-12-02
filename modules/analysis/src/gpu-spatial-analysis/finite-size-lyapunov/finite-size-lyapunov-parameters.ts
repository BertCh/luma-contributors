// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_CORE_MAX_STORAGE_BUFFER_BINDING_SIZE,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  type FlowRasterPlacement,
  resolveFlowLocalOrigin,
  resolveFlowRasterPlacement
} from '../../raster-analysis/flow-texture/flow-raster-placement';

export const FINITE_SIZE_LYAPUNOV_OPERATION = 'GPUFiniteSizeLyapunovExponent';

/** Largest axis of the packed velocity grid. */
export const GPU_FINITE_SIZE_LYAPUNOV_MAXIMUM_FIELD_AXIS = 65535;

/** At most one default WebGPU storage binding (128 MiB) of float32x2 rows per input. */
export const GPU_FINITE_SIZE_LYAPUNOV_MAXIMUM_ROWS =
  GPU_CORE_MAX_STORAGE_BUFFER_BINDING_SIZE / (2 * Float32Array.BYTES_PER_ELEMENT);

/** Caps the number of midpoint integration steps performed by a single invocation. */
export const GPU_FINITE_SIZE_LYAPUNOV_MAXIMUM_STEPS = 2048;

/** Number of float32 words in the parameter view. */
export const GPU_FINITE_SIZE_LYAPUNOV_PARAMETER_LENGTH = 8;

/** Bounds interval search work and stack storage for one accepted midpoint step. */
export const FINITE_SIZE_LYAPUNOV_MAXIMUM_EVENT_INTERVALS = 256;
export const FINITE_SIZE_LYAPUNOV_MAXIMUM_EVENT_DEPTH = 64;

/** Absolute bracket width as a fraction of total elapsed time at the detected passage. */
export const FINITE_SIZE_LYAPUNOV_RELATIVE_TIME_TOLERANCE = 2 ** -17;

/** Bounds attempts to split a nominal step when a midpoint prediction cannot be sampled. */
export const FINITE_SIZE_LYAPUNOV_MAXIMUM_INTERVAL_TRIALS = 32;

/** A wider footprint is subdivided before scanning, keeping each raster scan bounded. */
export const FINITE_SIZE_LYAPUNOV_MAXIMUM_FOOTPRINT_AXIS = 8;

/** Float32 subnormals may be flushed to zero in the shader. */
export const FINITE_SIZE_LYAPUNOV_MINIMUM_NORMAL = 2 ** -126;

/** Mutually exclusive per-seed terminal status flags. */
export const GPU_FINITE_SIZE_LYAPUNOV_STATUS = Object.freeze({
  reached: 1,
  timeLimitReached: 2,
  leftDomain: 4,
  invalidParameters: 8,
  numericalFailure: 16
} as const);

/** Parameters for one submission of the finite-size Lyapunov exponent. */
export type GPUFiniteSizeLyapunovExponentSettings = {
  /** Signed, axis-aligned raster placement. Each sample sits at origin + (index + 0.5) * cellSize. */
  fieldPlacement: FlowRasterPlacement;
  /** Subtract this planar origin in float64 from both field placement and seeds before packing. */
  localOrigin?: readonly [number, number];
  /** Initial distance from the seed to each of its four cardinal neighbours, in planar units. */
  initialSeparation: number;
  /** Target distance divided by initial distance. Must remain greater than 1 in float32. */
  separationRatio: number;
  /** Nonnegative elapsed time after release in the field's time units. */
  timeBudget: number;
  /** Elapsed time of velocitiesEnd. Required and positive when that snapshot is bound. */
  snapshotDuration?: number;
};

/**
 * Packs the caller's float32 parameter buffer. Layout: raster origin and signed cell size (four
 * words), initial separation, separation ratio, time budget, snapshot duration.
 */
export function getGPUFiniteSizeLyapunovExponentParameterValues(
  settings: GPUFiniteSizeLyapunovExponentSettings,
  target: Float32Array = new Float32Array(GPU_FINITE_SIZE_LYAPUNOV_PARAMETER_LENGTH)
): Float32Array {
  const id = FINITE_SIZE_LYAPUNOV_OPERATION;
  validateRequirement(
    id,
    target.length >= GPU_FINITE_SIZE_LYAPUNOV_PARAMETER_LENGTH,
    `parameter target must contain at least ${GPU_FINITE_SIZE_LYAPUNOV_PARAMETER_LENGTH} float32 elements`
  );
  const [originX, originY, cellWidth, cellHeight] = resolveFlowRasterPlacement(
    id,
    settings,
    'fieldPlacement'
  );
  const [localOriginX, localOriginY] = resolveFlowLocalOrigin(id, settings.localOrigin);
  validateFiniteNumber(id, 'fieldPlacement origin[0] - localOrigin[0]', originX - localOriginX);
  validateFiniteNumber(id, 'fieldPlacement origin[1] - localOrigin[1]', originY - localOriginY);
  for (const [axis, value] of [cellWidth, cellHeight].entries()) {
    const cellSize = Math.fround(value);
    validateRequirement(
      id,
      Number.isFinite(cellSize) && Math.abs(cellSize) >= FINITE_SIZE_LYAPUNOV_MINIMUM_NORMAL,
      `fieldPlacement cellSize[${axis}] must be signed normal float32`
    );
  }
  const initialSeparation = Math.fround(settings.initialSeparation);
  const separationRatio = Math.fround(settings.separationRatio);
  const targetSeparation = Math.fround(initialSeparation * separationRatio);
  validateRequirement(
    id,
    Number.isFinite(initialSeparation) && initialSeparation >= FINITE_SIZE_LYAPUNOV_MINIMUM_NORMAL,
    'initialSeparation must be positive normal float32'
  );
  validateRequirement(
    id,
    Number.isFinite(separationRatio) && separationRatio > 1,
    'separationRatio must be finite and greater than 1 in float32'
  );
  validateRequirement(
    id,
    Number.isFinite(targetSeparation) && targetSeparation > initialSeparation,
    'separationRatio * initialSeparation must be finite and greater than initialSeparation in float32'
  );
  const timeBudget = Math.fround(settings.timeBudget);
  validateRequirement(
    id,
    Number.isFinite(timeBudget) &&
      (settings.timeBudget === 0 || timeBudget >= FINITE_SIZE_LYAPUNOV_MINIMUM_NORMAL),
    'timeBudget must be zero or positive normal float32'
  );
  const snapshotDuration = Math.fround(settings.snapshotDuration ?? 0);
  validateRequirement(
    id,
    settings.snapshotDuration === undefined ||
      (Number.isFinite(snapshotDuration) &&
        snapshotDuration >= FINITE_SIZE_LYAPUNOV_MINIMUM_NORMAL),
    'snapshotDuration must be positive normal float32 when supplied'
  );
  target.set([
    originX - localOriginX,
    originY - localOriginY,
    cellWidth,
    cellHeight,
    initialSeparation,
    separationRatio,
    timeBudget,
    snapshotDuration
  ]);
  return target;
}
