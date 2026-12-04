// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const FORCING_SCHEDULE_ID = 'forcing-schedule';

/** Bounds the full axis validation per sample and keeps the selection scratch at most 256 KiB. */
export const GPU_FORCING_SCHEDULE_MAXIMUM_KNOT_COUNT = 65_536;
/** A packed float32/uint32 plane or stack fits the default 128 MiB storage binding. */
export const GPU_FORCING_SCHEDULE_MAXIMUM_VALUE_COUNT = 33_554_432;
export const GPU_FORCING_SCHEDULE_PARAMETER_LENGTH = 1;
/** Elapsed times and linear interval widths avoid shader-dependent subnormal flushing. */
export const FORCING_SCHEDULE_MINIMUM_POSITIVE_TIME = 2 ** -126;

export type GPUForcingScheduleSettings = {
  /** Seconds since the declared simulation origin, normally the start of the tentative step. */
  elapsedTime: number;
};

/** Packs a one-row float32 elapsed-time parameter for GPUParameterBuffer. */
export function getGPUForcingScheduleParameterValues({
  elapsedTime
}: GPUForcingScheduleSettings): Float32Array<ArrayBuffer> {
  validateFiniteNumber(FORCING_SCHEDULE_ID, 'elapsedTime', elapsedTime, 0);
  validateRequirement(
    FORCING_SCHEDULE_ID,
    elapsedTime === 0 ||
      (elapsedTime > 0 && Math.fround(elapsedTime) >= FORCING_SCHEDULE_MINIMUM_POSITIVE_TIME),
    `elapsedTime must be zero or at least ${FORCING_SCHEDULE_MINIMUM_POSITIVE_TIME} seconds in float32`
  );
  return Float32Array.of(elapsedTime);
}
