// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {fp64ify} from '@luma.gl/shaders';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Number of float32 elements in a time-window parameter buffer. */
export const GPU_TIME_WINDOW_FILTER_PARAMETER_LENGTH = 8;

/** Subnormal fade durations may compare equal to zero on a WebGPU device. */
const MINIMUM_POSITIVE_FADE_DURATION = 2 ** -126;

/**
 * CPU description of one per-frame time window, the settings of {@link GPUTimeWindowFilter}.
 *
 * Times use the same unit and epoch as the row timestamps, for example seconds since an
 * application epoch, or absolute epoch values when timestamps are split with
 * {@link splitTimestamps}.
 */
export type GPUTimeWindowFilterSettings = {
  /** Inclusive window start. */
  start: number;
  /** Inclusive window end. A window with `end < start` accepts nothing. */
  end: number;
  /** Ramp from 0 to 1 after `start`. Zero disables it, and a positive duration must pack to at least 2^-126. */
  startFadeDuration?: number;
  /** Ramp from 1 to 0 before `end`. Zero disables it, and a positive duration must pack to at least 2^-126. */
  endFadeDuration?: number;
};

/** High and low float32 parts of double-precision timestamps, `value ≈ high + low`. */
export type GPUSplitTimestamps = {
  /** `Math.fround(value)`. */
  high: Float32Array;
  /** `Math.fround(value - high)`. */
  low: Float32Array;
};

/**
 * Packs a time window into the 8-element float32 layout read by `GPUTimeWindowFilter`.
 *
 * Layout: `[startHigh, startLow, endHigh, endLow, startFadeDuration, endFadeDuration, 0, 0]`.
 * Start and end are split into high and low float32 parts so absolute epoch times keep sub-ulp
 * precision.
 *
 * @param settings Time window to encode.
 * @param target Optional destination of at least 8 elements. A new array is returned when omitted.
 * @throws If a split lane is not finite, an endpoint changes after packing, a fade is
 * negative, non-finite or below the positive normal float32 minimum after packing, or `target`
 * is too short.
 * Exactly representable equal endpoints and reversed windows remain legal. Validation leaves `target` unchanged.
 */
export function getGPUTimeWindowFilterParameterValues(
  settings: GPUTimeWindowFilterSettings,
  target: Float32Array = new Float32Array(GPU_TIME_WINDOW_FILTER_PARAMETER_LENGTH)
): Float32Array {
  validateRequirement(
    'time-window-filter',
    target.length >= GPU_TIME_WINDOW_FILTER_PARAMETER_LENGTH,
    `target must hold at least ${GPU_TIME_WINDOW_FILTER_PARAMETER_LENGTH} float32 elements`
  );
  const {start, end, startFadeDuration, endFadeDuration} = settings;
  const [startHigh, startLow] = packFloatTimeEndpoint('start', start);
  const [endHigh, endLow] = packFloatTimeEndpoint('end', end);
  const startFade = packTimeWindowFadeDuration('startFadeDuration', startFadeDuration);
  const endFade = packTimeWindowFadeDuration('endFadeDuration', endFadeDuration);
  target.set([startHigh, startLow, endHigh, endLow, startFade, endFade, 0, 0]);
  return target;
}

function packFloatTimeEndpoint(name: 'start' | 'end', value: number): [number, number] {
  validateRequirement('time-window-filter', Number.isFinite(value), `${name} must be finite`);
  const [high, residual] = fp64ify(value);
  const low = Math.fround(residual);
  validateRequirement(
    'time-window-filter',
    Number.isFinite(high) && Number.isFinite(low),
    `${name} split lanes must be finite in float32`
  );
  // A rounded low lane can move an inclusive edge onto a representable row outside the
  // requested window. Exact residuals and the monotonic rounded high lane preserve window order.
  validateRequirement(
    'time-window-filter',
    low === residual,
    `${name} must be exactly representable as two float32 lanes`
  );
  return [high, low];
}

/** Pack a fade shared by the float and Int64 word windows. @internal */
export function packTimeWindowFadeDuration(
  name: 'startFadeDuration' | 'endFadeDuration',
  duration: number | undefined
): number {
  const value = duration ?? 0;
  validateRequirement(
    'time-window-filter',
    Number.isFinite(value) && value >= 0,
    `${name} must be finite and non-negative`
  );
  const packed = Math.fround(value);
  validateRequirement(
    'time-window-filter',
    Number.isFinite(packed) && (value === 0 || packed > 0),
    `${name} must remain finite in float32 and positive when supplied as positive`
  );
  validateRequirement(
    'time-window-filter',
    value === 0 || packed >= MINIMUM_POSITIVE_FADE_DURATION,
    `${name} must be zero or at least 2^-126 in float32`
  );
  return packed;
}

/**
 * Splits double-precision timestamps into float32 high and low parts for double-single comparison.
 *
 * `fp64ify` gives `high = Math.fround(value)` and `low = value - high`; the float32 arrays round the
 * low part. By default values are not validated; membership is exact for the encoded pairs,
 * not necessarily the original doubles. Set `requireExact` to reject the first row that cannot
 * be represented exactly by two finite float32 lanes. Use Int64 words for integer timestamps.
 */
export function splitTimestamps(
  values: ArrayLike<number>,
  options: {requireExact?: boolean} = {}
): GPUSplitTimestamps {
  const high = new Float32Array(values.length);
  const low = new Float32Array(values.length);
  for (let index = 0; index < values.length; index++) {
    const [highPart, lowPart] = fp64ify(values[index]);
    high[index] = highPart;
    low[index] = lowPart;
    if (
      options.requireExact &&
      (!Number.isFinite(high[index]) || !Number.isFinite(low[index]) || low[index] !== lowPart)
    ) {
      validateRequirement(
        'splitTimestamps',
        false,
        `values row ${index} value ${values[index]} must be exactly representable as two finite float32 lanes`
      );
    }
  }
  return {high, low};
}
