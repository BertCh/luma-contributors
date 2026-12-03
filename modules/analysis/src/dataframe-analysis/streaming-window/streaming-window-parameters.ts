// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../../analysis-core/kernels/analysis-validation-error';
import {splitTimeWords} from '../time-window-filter/time-words';

export const STREAMING_WINDOW_AGGREGATION_ID = 'streaming-window-aggregation';

/** Words in the per-frame uint32 view. */
export const GPU_STREAMING_WINDOW_AGGREGATION_PARAMETER_LENGTH = 5;
/** Words in state.summary for each group. */
export const GPU_STREAMING_WINDOW_AGGREGATION_SUMMARY_WORD_COUNT = 11;
/** Words in state.summary for each group when values are float32. */
export const GPU_STREAMING_WINDOW_AGGREGATION_FLOAT_SUMMARY_WORD_COUNT = 7;

/** Both window endpoints are inclusive and use the timestamp column's unit and epoch. */
export type GPUStreamingWindowAggregationSettings = {
  start: bigint;
  end: bigint;
  /** Clear prior state before inserting this batch. Required on the first successful update. */
  reset?: boolean;
};

/**
 * Packs [startLow, startHigh, endLow, endHigh, reset] for a uint32 GPUParameterBuffer.
 * Both endpoints must be signed Int64 ticks. A reversed window is refused without writing.
 */
export function getGPUStreamingWindowAggregationParameterValues(
  settings: GPUStreamingWindowAggregationSettings,
  destination: Uint32Array = new Uint32Array(GPU_STREAMING_WINDOW_AGGREGATION_PARAMETER_LENGTH)
): Uint32Array {
  const {start, end, reset = false} = settings;
  validateRequirement(
    STREAMING_WINDOW_AGGREGATION_ID,
    typeof start === 'bigint' && BigInt.asIntN(64, start) === start,
    'start must be a signed Int64 bigint'
  );
  validateRequirement(
    STREAMING_WINDOW_AGGREGATION_ID,
    typeof end === 'bigint' && BigInt.asIntN(64, end) === end,
    'end must be a signed Int64 bigint'
  );
  validateRequirement(
    STREAMING_WINDOW_AGGREGATION_ID,
    end >= start,
    'end must be greater than or equal to start'
  );
  validateRequirement(
    STREAMING_WINDOW_AGGREGATION_ID,
    typeof reset === 'boolean',
    'reset must be boolean'
  );
  validateRequirement(
    STREAMING_WINDOW_AGGREGATION_ID,
    destination.length >= GPU_STREAMING_WINDOW_AGGREGATION_PARAMETER_LENGTH,
    `destination must have at least ${GPU_STREAMING_WINDOW_AGGREGATION_PARAMETER_LENGTH} uint32 elements`
  );
  const startWords = splitTimeWords(start);
  const endWords = splitTimeWords(end);
  destination.set([startWords.low, startWords.high, endWords.low, endWords.high, Number(reset)]);
  return destination;
}
