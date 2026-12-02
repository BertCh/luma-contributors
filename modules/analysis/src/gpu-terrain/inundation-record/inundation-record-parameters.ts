// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const INUNDATION_RECORD_ID = 'raster-inundation-record';

/** Reserved for cells whose depth has never exceeded the wet threshold. */
export const GPU_RASTER_INUNDATION_RECORD_NEVER_ARRIVED = 0xffffffff;
/** The next uint32 value is reserved for the never-arrived sentinel. */
export const GPU_RASTER_INUNDATION_RECORD_MAXIMUM_STEP_INDEX =
  GPU_RASTER_INUNDATION_RECORD_NEVER_ARRIVED - 1;
/** Keeps a positive duration representable on devices that flush float32 subnormals. */
export const GPU_RASTER_INUNDATION_RECORD_MINIMUM_TIME_STEP_SECONDS = 2 ** -126;

export const INUNDATION_RECORD_FLOAT_PLANES = [
  'maximumDepth',
  'durationSeconds',
  'peakSpeed',
  'peakMomentumFlux',
  'peakHazardRating',
  'durationRemainder'
] as const;
export const INUNDATION_RECORD_STEP_PLANES = ['firstArrivalStep', 'durationSteps'] as const;

// Leaves uint32 indexing headroom for all six float planes and a nonzero binding offset.
export const GPU_RASTER_INUNDATION_RECORD_MAXIMUM_CELL_COUNT = 0x0fffffff;

/** Bit flags for measurements incorporated during the latest encoding. */
export const GPU_RASTER_INUNDATION_RECORD_VALIDITY = Object.freeze({
  depth: 1,
  duration: 2,
  peakSpeed: 4,
  peakMomentumFlux: 8,
  peakHazardRating: 16
});

export const INUNDATION_RECORD_PARAMETER_WORD = {
  stepIndex: 0,
  timeStepSeconds: 1,
  wetDepthThreshold: 2,
  durationDepthThreshold: 3,
  debrisFactor: 4
} as const;

export const GPU_RASTER_INUNDATION_RECORD_PARAMETER_LENGTH = 5;

export type GPURasterInundationRecordSettings = {
  /** Zero-based label in [0, 4294967294]. Submit steps once each in increasing order. */
  stepIndex: number;
  /** Seconds represented by this sample, positive normal float32. */
  timeStepSeconds: number;
  /** Arrival requires strictly greater depth in meters. Defaults to zero. */
  wetDepthThreshold?: number;
  /** Duration requires strictly greater depth in meters. Defaults to wetDepthThreshold. */
  durationDepthThreshold?: number;
  /** Additive Environment Agency hazard score in [0, 1]. Defaults to zero. */
  debrisFactor?: number;
};

/** Packs the exact uint32 step index followed by four IEEE float32 bit patterns. */
export function getGPURasterInundationRecordParameterValues(
  {
    stepIndex,
    timeStepSeconds,
    wetDepthThreshold = 0,
    durationDepthThreshold = wetDepthThreshold,
    debrisFactor = 0
  }: GPURasterInundationRecordSettings,
  id = INUNDATION_RECORD_ID
): Uint32Array {
  validateCapacity(id, 'stepIndex', stepIndex, 0, GPU_RASTER_INUNDATION_RECORD_MAXIMUM_STEP_INDEX);
  validateFiniteNumber(
    id,
    'timeStepSeconds',
    timeStepSeconds,
    GPU_RASTER_INUNDATION_RECORD_MINIMUM_TIME_STEP_SECONDS
  );
  validateFiniteNumber(id, 'wetDepthThreshold', wetDepthThreshold, 0);
  validateFiniteNumber(id, 'durationDepthThreshold', durationDepthThreshold, 0);
  validateFiniteNumber(id, 'debrisFactor', debrisFactor, 0, 1);

  const words = new Uint32Array(GPU_RASTER_INUNDATION_RECORD_PARAMETER_LENGTH);
  const floatWords = new Float32Array(words.buffer);
  words[INUNDATION_RECORD_PARAMETER_WORD.stepIndex] = stepIndex;
  floatWords[INUNDATION_RECORD_PARAMETER_WORD.timeStepSeconds] = timeStepSeconds;
  floatWords[INUNDATION_RECORD_PARAMETER_WORD.wetDepthThreshold] = wetDepthThreshold;
  floatWords[INUNDATION_RECORD_PARAMETER_WORD.durationDepthThreshold] = durationDepthThreshold;
  floatWords[INUNDATION_RECORD_PARAMETER_WORD.debrisFactor] = debrisFactor;
  return words;
}
