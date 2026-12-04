// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const ROAD_EXTRACTION_ID = 'road-extraction-recipe';
export const ROAD_EXTRACTION_THRESHOLD_COUNT = 2;

/** Radius supported by the published raster closing, in source pixels. */
export const GPU_ROAD_EXTRACTION_MAXIMUM_CLOSING_RADIUS = 8;
/** Bounds geodesic reconstruction's unrolled GPU command schedule. */
export const GPU_ROAD_EXTRACTION_MAXIMUM_HYSTERESIS_ITERATIONS = 1024;
export const DEFAULT_MAXIMUM_HYSTERESIS_ITERATIONS = 64;

/** Inclusive weak-candidate and strong-seed thresholds, in probability units. */
export type GPURoadExtractionThresholds = {
  lowThreshold: number;
  highThreshold: number;
};

/** Packs the two words of the caller-owned float32 thresholds view. */
export function getGPURoadExtractionThresholdValues({
  lowThreshold,
  highThreshold
}: GPURoadExtractionThresholds): Float32Array {
  validateFiniteNumber(ROAD_EXTRACTION_ID, 'lowThreshold', lowThreshold, 0, 1);
  validateFiniteNumber(ROAD_EXTRACTION_ID, 'highThreshold', highThreshold, 0, 1);
  validateRequirement(
    ROAD_EXTRACTION_ID,
    Math.fround(lowThreshold) <= Math.fround(highThreshold),
    'highThreshold must be greater than or equal to lowThreshold'
  );
  return Float32Array.of(lowThreshold, highThreshold);
}
