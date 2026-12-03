// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** A single uint32 bitset holds the complete bounded neighbour graph for each feature. */
export const MAXIMUM_MAP_GENERALIZATION_FEATURES = 32;
/** Bounds convexity tests, wavefront state and the work per boundary pair. */
export const MAXIMUM_MAP_GENERALIZATION_RING_VERTICES = 16;
/** Keeps local cross products and centroid arithmetic within the float32 range. */
export const MAXIMUM_MAP_GENERALIZATION_COORDINATE = 2 ** 24;
export const MAXIMUM_MAP_GENERALIZATION_DISTANCE = 2 ** 30;
export const MAXIMUM_MAP_GENERALIZATION_AREA = 2 ** 50;
/** Excludes tiny rings whose unscaled float32 centroid moments can underflow. */
export const MINIMUM_MAP_GENERALIZATION_INPUT_AREA = 2 ** -81;
export const GPU_MAP_GENERALIZATION_PARAMETER_LENGTH = 5;

export type GPUMapGeneralizationParameters = {
  /** Denominator of the representative fraction, e.g. 10000 for 1:10000. */
  targetScale: number;
  /** Map area below which collapse proposes a point. Defaults to zero. */
  minimumArea?: number;
  /** Map distance through which a neighbouring footprint vetoes a replacement or selection. */
  minimumSeparation?: number;
  /** Map width below which collapse proposes a straight-skeleton segment. Defaults to zero. */
  minimumWidth?: number;
  /** Map distance through which polygon footprints are connected for aggregation. Defaults to zero. */
  aggregationDistance?: number;
  /** Desired number of retained polygons in typification, clamped to the input count. Default 1. */
  targetFeatureCount?: number;
};

/** Packs map thresholds into native planar units, using matching linear units on the map and ground. */
export function getGPUMapGeneralizationParameterValues({
  targetScale,
  minimumArea = 0,
  minimumSeparation = 0,
  minimumWidth = 0,
  aggregationDistance = 0,
  targetFeatureCount = 1
}: GPUMapGeneralizationParameters): Float32Array {
  const id = 'map-generalization';
  validateFiniteNumber(id, 'targetScale', targetScale, 1, MAXIMUM_MAP_GENERALIZATION_DISTANCE);
  validateCapacity(
    id,
    'targetFeatureCount',
    targetFeatureCount,
    1,
    MAXIMUM_MAP_GENERALIZATION_FEATURES
  );
  const thresholds = [
    ['minimumArea', minimumArea, targetScale ** 2, MAXIMUM_MAP_GENERALIZATION_AREA],
    ['minimumSeparation', minimumSeparation, targetScale, MAXIMUM_MAP_GENERALIZATION_DISTANCE],
    ['minimumWidth', minimumWidth, targetScale, MAXIMUM_MAP_GENERALIZATION_DISTANCE],
    ['aggregationDistance', aggregationDistance, targetScale, MAXIMUM_MAP_GENERALIZATION_DISTANCE]
  ] as const;
  const values = thresholds.map(([name, value, multiplier, limit]) => {
    // Validate both the caller's map value and its encoded native-unit bound.
    validateFiniteNumber(id, name, value, 0);
    const converted = value * multiplier;
    validateFiniteNumber(id, `${name} in native units`, converted, 0, limit);
    return converted;
  });
  return new Float32Array([...values, targetFeatureCount]);
}
