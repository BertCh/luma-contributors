// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Per-frame distance and decision thresholds for planar feature conflation. */
export type GPUFeatureConflationParameters = {
  /** Expand the left bounding box by this distance on each axis. Default 1. */
  searchDistance?: number;
  /** Length at which the boundary and centroid distance similarity terms reach zero. Default 2. */
  distanceScale?: number;
  /** Minimum combined score for a pair to compete in mutual-best matching. Default 0.35. */
  minimumMatchScore?: number;
  /** Minimum positive IoU for an edge in the overlap graph. Default 0.15. */
  minimumGroupIoU?: number;
  /** Minimum IoU for an unchanged match. Default 0.98. */
  minimumUnchangedIoU?: number;
  /** Maximum boundary distance for unchanged, and minimum exclusive centroid displacement for moved. Default 0.05. */
  unchangedDistance?: number;
  /** Maximum centroid-aligned boundary distance for moved. Default 0.1. */
  maximumMovedShapeDistance?: number;
  /** Minimum area ratio for moved. Default 0.95. */
  minimumMovedAreaRatio?: number;
  /** Maximum axial angle difference in radians for moved, in [0, π/2]. Default 0.1. */
  maximumMovedOrientationDifference?: number;
};

export const FEATURE_CONFLATION_ID = 'GPUFeatureConflation';

// Bounds determinants on stored coordinates and keeps pair distances finite.
export const MAXIMUM_COORDINATE_MAGNITUDE = 1e12;
// Smallest supported normal distance scale; its reciprocal stays representable.
const MINIMUM_DISTANCE_SCALE = 1e-30;
const MAXIMUM_PARAMETER_DISTANCE = 4 * MAXIMUM_COORDINATE_MAGNITUDE;
const HALF_PI = Math.PI / 2;

// The first word is also bound as the spatial index's search-distance view.
const PARAMETER_SPECS = [
  ['searchDistance', 1, 0, MAXIMUM_PARAMETER_DISTANCE],
  ['distanceScale', 2, MINIMUM_DISTANCE_SCALE, MAXIMUM_PARAMETER_DISTANCE],
  ['minimumMatchScore', 0.35, 0, 1],
  ['minimumGroupIoU', 0.15, 0, 1],
  ['minimumUnchangedIoU', 0.98, 0, 1],
  ['unchangedDistance', 0.05, 0, MAXIMUM_PARAMETER_DISTANCE],
  ['maximumMovedShapeDistance', 0.1, 0, MAXIMUM_PARAMETER_DISTANCE],
  ['minimumMovedAreaRatio', 0.95, 0, 1],
  ['maximumMovedOrientationDifference', 0.1, 0, HALF_PI]
] as const satisfies readonly (readonly [
  keyof GPUFeatureConflationParameters,
  number,
  number,
  number
])[];

/** Number of float32 rows in the caller-owned parameter buffer. */
export const GPU_FEATURE_CONFLATION_PARAMETER_LENGTH = PARAMETER_SPECS.length;

/** Packs per-frame values for a float32 `GPUParameterBuffer`. Lengths use the input coordinate unit. */
export function getGPUFeatureConflationParameterValues(
  parameters: GPUFeatureConflationParameters = {}
): Float32Array {
  return Float32Array.from(PARAMETER_SPECS, ([name, defaultValue, minimum, maximum]) => {
    const value = parameters[name] ?? defaultValue;
    if (name === 'maximumMovedOrientationDifference') {
      validateRequirement(
        FEATURE_CONFLATION_ID,
        typeof value === 'number' && value >= minimum && value <= maximum,
        `${name} must be a finite number in [${minimum}, ${maximum}]; received ${String(value)}`,
        {code: 'NUMBER_RANGE', path: name, received: value, expected: {minimum, maximum}}
      );
      validateFiniteNumber(
        FEATURE_CONFLATION_ID,
        name,
        value,
        Math.fround(minimum),
        Math.fround(maximum)
      );
    } else {
      validateFiniteNumber(FEATURE_CONFLATION_ID, name, value, minimum, maximum);
    }
    return value;
  });
}

export const CONFLATION_PARAMETERS_WGSL = PARAMETER_SPECS.map(
  ([name], index) => `fn ${name}() -> f32 { return parameters[parametersOffset + ${index}u]; }`
).join('\n');

export const CONFLATION_PARAMETER_CHECK_WGSL = PARAMETER_SPECS.map(
  ([name, , minimum, maximum]) =>
    `(isFiniteBits(${name}()) && ${name}() >= f32(${Math.fround(minimum)}) && ${name}() <= f32(${Math.fround(maximum)}))`
).join(' &&\n  ');
