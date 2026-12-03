// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Two axes fit in one scratch word at 16 bits each. */
export const GPU_GEOMETRY_QUANTIZATION_MAXIMUM_BITS = 16;
/** Keeps the exhaustive per-feature boundary comparison and the local simplification walk bounded. */
export const GPU_GEOMETRY_QUANTIZATION_MAXIMUM_FEATURE_VERTICES = 32;
/** Bounds the exhaustive, tile-wide segment and ring-pair certification passes. */
export const GPU_GEOMETRY_QUANTIZATION_MAXIMUM_COVERAGE_VERTICES = 96;
/** The packed prefix reserves 15 bits for the total retained vertex count. */
export const GEOMETRY_QUANTIZATION_VERTEX_COUNT_BITS = 15;
export const GPU_GEOMETRY_QUANTIZATION_MAXIMUM_VERTICES =
  (1 << GEOMETRY_QUANTIZATION_VERTEX_COUNT_BITS) - 1;
/** Each level adds its own scan, dispatches and caller-owned outputs. */
export const GPU_GEOMETRY_QUANTIZATION_MAXIMUM_LEVELS = 4;
/** Zigzag at 16 coordinate bits uses at most three bytes per component, hence at most two words. */
export const GPU_GEOMETRY_QUANTIZATION_WORDS_PER_VERTEX = 2;
// One header word per feature plus the worst-case payload, with at least one vertex per feature.
// A coverage stream's three-byte version tag fits the payload bound: 6 * vertices + 3
// bytes is at most 8 * vertices for a closed ring with at least four vertices.
export const GEOMETRY_QUANTIZATION_STAGING_WORDS_PER_VERTEX =
  GPU_GEOMETRY_QUANTIZATION_WORDS_PER_VERTEX + 1;

/** Part interpretation and, for polygon boundaries, its role in feature area. */
export const GPU_GEOMETRY_QUANTIZATION_PART_KIND = Object.freeze({
  point: 0,
  line: 1,
  shell: 2,
  hole: 3
} as const);

// Tile-local coordinate domain keeps intermediate lengths and area sums in normal f32 range.
export const GEOMETRY_QUANTIZATION_COORDINATE_LIMIT = 2 ** 20;
// The floor keeps the grid span and reciprocal away from subnormal arithmetic.
export const GEOMETRY_QUANTIZATION_MINIMUM_SPAN = 2 ** -20;
/** Douglas–Peucker finishes every accepted part in a single bounded local walk. */
export const GEOMETRY_QUANTIZATION_MAXIMUM_ITERATIONS = 1;
export const GEOMETRY_QUANTIZATION_EXTENT_WORDS = 4;

/** ZigZag adds one sign bit and each varint octet carries seven payload bits. @internal */
export function getGeometryQuantizationVarintByteLimit(bits: number): number {
  return Math.ceil((bits + 1) / 7);
}

export type GPUGeometryQuantizationSettings = {
  extent: readonly [number, number, number, number];
  /**
   * One planar tolerance per level, in positions' units. Zero keeps every source vertex.
   * For coverage simplification, this also bounds the measured source-to-decoded boundary error.
   */
  tolerances: readonly number[];
};

/**
 * Packs `[minX, minY, maxX, maxY, ...tolerances]` for a float32 GPUParameterBuffer.
 * The axis extents are inclusive and must remain distinct after conversion to float32.
 */
export function getGPUGeometryQuantizationParameterValues(
  settings: GPUGeometryQuantizationSettings
): Float32Array {
  const identity = 'GPUGeometryQuantization';
  const {extent, tolerances} = settings;
  validateCapacity(identity, 'extent length', extent.length, 4, 4);
  validateCapacity(
    identity,
    'tolerances length',
    tolerances.length,
    1,
    GPU_GEOMETRY_QUANTIZATION_MAXIMUM_LEVELS
  );
  const packed = new Float32Array(GEOMETRY_QUANTIZATION_EXTENT_WORDS + tolerances.length);
  for (const [index, coordinate] of extent.entries()) {
    validateFiniteNumber(
      identity,
      `extent[${index}]`,
      coordinate,
      -GEOMETRY_QUANTIZATION_COORDINATE_LIMIT,
      GEOMETRY_QUANTIZATION_COORDINATE_LIMIT
    );
    packed[index] = coordinate;
  }
  for (let axis = 0; axis < 2; axis++) {
    validateRequirement(
      identity,
      Math.fround(packed[axis + 2] - packed[axis]) >= GEOMETRY_QUANTIZATION_MINIMUM_SPAN,
      `extent axis ${axis} span must be at least ${GEOMETRY_QUANTIZATION_MINIMUM_SPAN} in float32`
    );
  }
  for (const [index, tolerance] of tolerances.entries()) {
    validateFiniteNumber(identity, `tolerances[${index}]`, tolerance, 0);
    packed[GEOMETRY_QUANTIZATION_EXTENT_WORDS + index] = tolerance;
  }
  return packed;
}
