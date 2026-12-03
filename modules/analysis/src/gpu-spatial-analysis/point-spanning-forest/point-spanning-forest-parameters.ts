// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';

export const POINT_SPANNING_FOREST_OPERATION = 'GPUPointMinimumSpanningForest';

/** Endpoints occupy two 16-bit fields in the deterministic secondary sort key. */
export const GPU_POINT_SPANNING_FOREST_MAXIMUM_VERTEX_COUNT = 2 ** 16;
/** Edge indices, the sort and all edge scratch columns are bounded before device admission. */
export const GPU_POINT_SPANNING_FOREST_MAXIMUM_EDGE_COUNT = 2 ** 24;
/** The optional verifier enumerates at most 2048² ordered pair slots in parallel. */
export const GPU_POINT_SPANNING_FOREST_MAXIMUM_VERIFICATION_POINT_COUNT = 2048;
/** Bounds the native point domain before power-of-two normalization for neighbor search. */
export const GPU_POINT_SPANNING_FOREST_MAXIMUM_ABSOLUTE_COORDINATE = 2 ** 61;

/** Float32 parameter layout: distanceThreshold, verificationRadius. */
export const GPU_POINT_SPANNING_FOREST_PARAMETER_LENGTH = 2;

export type GPUPointMinimumSpanningForestSettings = {
  /** Inclusive single-linkage cutoff, in edge-weight units. Defaults to +Infinity. */
  distanceThreshold?: number;
  /** Inclusive radius for the opt-in cut check, in native point units. Defaults to zero. */
  verificationRadius?: number;
};

/** Packs per-frame settings for a caller-owned GPUParameterBuffer. */
export function getGPUPointMinimumSpanningForestParameterValues(
  settings: GPUPointMinimumSpanningForestSettings = {}
): Float32Array {
  const {distanceThreshold = Infinity, verificationRadius = 0} = settings;
  validateRequirement(
    POINT_SPANNING_FOREST_OPERATION,
    typeof distanceThreshold === 'number' &&
      distanceThreshold >= 0 &&
      (distanceThreshold === Infinity || Number.isFinite(Math.fround(distanceThreshold))),
    'distanceThreshold must be a nonnegative finite float32 or +Infinity'
  );
  validateRequirement(
    POINT_SPANNING_FOREST_OPERATION,
    typeof verificationRadius === 'number' &&
      verificationRadius >= 0 &&
      Number.isFinite(Math.fround(verificationRadius)),
    'verificationRadius must be a nonnegative finite float32'
  );
  return Float32Array.of(distanceThreshold, verificationRadius);
}
