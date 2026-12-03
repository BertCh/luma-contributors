// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Leave room for three float32 lanes per point in uint32 WGSL indexing. */
export const GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_POINT_COUNT = 0x3fffffff;

/** Keep padded dispatch indices and the reserved missing-edge word outside the slot range. */
export const GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_SLOT_COUNT = 0x7fffffff;

/** Thirty halvings suffice for the maximum point count in the signed forest. */
export const GPU_POINT_CLOUD_NORMAL_ORIENTATION_MAXIMUM_ITERATIONS = 30;

export const NORMAL_ORIENTATION_STATUS_FIELDS = [
  'complete',
  'converged',
  'iterationCount',
  'iterationLimitReached',
  'candidateOverflow',
  'inputIncomplete'
] as const;

/** Number of pointer doublings needed before the first round can commit its signed links. */
export function getNormalOrientationDepth(pointCount: number): number {
  return Math.ceil(Math.log2(Math.max(1, pointCount)));
}
