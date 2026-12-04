// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity} from '../../../analysis-core/kernels/gpu-contributor-utils';

export const CONVOY_OPERATION = 'GPUTrajectoryConvoys';
export const CONVOY_DEFAULT_ID = 'trajectory-convoys';
// One bit per stable track row; a 64-bucket window bounds the quadratic result search.
export const CONVOY_MAXIMUM_TRACK_COUNT = 32;
export const CONVOY_MAXIMUM_BUCKET_COUNT = 64;
// Bounds the four-byte input bindings and the number of atomic edge observations per submission.
export const CONVOY_MAXIMUM_EDGE_CAPACITY = 1_048_576;
// At most this many strictly decreasing local parent updates, plus a fixed-point round.
export const CONVOY_MAXIMUM_ITERATIONS =
  (CONVOY_MAXIMUM_TRACK_COUNT * (CONVOY_MAXIMUM_TRACK_COUNT - 1)) / 2 + 1;
export const CONVOY_PARAMETER_WORD_COUNT = 2;

/** Thresholds for a convoy on the supplied integer bucket clock. */
export type GPUTrajectoryConvoyParameters = {
  /** Both the minimum convoy size and the minimum distinct neighborhood size, including self. */
  minimumGroupSize: number;
  /** Minimum number of consecutive buckets, counting both endpoints. */
  minimumBucketCount: number;
};

/** Packs `[minimumGroupSize, minimumBucketCount]` for a uint32 parameters view. */
export function getGPUTrajectoryConvoyParameterValues({
  minimumGroupSize,
  minimumBucketCount
}: GPUTrajectoryConvoyParameters): Uint32Array {
  validateCapacity(
    CONVOY_DEFAULT_ID,
    'minimumGroupSize',
    minimumGroupSize,
    2,
    CONVOY_MAXIMUM_TRACK_COUNT
  );
  validateCapacity(
    CONVOY_DEFAULT_ID,
    'minimumBucketCount',
    minimumBucketCount,
    1,
    CONVOY_MAXIMUM_BUCKET_COUNT
  );
  return Uint32Array.of(minimumGroupSize, minimumBucketCount);
}
