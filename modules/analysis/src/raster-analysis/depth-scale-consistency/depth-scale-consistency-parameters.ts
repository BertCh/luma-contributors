// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateGPUFrameGap} from '../../analysis-core/contracts/camera-geometry';
import {
  validateCapacity,
  validateFiniteNumber,
  validateMaximumCount
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const DEPTH_SCALE_CONSISTENCY_ID = 'depth-scale-consistency';
// Keep each packed raster binding at or below 64 MiB.
export const MAXIMUM_DEPTH_SCALE_IMAGE_AXIS = 4096;
// With at most 4095 units of weight per row, even a full prefix sum fits in uint32.
export const MAXIMUM_DEPTH_SCALE_SAMPLE_COUNT = 2 ** 20;
// Affine fitting dispatches a square of sample pairs and only votes on its upper triangle.
export const MAXIMUM_DEPTH_SCALE_AFFINE_SAMPLE_COUNT = 256;
export const MAXIMUM_DEPTH_SCALE_WEIGHT = 4095;
export const DEPTH_SCALE_SAMPLE_WORD_COUNT = 4;
export const DEPTH_SCALE_PARAMETER_COUNT = 5;
export const DEPTH_SCALE_STATE_LENGTH = 4;
export const DEPTH_SCALE_RESULT_LENGTH = 5;
// Every integer through 2^24 is representable in the float32 parameter record.
export const MAXIMUM_DEPTH_SCALE_FRAME_GAP = 2 ** 24;

// Keep log and affine arithmetic away from float32 denormals and overflow.
export const MINIMUM_POSITIVE_DEPTH = Math.fround(1e-12);
export const MAXIMUM_INPUT_DEPTH = 1e12;
export const MAXIMUM_DEPTH_SCALE_RATIO = 1e6;
export const MAXIMUM_LOG_SCALE = Math.fround(Math.log(MAXIMUM_DEPTH_SCALE_RATIO));
// The two subtractions in the affine slope must resolve a depth difference at this relative scale.
export const MINIMUM_RELATIVE_DEPTH_DIFFERENCE = 1e-5;
// Reject near cancellation of the float32 scale product and separately stored affine intercept.
export const MINIMUM_RELATIVE_AFFINE_RESULT = 8 * 2 ** -23;
export const MINIMUM_MEASUREMENT_NOISE = Math.fround(1e-8);
export const MINIMUM_INLIER_LOG_THRESHOLD = Math.fround(1e-6);
// Prevent unbounded uncertainty during a long prediction-only period.
export const MAXIMUM_LOG_SCALE_VARIANCE = 1e6;

export type GPUDepthScaleConsistencyParameters = {
  /** Log-scale process variance per source frame. Defaults to 0.0001. Range [0, 1]. */
  processNoise?: number;
  /** Log-scale measurement variance. Defaults to 0.01. Range [1e-8, 1]. */
  measurementNoise?: number;
  /** Absolute natural-log residual inlier cutoff. Defaults to log(1.1). Range [1e-6, 4]. */
  inlierLogThreshold?: number;
  /** Minimum unweighted inlier support for an update. Defaults to 3. Raster references count unique pixels. */
  minimumInlierCount?: number;
  /** Source frames elapsed since the previous filter update, including a prediction. Defaults to 1. */
  frameGap?: number;
};

/** Pack the five words of the per-frame float32 parameter view. */
export function getGPUDepthScaleConsistencyParameterValues(
  parameters: GPUDepthScaleConsistencyParameters = {}
): Float32Array {
  const {
    processNoise = 0.0001,
    measurementNoise = 0.01,
    inlierLogThreshold = Math.log(1.1),
    minimumInlierCount = 3,
    frameGap = 1
  } = parameters;
  validateFiniteNumber(DEPTH_SCALE_CONSISTENCY_ID, 'processNoise', processNoise, 0, 1);
  validateFiniteNumber(
    DEPTH_SCALE_CONSISTENCY_ID,
    'measurementNoise',
    measurementNoise,
    MINIMUM_MEASUREMENT_NOISE,
    1
  );
  validateFiniteNumber(
    DEPTH_SCALE_CONSISTENCY_ID,
    'inlierLogThreshold',
    inlierLogThreshold,
    MINIMUM_INLIER_LOG_THRESHOLD,
    4
  );
  validateCapacity(
    DEPTH_SCALE_CONSISTENCY_ID,
    'minimumInlierCount',
    minimumInlierCount,
    1,
    MAXIMUM_DEPTH_SCALE_SAMPLE_COUNT
  );
  validateGPUFrameGap(DEPTH_SCALE_CONSISTENCY_ID, frameGap);
  validateMaximumCount(
    DEPTH_SCALE_CONSISTENCY_ID,
    'frameGap',
    frameGap,
    MAXIMUM_DEPTH_SCALE_FRAME_GAP
  );
  return Float32Array.of(
    processNoise,
    measurementNoise,
    inlierLogThreshold,
    minimumInlierCount,
    frameGap
  );
}
