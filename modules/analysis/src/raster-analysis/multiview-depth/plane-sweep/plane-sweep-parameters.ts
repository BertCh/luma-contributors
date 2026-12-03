// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateFiniteNumber,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';

export const PLANE_SWEEP_ID = 'image-plane-sweep-depth';
// Each hypothesis keeps a bounded local array of source-view costs.
export const PLANE_SWEEP_MAXIMUM_VIEW_COUNT = 8;
// The per-pixel selection work is serial over this bounded set of hypotheses.
export const PLANE_SWEEP_MAXIMUM_PLANE_COUNT = 64;
// Keep the score and support scratch at or below 16 MiB.
export const PLANE_SWEEP_MAXIMUM_HYPOTHESIS_COUNT = 2_097_152;
// Keep integer-centered image coordinates small for float32 projection and interpolation.
export const PLANE_SWEEP_MAXIMUM_AXIS_LENGTH = 2048;
// A positive normal float32 depth is safe from denormal flushing before division.
export const PLANE_SWEEP_MINIMUM_DEPTH = 2 ** -126;
export const PLANE_SWEEP_PARAMETER_WORDS = 3;
export const PLANE_SWEEP_INTRINSIC_WORDS = 9;
export const PLANE_SWEEP_EXTRINSIC_WORDS = 12;
export const PLANE_SWEEP_WARP_WORDS = 12;
export const PLANE_SWEEP_SCORE_WORDS = 2;
export const PLANE_SWEEP_RESULT_WORDS = 4;
export const PLANE_SWEEP_WORD_BYTES = 4;

export type GPUImagePlaneSweepDepthParameters = {
  /** Positive minimum reference-camera Z, in the camera translation's units. */
  minimumDepth: number;
  /** Maximum reference-camera Z, strictly greater than minimumDepth in float32. */
  maximumDepth: number;
  /** Inclusive cutoff for a source view's mean absolute difference in [0, 1]. Default 0.15. */
  maximumPhotometricError?: number;
};

/** Pack three float32 words. Calibration checks the spacing at the contributor's plane count. */
export function getGPUImagePlaneSweepDepthParameterValues(
  parameters: GPUImagePlaneSweepDepthParameters
): Float32Array {
  const {minimumDepth, maximumDepth, maximumPhotometricError = 0.15} = parameters;
  validateFiniteNumber(PLANE_SWEEP_ID, 'minimumDepth', minimumDepth, PLANE_SWEEP_MINIMUM_DEPTH);
  validateFiniteNumber(PLANE_SWEEP_ID, 'maximumDepth', maximumDepth, PLANE_SWEEP_MINIMUM_DEPTH);
  validateRequirement(
    PLANE_SWEEP_ID,
    Math.fround(maximumDepth) > Math.fround(minimumDepth),
    'maximumDepth must be greater than minimumDepth in float32'
  );
  validateFiniteNumber(PLANE_SWEEP_ID, 'maximumPhotometricError', maximumPhotometricError, 0, 1);
  return new Float32Array([minimumDepth, maximumDepth, maximumPhotometricError]);
}
