// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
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
// Keep row-major source indices in uint32 and reserve the conventional missing key.
export const PLANE_SWEEP_MAXIMUM_SOURCE_PIXEL_COUNT = 0xffffffff;
export const PLANE_SWEEP_SOURCE_PIXEL_ORIGIN_WORDS = 2;
// Keep both triangular divisions, their products with depth and the inverse-pose dot products finite.
export const PLANE_SWEEP_MINIMUM_POINT_FOCAL_LENGTH = 2 ** -20;
export const PLANE_SWEEP_MAXIMUM_POINT_MAGNITUDE = 2 ** 24;
// A positive normal float32 depth is safe from denormal flushing before division.
export const PLANE_SWEEP_MINIMUM_DEPTH = 2 ** -126;
export const PLANE_SWEEP_PARAMETER_WORDS = 3;
export const PLANE_SWEEP_INTRINSIC_WORDS = 9;
export const PLANE_SWEEP_EXTRINSIC_WORDS = 12;
export const PLANE_SWEEP_WARP_WORDS = 12;
export const PLANE_SWEEP_SCORE_WORDS = 2;
export const PLANE_SWEEP_RESULT_WORDS = 4;
export const PLANE_SWEEP_POSITION_WORDS = 3;
export const PLANE_SWEEP_WORD_BYTES = 4;

export type GPUImagePlaneSweepDepthParameters = {
  /** Positive minimum reference-camera Z, in the camera translation's units. */
  minimumDepth: number;
  /** Maximum reference-camera Z, strictly greater than minimumDepth in float32. */
  maximumDepth: number;
  /** Inclusive cutoff for a source view's mean absolute difference in [0, 1]. Default 0.15. */
  maximumPhotometricError?: number;
};

/** Pack the original reference image's crop origin as two uint32 words [column, row]. */
export function getGPUImagePlaneSweepDepthSourcePixelOriginValues(
  sourcePixelOrigin: readonly [column: number, row: number]
): Uint32Array {
  validateRequirement(
    PLANE_SWEEP_ID,
    Array.isArray(sourcePixelOrigin) &&
      sourcePixelOrigin.length === PLANE_SWEEP_SOURCE_PIXEL_ORIGIN_WORDS,
    'referenceImageWindow.sourcePixelOrigin must contain two integers [column, row]'
  );
  const [column, row] = sourcePixelOrigin;
  const maximumCoordinate = PLANE_SWEEP_MAXIMUM_SOURCE_PIXEL_COUNT - 1;
  validateCapacity(
    PLANE_SWEEP_ID,
    'referenceImageWindow.sourcePixelOrigin[0]',
    column,
    0,
    maximumCoordinate
  );
  validateCapacity(
    PLANE_SWEEP_ID,
    'referenceImageWindow.sourcePixelOrigin[1]',
    row,
    0,
    maximumCoordinate
  );
  return Uint32Array.of(column, row);
}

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
