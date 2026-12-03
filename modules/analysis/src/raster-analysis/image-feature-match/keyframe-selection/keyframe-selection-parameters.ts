// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateFiniteNumber} from '@luma-contributors/analysis/analysis-core';

/** Each frame adds two kernels and two scalar reductions to the graph. */
export const MAXIMUM_KEYFRAME_FRAME_COUNT = 64;
/** Fits one upstream reduction workgroup and leaves room for three counts in one uint32 sum. */
export const MAXIMUM_KEYFRAME_TRACK_COUNT = 256;
/** Bounds the optional per-match publication dispatch and its frame-row binding. */
export const MAXIMUM_KEYFRAME_MATCH_COUNT = 262_144;
/** Pixel coordinate and principal-point bound that keeps calibration arithmetic in range. */
export const MAXIMUM_KEYFRAME_PIXEL_COORDINATE = 1e9;
/** Three rows of a row-major rigid rotation and translation matrix. */
export const KEYFRAME_POSE_WORD_COUNT = 12;
export const KEYFRAME_PARAMETER_COUNT = 7;

// Pixel calibration bounds keep normalized rays in a useful float32 range.
const MINIMUM_FOCAL_LENGTH = Math.fround(1e-6);
const MAXIMUM_FOCAL_LENGTH = 1e9;
const MAXIMUM_PARALLAX = Math.fround(Math.PI);

export type GPUKeyframeSelectionParameters = {
  focalLengthX: number;
  focalLengthY: number;
  principalPointX: number;
  principalPointY: number;
  /** Select for overlap loss when shared / union is strictly below this threshold. */
  minimumOverlap: number;
  /** Select for motion at or above this angle in radians, with positive parallax. */
  minimumParallax: number;
  /** Select for track loss when shared / reference is strictly below this threshold. */
  minimumTrackSurvival: number;
};

/** Pack one calibration and threshold record for a caller-owned float32 GPUParameterBuffer. */
export function getGPUKeyframeSelectionParameterValues(
  options: GPUKeyframeSelectionParameters,
  id = 'keyframe-selection'
): Float32Array {
  const {
    focalLengthX,
    focalLengthY,
    principalPointX,
    principalPointY,
    minimumOverlap,
    minimumParallax,
    minimumTrackSurvival
  } = options;
  validateFiniteNumber(
    id,
    'focalLengthX',
    focalLengthX,
    MINIMUM_FOCAL_LENGTH,
    MAXIMUM_FOCAL_LENGTH
  );
  validateFiniteNumber(
    id,
    'focalLengthY',
    focalLengthY,
    MINIMUM_FOCAL_LENGTH,
    MAXIMUM_FOCAL_LENGTH
  );
  validateFiniteNumber(
    id,
    'principalPointX',
    principalPointX,
    -MAXIMUM_KEYFRAME_PIXEL_COORDINATE,
    MAXIMUM_KEYFRAME_PIXEL_COORDINATE
  );
  validateFiniteNumber(
    id,
    'principalPointY',
    principalPointY,
    -MAXIMUM_KEYFRAME_PIXEL_COORDINATE,
    MAXIMUM_KEYFRAME_PIXEL_COORDINATE
  );
  validateFiniteNumber(id, 'minimumOverlap', minimumOverlap, 0, 1);
  validateFiniteNumber(id, 'minimumParallax', minimumParallax, 0, MAXIMUM_PARALLAX);
  validateFiniteNumber(id, 'minimumTrackSurvival', minimumTrackSurvival, 0, 1);
  return new Float32Array([
    focalLengthX,
    focalLengthY,
    principalPointX,
    principalPointY,
    minimumOverlap,
    minimumParallax,
    minimumTrackSurvival
  ]);
}

/** Shared with the shader generator to validate directly written parameter records. @internal */
export const KEYFRAME_PARAMETER_LIMITS = {
  MINIMUM_FOCAL_LENGTH,
  MAXIMUM_FOCAL_LENGTH,
  MAXIMUM_PARALLAX
};
