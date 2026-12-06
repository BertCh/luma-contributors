// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_BACKGROUND_LABEL,
  GPU_PINHOLE_RECORD_LAYOUT,
  GPU_POSE_RECORD_LAYOUT
} from '../../analysis-core/contracts/camera-geometry';
import {
  GPU_OBJECT_BOX_FLAGS,
  GPU_OBJECT_BOX_RECORD_LAYOUT,
  GPU_OBJECT_BOX_STATUS
} from '../object-boxes-3d/object-box-record';

/** Packed float32 camera transforms and intrinsics, one row per camera in the props array. */
export const GPU_MULTI_CAMERA_CALIBRATION_LAYOUT = {
  /** Row-major [R | t] camera-to-output transform, right/down/forward, metres. Proper rigid R. */
  cameraToOutput: 0,
  /** fx, fy, cx, cy in undistorted pixels, with top-left centre at (0, 0). */
  intrinsics: GPU_POSE_RECORD_LAYOUT.wordCount,
  /** Stride for transforms and intrinsics with a separate cameraValidity view. */
  strideWithoutAvailability: GPU_POSE_RECORD_LAYOUT.wordCount + GPU_PINHOLE_RECORD_LAYOUT.wordCount,
  /** Legacy inline float, used only with stride 17 and no cameraValidity view. */
  availability: GPU_POSE_RECORD_LAYOUT.wordCount + GPU_PINHOLE_RECORD_LAYOUT.wordCount,
  stride: GPU_POSE_RECORD_LAYOUT.wordCount + GPU_PINHOLE_RECORD_LAYOUT.wordCount + 1
} as const;

/** Packed uint32 words. Coordinate and score fields hold float32 bit patterns. */
export const GPU_MULTI_CAMERA_DETECTION_LAYOUT = {
  /** Nonzero enables this 2D detection. */
  mask: 0,
  classId: 1,
  score: 2,
  /** xMin, yMin, xMax, yMax. The arithmetic centre is the default bearing. */
  box: 3,
  /** Nonzero selects the caller's undistorted mask interior pixel instead of the box centre. */
  useInteriorPoint: 7,
  interiorPoint: 8,
  strideWords: 10
} as const;

/** @deprecated Use the producer's layout, status and flag constants. */
export const MULTI_CAMERA_BOX_RECORD = {
  ...GPU_OBJECT_BOX_RECORD_LAYOUT,
  ...GPU_OBJECT_BOX_STATUS,
  ...GPU_OBJECT_BOX_FLAGS
} as const;

/** Fixed track slots. Coordinate words hold float32 bits. Empty slots have missing ID and NaN XYZ. */
export const GPU_MULTI_CAMERA_TRACK_LAYOUT = {
  objectId: 0,
  classId: 1,
  missedFrames: 2,
  center: 3,
  observationCount: 6,
  /** One when this frame supplied a measured/triangulated centre. */
  centerUpdated: 7,
  strideWords: 8
} as const;

export const GPU_MULTI_CAMERA_VISIBILITY = {
  /** Empty slot, unavailable camera, invalid calibration or invalid parameters. */
  unavailable: 0,
  /** A detection from this camera belongs to the track in the current submission. */
  observed: 1,
  /** Centre behind the camera or outside its integer-centre image bounds. */
  outsideImage: 3,
  /** Positive depth at the projected centre is nearer than centre Z by more than the tolerance. */
  centerOccluded: 2,
  /** Centre projects into the image, with neither current membership nor occlusion evidence. */
  unobserved: 4
} as const;

export const MULTI_CAMERA_MISSING = GPU_BACKGROUND_LABEL;

export const OBSERVATION_WORDS = 12;
// Header fields for a group row, followed by camera membership and the centre residual.
export const GROUP_FIXED_WORDS = 10;
export const GROUP_HEADER_WORDS = 4;
export const REPORT_HEADER_WORDS = 10;
// Store the last issued ID plus one, and the committed split frame index for stamped replay.
export const TRACK_STATE_LAST_ORDINAL = 0;
export const TRACK_STATE_STAMP_PRESENT = 1;
export const TRACK_STATE_FRAME_LOW = 2;
export const TRACK_STATE_FRAME_HIGH = 3;
export const TRACK_STATE_HEADER_WORDS = 4;
export const TRACK_STATE_RECORD_WORDS = 7;
export const TRACK_STATE_RESIDUAL_WORDS = 3;

/** Allocate this many zero-initialized, persistent uint32 words for a fresh ID sequence. */
export function getGPUMultiCameraAssociationTrackStateWordCount(
  trackCapacity: number,
  embeddingDimension = 0
): number {
  return (
    TRACK_STATE_HEADER_WORDS +
    trackCapacity * (TRACK_STATE_RECORD_WORDS + embeddingDimension + TRACK_STATE_RESIDUAL_WORDS)
  );
}
