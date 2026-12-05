// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateGPUFrameGap} from '../../analysis-core/contracts/camera-geometry';
import {
  validateCapacity,
  validateFiniteNumber
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const MULTI_CAMERA_ASSOCIATION_ID = 'multi-camera-association';

/** Bounds per-group camera membership and the all-view DLT fit. */
export const GPU_MULTI_CAMERA_MAXIMUM_CAMERA_COUNT = 8;
/** Bounds the exhaustive reference-tier edge table and serial complete-link checks. */
export const GPU_MULTI_CAMERA_MAXIMUM_DETECTION_COUNT = 64;
/** Bounds exhaustive temporal association and persistent record storage. */
export const GPU_MULTI_CAMERA_MAXIMUM_TRACK_COUNT = 64;
/** Accommodates pooled DINOv2 descriptors through ViT-g/14 without truncation. */
export const GPU_MULTI_CAMERA_MAXIMUM_EMBEDDING_DIMENSION = 1536;
/** Caps optional depth view indexing and the storage required by one calibration route. */
export const MAXIMUM_IMAGE_AXIS = 4096;
export const MAXIMUM_MISSED_FRAMES = 65535;
/** Fixed cap for the shared 4×4 Jacobi eigensolver applied to one DLT fit. */
export const MAXIMUM_DLT_SWEEPS = 16;

export const GPU_MULTI_CAMERA_PARAMETER_LAYOUT = {
  maximumDistance: 0,
  maximumReprojectionError: 1,
  minimumCosineSimilarity: 2,
  appearanceWeight: 3,
  minimumScore: 4,
  occlusionTolerance: 5,
  maximumMissedFrames: 6,
  reset: 7,
  frameGap: 8,
  wordCount: 9
} as const;

export type GPUMultiCameraAssociationSettings = {
  /** Centre-distance gate in metres. Defaults to 0.75. */
  maximumDistance?: number;
  /** Maximum Euclidean centre residual in undistorted pixels. Defaults to 3. */
  maximumReprojectionError?: number;
  /** Gate when both observations supply a descriptor. Defaults to 0.6. */
  minimumCosineSimilarity?: number;
  /** Adds weight × (1 − cosine) / 2 to a geometric cost. Defaults to 1. */
  appearanceWeight?: number;
  /** Inclusive score floor for enabled 2D detections and positive-confidence boxes. Defaults to 0. */
  minimumScore?: number;
  /** Minimum forward depth separation for centre occlusion evidence in metres. Defaults to 0.1. */
  occlusionTolerance?: number;
  /** Number of missed source frames a track can bridge. Defaults to 2. */
  maximumMissedFrames?: number;
  /** Begin a new zero-based ID sequence on this submission. Return to zero for subsequent frames. */
  reset?: 0 | 1;
  /** Positive difference from the last applied source frame when no frameStamp is bound. Defaults to one. */
  frameGap?: number;
};

/** Packs one uint32 GPUParameterBuffer update. The first six words are binary32 bit patterns. */
export function getGPUMultiCameraAssociationParameterValues(
  settings: GPUMultiCameraAssociationSettings = {}
): Uint32Array {
  const {
    maximumDistance = 0.75,
    maximumReprojectionError = 3,
    minimumCosineSimilarity = 0.6,
    appearanceWeight = 1,
    minimumScore = 0,
    occlusionTolerance = 0.1,
    maximumMissedFrames = 2,
    reset = 0,
    frameGap = 1
  } = settings;
  const id = MULTI_CAMERA_ASSOCIATION_ID;
  validateFiniteNumber(id, 'maximumDistance', maximumDistance, Math.fround(0.0001), 100_000);
  validateFiniteNumber(id, 'maximumReprojectionError', maximumReprojectionError, 0.001, 10_000);
  validateFiniteNumber(id, 'minimumCosineSimilarity', minimumCosineSimilarity, -1, 1);
  validateFiniteNumber(id, 'appearanceWeight', appearanceWeight, 0, 16);
  validateFiniteNumber(id, 'minimumScore', minimumScore, 0, 1);
  validateFiniteNumber(id, 'occlusionTolerance', occlusionTolerance, 0, 100_000);
  validateCapacity(id, 'maximumMissedFrames', maximumMissedFrames, 0, MAXIMUM_MISSED_FRAMES);
  validateCapacity(id, 'reset', reset, 0, 1);
  validateGPUFrameGap(id, frameGap);
  const values = Float32Array.of(
    maximumDistance,
    maximumReprojectionError,
    minimumCosineSimilarity,
    appearanceWeight,
    minimumScore,
    occlusionTolerance,
    0,
    0,
    0
  );
  const words = new Uint32Array(values.buffer);
  words[GPU_MULTI_CAMERA_PARAMETER_LAYOUT.maximumMissedFrames] = maximumMissedFrames;
  words[GPU_MULTI_CAMERA_PARAMETER_LAYOUT.reset] = reset;
  words[GPU_MULTI_CAMERA_PARAMETER_LAYOUT.frameGap] = frameGap;
  return words;
}
