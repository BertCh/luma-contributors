// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {PHILOX_PURPOSES} from '../../analysis-core/kernels/philox-random';

export const PLANE_SEGMENTATION_ID = 'gpu-pointcloud-plane-segmentation';

/** Keeps the proposal-by-point scoring grid at or below 33,554,432 tests. */
export const GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_ROWS = 131072;
/** Keeps the largest tiled score binding at or below 4 MiB. */
export const GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_ITERATIONS = 256;
/** Three uint32 words: seed, float32 distance threshold bits, float32 squared normal sine bits. */
export const GPU_POINT_CLOUD_PLANE_SEGMENTATION_PARAMETER_LENGTH = 3;
/** Bounds the scaling applied to inlier residuals before squaring them in float32. */
export const GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_DISTANCE_THRESHOLD = 2 ** 24;

export const PLANE_PROPOSAL_DOMAIN = PHILOX_PURPOSES.pointCloudPlaneProposal.id;

// Keeps point differences and three-term dot products within the normal float32 range.
export const PLANE_MAXIMUM_COORDINATE = 2 ** 120;
// Keeps reciprocals of the distance threshold, edge length and normal scale in range.
export const PLANE_MINIMUM_SCALE = 2 ** -60;

/** Runtime parameters for a single plane search. */
export type GPUPointCloudPlaneSegmentationSettings = {
  /** Unsigned 32-bit Philox seed. Defaults to zero. */
  seed?: number;
  /** Inclusive orthogonal distance in XYZ units, in [2^-60, 2^24]. Defaults to 0.1. */
  distanceThreshold?: number;
  /** Inclusive unoriented normal angle in degrees, in [0, 90]. Defaults to 30. */
  maximumNormalAngleDegrees?: number;
};

/** Reason for the published validity. The iteration status independently reports budget exhaustion. */
export const GPU_POINT_CLOUD_PLANE_SEGMENTATION_STATUS = Object.freeze({
  valid: 0,
  degenerate: 1,
  insufficientSupport: 2,
  invalidParameters: 3
} as const);

/** Packs per-frame settings for a caller-owned uint32 GPUParameterBuffer. */
export function getGPUPointCloudPlaneSegmentationParameterValues(
  settings: GPUPointCloudPlaneSegmentationSettings = {}
): Uint32Array {
  return packPlaneSegmentationParameters(PLANE_SEGMENTATION_ID, settings);
}

export function packPlaneSegmentationParameters(
  id: string,
  {
    seed = 0,
    distanceThreshold = 0.1,
    maximumNormalAngleDegrees = 30
  }: GPUPointCloudPlaneSegmentationSettings
): Uint32Array {
  validateCapacity(id, 'seed', seed, 0, 0xffffffff);
  validateFiniteNumber(
    id,
    'distanceThreshold',
    distanceThreshold,
    PLANE_MINIMUM_SCALE,
    GPU_POINT_CLOUD_PLANE_SEGMENTATION_MAXIMUM_DISTANCE_THRESHOLD
  );
  validateFiniteNumber(id, 'maximumNormalAngleDegrees', maximumNormalAngleDegrees, 0, 90);
  const words = new Uint32Array(GPU_POINT_CLOUD_PLANE_SEGMENTATION_PARAMETER_LENGTH);
  const floatWords = new Float32Array(words.buffer);
  words[0] = seed;
  floatWords[1] = distanceThreshold;
  const angle = Math.fround(maximumNormalAngleDegrees);
  floatWords[2] = Math.sin((angle * Math.PI) / 180) ** 2;
  return words;
}
