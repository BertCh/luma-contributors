// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '@luma-contributors/analysis/analysis-core';

export const PLACE_RECOGNITION_ID = 'place-recognition';
export const GPU_PLACE_RECOGNITION_PARAMETER_WORD_COUNT = 3;
export const GPU_PLACE_RECOGNITION_DATABASE_STATE_WORD_COUNT = 5;

// Bound per-channel pooling to at most 64 patches per lane and accommodate 64 x 64 grids.
export const MAXIMUM_PATCH_COUNT = 4096;
// Includes ViT-L features and bounds PCA to a 4 MiB float32 matrix.
export const MAXIMUM_EMBEDDING_WIDTH = 1024;
// The upstream exact search scans one tile per query invocation.
export const MAXIMUM_KEYFRAME_COUNT = 2048;
export const SEARCH_TILE_SIZE = 128;
// Bound the upstream insertion sort's per-candidate work.
export const MAXIMUM_RESULT_COUNT = 32;
export const PLACE_RECOGNITION_WORKGROUP_SIZE = 64;
export const MINIMUM_POWER = 1;
export const MAXIMUM_POWER = 16;
export const MISSING_DATABASE_SLOT = 0xffffffff;

export type GPUPlaceRecognitionSettings = {
  /** Exclude frames at age less than or equal to this uint32 window. Defaults to zero. */
  recentFrameWindow?: number;
  /** Query existing keyframes, then insert this frame if its source is certified. Defaults to true. */
  insertKeyframe?: boolean;
  /** GeM exponent in [1, 16]. Defaults to 3. Clear the database before changing it. */
  power?: number;
};

/** Pack one live uint32 parameter record for a caller-owned GPUParameterBuffer. */
export function getGPUPlaceRecognitionParameterValues(
  {recentFrameWindow = 0, insertKeyframe = true, power = 3}: GPUPlaceRecognitionSettings,
  id = PLACE_RECOGNITION_ID
): Uint32Array {
  validateCapacity(id, 'recentFrameWindow', recentFrameWindow, 0, 0xffffffff);
  validateRequirement(id, typeof insertKeyframe === 'boolean', 'insertKeyframe must be a boolean');
  validateFiniteNumber(id, 'power', power, MINIMUM_POWER, MAXIMUM_POWER);

  const words = new Uint32Array(GPU_PLACE_RECOGNITION_PARAMETER_WORD_COUNT);
  words.set([recentFrameWindow, Number(insertKeyframe)]);
  new Float32Array(words.buffer)[2] = power;
  return words;
}
