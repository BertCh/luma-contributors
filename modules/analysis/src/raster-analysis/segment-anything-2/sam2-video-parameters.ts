// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity, validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {SAM2_EMBEDDING_STRIDE, SAM2_HIERA_TINY, type SAM2ModelShape} from './sam2-parameters';

export const SAM2_VIDEO_ID = 'video-segment-anything-2';
/** Tiny has seven trained spatial ages: a conditioning frame and six previous frames. */
export const SAM2_VIDEO_MAXIMUM_MEMORY_CAPACITY = 7;
export const SAM2_VIDEO_MEMORY_CHANNELS = 64;
export const SAM2_VIDEO_MEMORY_DEPTH = 4;
export const SAM2_VIDEO_STATE_LENGTH = 3;
export const SAM2_VIDEO_PARAMETER_LENGTH = 3;
/** Trained pointer horizon. A caller who supplies no video length uses this horizon. */
export const SAM2_VIDEO_MAXIMUM_POINTER_FRAMES = 16;
const MAXIMUM_UINT32 = 0xffffffff;

export function validateSAM2VideoInputMode(
  id: string,
  stage: 'initialize' | 'track',
  inputMode: string
) {
  validateRequirement(
    id,
    inputMode === 'decoder' || inputMode === 'binary-mask',
    "inputMode must be 'decoder' or 'binary-mask'"
  );
  validateRequirement(
    id,
    inputMode !== 'binary-mask' || stage === 'initialize',
    'inputMode binary-mask requires stage initialize'
  );
}

/** Packs [frameIndex, objectId, totalVideoFrames]. Zero length denotes an open-ended stream. */
export function getSAM2VideoFrameParameterValues(
  frameIndex: number,
  objectId: number,
  totalVideoFrames = 0
) {
  validateCapacity(SAM2_VIDEO_ID, 'frameIndex', frameIndex, 0, MAXIMUM_UINT32);
  validateCapacity(SAM2_VIDEO_ID, 'objectId', objectId, 0, MAXIMUM_UINT32 - 1);
  validateCapacity(SAM2_VIDEO_ID, 'totalVideoFrames', totalVideoFrames, 0, MAXIMUM_UINT32);
  return Uint32Array.of(frameIndex, objectId, totalVideoFrames);
}

export function getSAM2VideoMemoryLayout(
  memoryCapacity: number,
  model: SAM2ModelShape,
  memoryChannels: number
) {
  const side = model.imageSize / SAM2_EMBEDDING_STRIDE;
  const spatialLength = side ** 2 * memoryChannels;
  const slotLength = spatialLength + model.channels;
  return {side, spatialLength, slotLength, memoryLength: memoryCapacity * slotLength};
}

/** Exact scalar lengths of the caller-owned Tiny video bank and its state. */
export function getSAM2VideoMemorySizes(memoryCapacity = SAM2_VIDEO_MAXIMUM_MEMORY_CAPACITY) {
  validateCapacity(
    SAM2_VIDEO_ID,
    'memoryCapacity',
    memoryCapacity,
    1,
    SAM2_VIDEO_MAXIMUM_MEMORY_CAPACITY
  );
  const {memoryLength} = getSAM2VideoMemoryLayout(
    memoryCapacity,
    SAM2_HIERA_TINY,
    SAM2_VIDEO_MEMORY_CHANNELS
  );
  return {memory: memoryLength, memoryState: SAM2_VIDEO_STATE_LENGTH};
}
