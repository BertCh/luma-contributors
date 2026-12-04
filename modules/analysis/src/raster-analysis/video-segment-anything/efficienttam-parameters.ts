// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity, validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';

export const VIDEO_SEGMENT_ANYTHING_ID = 'video-segment-anything';
// Bounds preprocessing buffers and the learned encoder's inference grid.
export const VIDEO_SEGMENT_ANYTHING_MAXIMUM_GRID_SIZE = 1024;
export const EFFICIENT_TAM_PATCH_SIZE = 16;
// The Ti checkpoint has seven learned spatial ages and accepts sixteen object pointers.
export const EFFICIENT_TAM_SPATIAL_HISTORY = 6;
export const EFFICIENT_TAM_POINTER_HISTORY = 15;
export const EFFICIENT_TAM_MEMORY_STATE_LENGTH = 3;
// Reverse history appends the last accepted uint32 frame index to the ring header.
const EFFICIENT_TAM_REVERSE_MEMORY_STATE_LENGTH = EFFICIENT_TAM_MEMORY_STATE_LENGTH + 1;
// Sparse prompts share the decoder's bounded token sequence.
export const EFFICIENT_TAM_MAXIMUM_POINTS = 32;
// MobileSAM's attention writes one channel per lane.
const MAXIMUM_CHANNELS_PER_HEAD = 64;

export type EfficientTAMDirection = 'forward' | 'reverse';

export function validateEfficientTAMDirection(id: string, direction: EfficientTAMDirection) {
  validateRequirement(
    id,
    direction === 'forward' || direction === 'reverse',
    "direction must be 'forward' or 'reverse'"
  );
}

export function getEfficientTAMMemoryStateLength(reverse: boolean) {
  return reverse ? EFFICIENT_TAM_REVERSE_MEMORY_STATE_LENGTH : EFFICIENT_TAM_MEMORY_STATE_LENGTH;
}

export type EfficientTAMConfiguration = {
  imageSize: number;
  encoderChannels: number;
  encoderHeads: number;
  encoderDepth: number;
  windowSize: number;
  windowLayers: readonly number[];
  embeddingChannels: number;
  decoderHeads: number;
  decoderDepth: number;
  memoryChannels: number;
  memoryDepth: number;
};

/** Published EfficientTAM-Ti 512×512 with ordinary rotary memory attention. */
export const EFFICIENT_TAM_CONFIGURATION: Readonly<EfficientTAMConfiguration> = Object.freeze({
  imageSize: 512,
  encoderChannels: 192,
  encoderHeads: 3,
  encoderDepth: 12,
  windowSize: 14,
  windowLayers: Object.freeze([0, 1, 3, 4, 6, 7, 9, 10]),
  embeddingChannels: 256,
  decoderHeads: 8,
  decoderDepth: 2,
  memoryChannels: 64,
  memoryDepth: 4
});

export function captureEfficientTAMConfiguration(
  id: string,
  input: EfficientTAMConfiguration = EFFICIENT_TAM_CONFIGURATION
) {
  validateRequirement(id, Boolean(input), 'configuration must supply the model dimensions');
  const model = captureConstructionFields(input, [
    'imageSize',
    'encoderChannels',
    'encoderHeads',
    'encoderDepth',
    'windowSize',
    'windowLayers',
    'embeddingChannels',
    'decoderHeads',
    'decoderDepth',
    'memoryChannels',
    'memoryDepth'
  ]);
  const maximum = EFFICIENT_TAM_CONFIGURATION;
  validateCapacity(
    id,
    'configuration.imageSize',
    model.imageSize,
    EFFICIENT_TAM_PATCH_SIZE,
    maximum.imageSize
  );
  validateRequirement(
    id,
    model.imageSize % EFFICIENT_TAM_PATCH_SIZE === 0,
    'configuration.imageSize must be divisible by 16'
  );
  validateCapacity(
    id,
    'configuration.encoderChannels',
    model.encoderChannels,
    4,
    maximum.encoderChannels
  );
  validateCapacity(id, 'configuration.encoderHeads', model.encoderHeads, 1, maximum.encoderHeads);
  validateRequirement(
    id,
    model.encoderChannels % model.encoderHeads === 0 &&
      model.encoderChannels / model.encoderHeads <= MAXIMUM_CHANNELS_PER_HEAD,
    'configuration.encoderChannels must be divisible by encoderHeads with at most 64 channels per head'
  );
  validateCapacity(id, 'configuration.encoderDepth', model.encoderDepth, 1, maximum.encoderDepth);
  validateCapacity(id, 'configuration.windowSize', model.windowSize, 1, maximum.windowSize);
  validateRequirement(
    id,
    Array.isArray(model.windowLayers) && model.windowLayers.length <= model.encoderDepth,
    'configuration.windowLayers must be an array with at most encoderDepth indices'
  );
  const windowLayers = [...model.windowLayers];
  for (const layer of windowLayers)
    validateCapacity(id, 'configuration.windowLayers index', layer, 0, model.encoderDepth - 2);
  validateRequirement(
    id,
    new Set(windowLayers).size === windowLayers.length,
    'configuration.windowLayers indices must be unique'
  );
  validateCapacity(
    id,
    'configuration.embeddingChannels',
    model.embeddingChannels,
    8,
    maximum.embeddingChannels
  );
  validateCapacity(id, 'configuration.decoderHeads', model.decoderHeads, 1, maximum.decoderHeads);
  validateRequirement(
    id,
    model.embeddingChannels % 8 === 0 &&
      model.embeddingChannels % (2 * model.decoderHeads) === 0 &&
      model.embeddingChannels / model.decoderHeads <= MAXIMUM_CHANNELS_PER_HEAD,
    'configuration.embeddingChannels must be divisible by 8 and twice decoderHeads, with at most 64 channels per head'
  );
  validateCapacity(id, 'configuration.decoderDepth', model.decoderDepth, 1, maximum.decoderDepth);
  validateCapacity(
    id,
    'configuration.memoryChannels',
    model.memoryChannels,
    4,
    maximum.memoryChannels
  );
  validateRequirement(
    id,
    model.memoryChannels % 4 === 0 &&
      model.embeddingChannels % model.memoryChannels === 0 &&
      model.memoryChannels < model.embeddingChannels,
    'configuration.memoryChannels must be divisible by 4 and a proper divisor of embeddingChannels'
  );
  validateCapacity(id, 'configuration.memoryDepth', model.memoryDepth, 1, maximum.memoryDepth);
  return {...model, windowLayers};
}

export function getEfficientTAMGrid(id: string, width: number, height: number) {
  validateCapacity(id, 'grid.width', width, 1, VIDEO_SEGMENT_ANYTHING_MAXIMUM_GRID_SIZE);
  validateCapacity(id, 'grid.height', height, 1, VIDEO_SEGMENT_ANYTHING_MAXIMUM_GRID_SIZE);
  return {width, height};
}

export function getEfficientTAMMemoryLayout(model: EfficientTAMConfiguration) {
  const side = model.imageSize / EFFICIENT_TAM_PATCH_SIZE;
  const spatialFrameLength = side ** 2 * model.memoryChannels;
  const pointerStart = (1 + EFFICIENT_TAM_SPATIAL_HISTORY) * spatialFrameLength;
  return {
    spatialFrameLength,
    pointerStart,
    memoryLength: pointerStart + (1 + EFFICIENT_TAM_POINTER_HISTORY) * model.embeddingChannels
  };
}

/** Exact lengths for the caller's packed views, in scalar rows. */
export function getGPUVideoSegmentAnythingOutputSizes(
  grid: {width: number; height: number},
  configuration?: EfficientTAMConfiguration,
  direction: EfficientTAMDirection = 'forward'
) {
  const id = VIDEO_SEGMENT_ANYTHING_ID;
  validateRequirement(id, Boolean(grid), 'grid must specify width and height');
  validateEfficientTAMDirection(id, direction);
  const model = captureEfficientTAMConfiguration(id, configuration);
  return getEfficientTAMOutputSizesForModel(
    getEfficientTAMGrid(id, grid.width, grid.height),
    model,
    direction === 'reverse'
  );
}

export function getEfficientTAMOutputSizesForModel(
  {width, height}: {width: number; height: number},
  model: EfficientTAMConfiguration,
  reverse = false
) {
  const {memoryLength} = getEfficientTAMMemoryLayout(model);
  return {
    memory: memoryLength,
    memoryState: getEfficientTAMMemoryStateLength(reverse),
    maskLogits: width * height,
    lowResolutionLogits: (model.imageSize / 4) ** 2,
    iou: 1,
    objectScoreLogit: 1,
    complete: 1
  };
}
