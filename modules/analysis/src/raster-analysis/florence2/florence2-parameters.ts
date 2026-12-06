// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const FLORENCE2_ID = 'florence2';
// Keep early vision activations and attention tiles within portable GPU storage limits.
export const FLORENCE2_MAXIMUM_IMAGE_SIZE = 768;
export const FLORENCE2_MAXIMUM_POSITION_COUNT = 1024;
export const FLORENCE2_MAXIMUM_VOCABULARY_SIZE = 65536;
// A base-model shard is 24 MiB, below WebGPU's 128 MiB portable binding size.
export const FLORENCE2_EMBEDDING_SHARD_ROWS = 8192;
const MAXIMUM_WIDTH = 1024;
const MAXIMUM_FEED_FORWARD_WIDTH = 4096;
const MAXIMUM_VISION_STAGES = 4;
const MAXIMUM_VISION_STAGE_DEPTH = 9;
const MAXIMUM_TEXT_LAYER_COUNT = 6;
const MAXIMUM_WINDOW_SIZE = 12;
const MAXIMUM_IMAGE_POSITION_COUNT = 50;

export type Florence2VisionStage = Readonly<{
  width: number;
  headCount: number;
  groupCount: number;
  depth: number;
  patchSize: number;
  patchStride: number;
  patchPadding: number;
  patchPrenorm: boolean;
}>;

/** The single-image Florence-2-base architecture and smaller configurations of the same model. */
export type Florence2Model = Readonly<{
  visionStages: readonly Florence2VisionStage[];
  windowSize: number;
  imagePositionCount: number;
  width: number;
  vocabularySize: number;
  positionCount: number;
  encoderHeadCount: number;
  decoderHeadCount: number;
  encoderLayerCount: number;
  decoderLayerCount: number;
  encoderFeedForwardWidth: number;
  decoderFeedForwardWidth: number;
}>;

export const FLORENCE2_BASE_MODEL: Florence2Model = Object.freeze({
  visionStages: Object.freeze([
    Object.freeze({
      width: 128,
      headCount: 4,
      groupCount: 4,
      depth: 1,
      patchSize: 7,
      patchStride: 4,
      patchPadding: 3,
      patchPrenorm: false
    }),
    Object.freeze({
      width: 256,
      headCount: 8,
      groupCount: 8,
      depth: 1,
      patchSize: 3,
      patchStride: 2,
      patchPadding: 1,
      patchPrenorm: true
    }),
    Object.freeze({
      width: 512,
      headCount: 16,
      groupCount: 16,
      depth: 9,
      patchSize: 3,
      patchStride: 2,
      patchPadding: 1,
      patchPrenorm: true
    }),
    Object.freeze({
      width: 1024,
      headCount: 32,
      groupCount: 32,
      depth: 1,
      patchSize: 3,
      patchStride: 2,
      patchPadding: 1,
      patchPrenorm: true
    })
  ]),
  windowSize: 12,
  imagePositionCount: 50,
  width: 768,
  vocabularySize: 51289,
  positionCount: 1024,
  encoderHeadCount: 12,
  decoderHeadCount: 12,
  encoderLayerCount: 6,
  decoderLayerCount: 6,
  encoderFeedForwardWidth: 3072,
  decoderFeedForwardWidth: 3072
});

export function resolveFlorence2Model(id: string, supplied: Florence2Model): Florence2Model {
  const stages = supplied?.visionStages;
  validateRequirement(id, Array.isArray(stages), 'model.visionStages must be an array');
  validateCapacity(id, 'model.visionStages.length', stages.length, 1, MAXIMUM_VISION_STAGES);
  const model: Florence2Model = {
    ...captureConstructionFields(supplied, [
      'windowSize',
      'imagePositionCount',
      'width',
      'vocabularySize',
      'positionCount',
      'encoderHeadCount',
      'decoderHeadCount',
      'encoderLayerCount',
      'decoderLayerCount',
      'encoderFeedForwardWidth',
      'decoderFeedForwardWidth'
    ]),
    visionStages: Array.from(stages, (stage: Florence2VisionStage) =>
      captureConstructionFields(Object(stage) as Florence2VisionStage, [
        'width',
        'headCount',
        'groupCount',
        'depth',
        'patchSize',
        'patchStride',
        'patchPadding',
        'patchPrenorm'
      ])
    )
  };
  validateCapacity(id, 'model.windowSize', model.windowSize, 1, MAXIMUM_WINDOW_SIZE);
  validateCapacity(
    id,
    'model.imagePositionCount',
    model.imagePositionCount,
    1,
    MAXIMUM_IMAGE_POSITION_COUNT
  );
  validateCapacity(id, 'model.width', model.width, 2, MAXIMUM_WIDTH);
  validateCapacity(
    id,
    'model.vocabularySize',
    model.vocabularySize,
    3,
    FLORENCE2_MAXIMUM_VOCABULARY_SIZE
  );
  validateCapacity(
    id,
    'model.positionCount',
    model.positionCount,
    1,
    FLORENCE2_MAXIMUM_POSITION_COUNT
  );
  for (const side of ['encoder', 'decoder'] as const) {
    const headCount = model[`${side}HeadCount`];
    validateCapacity(id, `model.${side}HeadCount`, headCount, 1, model.width);
    validateRequirement(
      id,
      model.width % headCount === 0,
      `model.${side}HeadCount must divide model.width (${model.width})`
    );
    validateCapacity(
      id,
      `model.${side}LayerCount`,
      model[`${side}LayerCount`],
      1,
      MAXIMUM_TEXT_LAYER_COUNT
    );
    validateCapacity(
      id,
      `model.${side}FeedForwardWidth`,
      model[`${side}FeedForwardWidth`],
      1,
      MAXIMUM_FEED_FORWARD_WIDTH
    );
  }
  model.visionStages.forEach((stage, index) => {
    const name = `model.visionStages[${index}]`;
    validateCapacity(id, `${name}.width`, stage.width, 2, MAXIMUM_WIDTH);
    for (const field of ['headCount', 'groupCount'] as const) {
      validateCapacity(id, `${name}.${field}`, stage[field], 1, stage.width);
      validateRequirement(
        id,
        stage.width % stage[field] === 0,
        `${name}.${field} must divide width (${stage.width})`
      );
    }
    validateCapacity(id, `${name}.depth`, stage.depth, 1, MAXIMUM_VISION_STAGE_DEPTH);
    validateCapacity(id, `${name}.patchSize`, stage.patchSize, 1, 7);
    validateCapacity(id, `${name}.patchStride`, stage.patchStride, 1, 4);
    validateCapacity(id, `${name}.patchPadding`, stage.patchPadding, 0, 3);
    validateRequirement(
      id,
      typeof stage.patchPrenorm === 'boolean' && (index > 0 || !stage.patchPrenorm),
      `${name}.patchPrenorm must be boolean and false for the first patch embedding`
    );
  });
  validateRequirement(
    id,
    model.visionStages.at(-1)!.width % 2 === 0,
    'model final vision width must be even for separable position embeddings'
  );
  return model;
}

export function resolveFlorence2ImageShape(id: string, model: Florence2Model, imageSize: number) {
  validateCapacity(id, 'imageSize', imageSize, 1, FLORENCE2_MAXIMUM_IMAGE_SIZE);
  let size = imageSize;
  const stageSizes = model.visionStages.map((stage, index) => {
    size = Math.floor((size + 2 * stage.patchPadding - stage.patchSize) / stage.patchStride) + 1;
    validateCapacity(
      id,
      `imageSize at vision stage ${index}`,
      size,
      1,
      FLORENCE2_MAXIMUM_IMAGE_SIZE
    );
    return size;
  });
  validateCapacity(id, 'imageSize final feature axis', size, 1, model.imagePositionCount);
  return {stageSizes, imageTokenCount: size ** 2 + 1};
}

/** Returns the number of rows in the caller-owned encoder memory. */
export function getFlorence2MemoryRowCount(
  imageSize: number,
  promptTokenCount: number,
  model = FLORENCE2_BASE_MODEL
): number {
  const resolved = resolveFlorence2Model(FLORENCE2_ID, model);
  validateCapacity(
    FLORENCE2_ID,
    'promptTokens.length',
    promptTokenCount,
    1,
    resolved.positionCount
  );
  const {imageTokenCount} = resolveFlorence2ImageShape(FLORENCE2_ID, resolved, imageSize);
  const memoryRowCount = imageTokenCount + promptTokenCount;
  validateCapacity(
    FLORENCE2_ID,
    'encoder memory row count',
    memoryRowCount,
    1,
    resolved.positionCount
  );
  return memoryRowCount;
}
