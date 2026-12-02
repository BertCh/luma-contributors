// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity, validateRequirement} from '@luma-contributors/analysis/analysis-core';

/** The checkpoint was trained with a 1024-pixel square model canvas. */
export const MOBILE_SAM_MAXIMUM_IMAGE_SIZE = 1024;
/** Sparse decoder attention accepts at most 32 points and one box per prompt set. */
export const MOBILE_SAM_MAXIMUM_POINTS = 32;
/** The fixed stem and patch-merging schedule puts one embedding row at each 16×16 patch. */
export const MOBILE_SAM_PATCH_SIZE = 16;
export const MOBILE_SAM_MASK_TOKEN_COUNT = 4;
export const MOBILE_SAM_ID = 'image-segment-anything';

/** Bounds the number of graph nodes constructed before the exact command budget check. */
const MAXIMUM_STAGE_DEPTH = 32;
/** One attention workgroup lane per value channel. */
export const MOBILE_SAM_ATTENTION_LANES = 64;
/** TinyViT bias tables are bounded by the largest checkpoint window. */
const MAXIMUM_WINDOW_SIZE = 14;
/** Each norm row is bounded, and all published tensor indexes fit within uint32. */
const MAXIMUM_NORMALIZATION_WIDTH = 1024;
/** Architecture variant widths are bounded independently of the total parameter size. */
const MAXIMUM_FEED_FORWARD_WIDTH = 16384;

export type MobileSAMStage = {
  channels: number;
  depth: number;
  heads: number;
  window: number;
};

export type MobileSAMConfiguration = {
  /** Square padded model canvas, a multiple of 16. */
  imageSize: number;
  /** Stage zero uses MBConv. Stages one through three use window attention. */
  stages: readonly [MobileSAMStage, MobileSAMStage, MobileSAMStage, MobileSAMStage];
  embeddingChannels: number;
  decoderHeads: number;
  decoderDepth: number;
  decoderFeedForwardChannels: number;
};

export const MOBILE_SAM_CONFIGURATION: Readonly<MobileSAMConfiguration> = Object.freeze({
  imageSize: 1024,
  stages: Object.freeze([
    Object.freeze({channels: 64, depth: 2, heads: 2, window: 7}),
    Object.freeze({channels: 128, depth: 2, heads: 4, window: 7}),
    Object.freeze({channels: 160, depth: 6, heads: 5, window: 14}),
    Object.freeze({channels: 320, depth: 2, heads: 10, window: 7})
  ] as const),
  embeddingChannels: 256,
  decoderHeads: 8,
  decoderDepth: 2,
  decoderFeedForwardChannels: 2048
});

export function captureMobileSAMConfiguration(
  id: string,
  configuration: MobileSAMConfiguration = MOBILE_SAM_CONFIGURATION
): MobileSAMConfiguration {
  validateRequirement(
    id,
    Boolean(configuration),
    'configuration must define the MobileSAM architecture'
  );
  const {
    imageSize,
    embeddingChannels,
    decoderHeads,
    decoderDepth,
    decoderFeedForwardChannels,
    stages
  } = configuration;
  validateCapacity(
    id,
    'configuration.imageSize',
    imageSize,
    MOBILE_SAM_PATCH_SIZE,
    MOBILE_SAM_MAXIMUM_IMAGE_SIZE
  );
  validateRequirement(
    id,
    imageSize % MOBILE_SAM_PATCH_SIZE === 0,
    'configuration.imageSize must be a multiple of 16'
  );
  validateCapacity(
    id,
    'configuration.embeddingChannels',
    embeddingChannels,
    8,
    MAXIMUM_NORMALIZATION_WIDTH
  );
  validateRequirement(
    id,
    embeddingChannels % 8 === 0,
    'configuration.embeddingChannels must be a multiple of 8'
  );
  validateCapacity(id, 'configuration.decoderHeads', decoderHeads, 1, MAXIMUM_NORMALIZATION_WIDTH);
  validateRequirement(
    id,
    embeddingChannels % (2 * decoderHeads) === 0 &&
      embeddingChannels / decoderHeads <= MOBILE_SAM_ATTENTION_LANES,
    'configuration.decoderHeads must divide half the embedding width and give at most 64 channels per head'
  );
  validateCapacity(id, 'configuration.decoderDepth', decoderDepth, 1, MAXIMUM_STAGE_DEPTH);
  validateCapacity(
    id,
    'configuration.decoderFeedForwardChannels',
    decoderFeedForwardChannels,
    1,
    MAXIMUM_FEED_FORWARD_WIDTH
  );
  validateRequirement(
    id,
    Array.isArray(stages) && stages.length === 4,
    'configuration.stages must contain exactly four stages'
  );
  const captureStage = (index: 0 | 1 | 2 | 3) => {
    const stage = stages[index];
    const prefix = `configuration.stages[${index}]`;
    validateRequirement(id, Boolean(stage), `${prefix} must define a TinyViT stage`);
    const {channels, depth, heads, window} = stage;
    validateCapacity(id, `${prefix}.channels`, channels, 2, MAXIMUM_NORMALIZATION_WIDTH);
    validateCapacity(id, `${prefix}.depth`, depth, 1, MAXIMUM_STAGE_DEPTH);
    if (index === 0) {
      validateRequirement(id, channels % 2 === 0, `${prefix}.channels must be even for the stem`);
    } else {
      validateCapacity(id, `${prefix}.heads`, heads, 1, MAXIMUM_NORMALIZATION_WIDTH);
      validateRequirement(
        id,
        channels % heads === 0 && channels / heads <= MOBILE_SAM_ATTENTION_LANES,
        `${prefix}.heads must divide channels and give at most 64 channels per head`
      );
      validateCapacity(id, `${prefix}.window`, window, 1, MAXIMUM_WINDOW_SIZE);
    }
    return {channels, depth, heads, window};
  };
  return {
    imageSize,
    embeddingChannels,
    decoderHeads,
    decoderDepth,
    decoderFeedForwardChannels,
    stages: [captureStage(0), captureStage(1), captureStage(2), captureStage(3)]
  };
}

export function resolveMobileSAMGrid(id: string, width: number, height: number, imageSize: number) {
  validateCapacity(id, 'grid.width', width, 1, MOBILE_SAM_MAXIMUM_IMAGE_SIZE);
  validateCapacity(id, 'grid.height', height, 1, MOBILE_SAM_MAXIMUM_IMAGE_SIZE);
  const scale = imageSize / Math.max(width, height);
  return {
    width,
    height,
    resizedWidth: Math.max(1, Math.round(width * scale)),
    resizedHeight: Math.max(1, Math.round(height * scale)),
    imageSize
  };
}

export type MobileSAMGrid = ReturnType<typeof resolveMobileSAMGrid>;

/** Fixed caller-owned sizes, lengths in scalars unless marked as a side. */
export function getMobileSAMOutputSizes(
  grid: {width: number; height: number},
  pointCount: number,
  box: boolean,
  multimask: boolean,
  configuration?: MobileSAMConfiguration
) {
  const model = captureMobileSAMConfiguration(MOBILE_SAM_ID, configuration);
  resolveMobileSAMGrid(MOBILE_SAM_ID, grid.width, grid.height, model.imageSize);
  validateCapacity(MOBILE_SAM_ID, 'pointCount', pointCount, 0, MOBILE_SAM_MAXIMUM_POINTS);
  return getMobileSAMOutputSizesForModel(grid, pointCount, box, multimask, model);
}

export function getMobileSAMOutputSizesForModel(
  grid: {width: number; height: number},
  pointCount: number,
  box: boolean,
  multimask: boolean,
  model: MobileSAMConfiguration
) {
  const embeddingSide = model.imageSize / MOBILE_SAM_PATCH_SIZE;
  const lowResolutionSide = embeddingSide * 4;
  const maskCount = multimask ? MOBILE_SAM_MASK_TOKEN_COUNT - 1 : 1;
  return {
    embeddingSide,
    embedding: embeddingSide ** 2 * model.embeddingChannels,
    promptEmbedding:
      (1 + MOBILE_SAM_MASK_TOKEN_COUNT + pointCount + (box ? 2 : Number(pointCount > 0))) *
      model.embeddingChannels,
    lowResolutionSide,
    lowResolutionLogits: maskCount * lowResolutionSide ** 2,
    maskLogits: maskCount * grid.width * grid.height,
    iou: maskCount
  };
}
