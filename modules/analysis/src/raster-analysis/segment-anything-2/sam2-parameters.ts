// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity} from '@luma-contributors/analysis/analysis-core';

export const SAM2_ID = 'image-segment-anything-2';
/** Bounds the resize footprint and the original-grid mask storage. */
export const SAM2_MAXIMUM_GRID_SIDE = 4096;
/** Bounds the sparse cross-attention sequence and its storage. */
export const SAM2_MAXIMUM_POINTS = 64;
export const SAM2_PATCH_STRIDE = 4;
export const SAM2_EMBEDDING_STRIDE = 16;
export const SAM2_MASK_COUNT = 4;
/** Keeps the sum of absolute scaled products finite in a 32-wide decoder head. */
export const SAM2_DECODER_MAXIMUM_QUERY_KEY_MAGNITUDE = 1e18;

export type SAM2Grid = {width: number; height: number};

/** Internal shape so small synthetic graphs can exercise the same plans as the checkpoint. */
export type SAM2ModelShape = {
  imageSize: number;
  firstChannels: number;
  firstHeads: number;
  stageDepths: readonly [number, number, number, number];
  windowSizes: readonly [number, number, number, number];
  globalBlocks: readonly number[];
  positionSide: number;
  channels: number;
  decoderHeads: number;
  decoderDepth: number;
  maskInputChannels: number;
};

export const SAM2_HIERA_TINY: SAM2ModelShape = {
  imageSize: 1024,
  firstChannels: 96,
  firstHeads: 1,
  stageDepths: [1, 2, 7, 2],
  windowSizes: [8, 4, 14, 7],
  globalBlocks: [5, 7, 9],
  positionSide: 7,
  channels: 256,
  decoderHeads: 8,
  decoderDepth: 2,
  maskInputChannels: 16
};

export function resolveSAM2Grid(id: string, grid: SAM2Grid): SAM2Grid {
  const width = grid?.width;
  const height = grid?.height;
  validateCapacity(id, 'grid.width', width, 1, SAM2_MAXIMUM_GRID_SIDE);
  validateCapacity(id, 'grid.height', height, 1, SAM2_MAXIMUM_GRID_SIDE);
  return {width, height};
}

export function getSAM2FeatureSizes(model: SAM2ModelShape) {
  const embeddingSide = model.imageSize / SAM2_EMBEDDING_STRIDE;
  return {
    embedding: embeddingSide ** 2 * model.channels,
    highResolutionFeatures: [
      (4 * embeddingSide) ** 2 * (model.channels / 8),
      (2 * embeddingSide) ** 2 * (model.channels / 4)
    ] as const
  };
}

export function getSAM2OutputSizesForModel(
  {width, height}: SAM2Grid,
  multimask: boolean,
  model: SAM2ModelShape
) {
  const maskCount = multimask ? 3 : 1;
  return {
    ...getSAM2FeatureSizes(model),
    lowResolutionLogits: maskCount * (model.imageSize / SAM2_PATCH_STRIDE) ** 2,
    maskLogits: maskCount * width * height,
    iou: maskCount,
    objectScoreLogit: 1
  };
}

/** Exact scalar view lengths for the native image-mode checkpoint and the requested mask count. */
export function getSAM2OutputSizes(grid: SAM2Grid, multimask = true) {
  return getSAM2OutputSizesForModel(resolveSAM2Grid(SAM2_ID, grid), multimask, SAM2_HIERA_TINY);
}
