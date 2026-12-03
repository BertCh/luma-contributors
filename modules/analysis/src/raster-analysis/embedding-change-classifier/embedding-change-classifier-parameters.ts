// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUDenseNetworkLayout} from '../../analysis-core/dense-network/index';
import {planDenseNetworkLayout} from '../../analysis-core/dense-network/dense-network-parameters';
import {FIXED_POINT_WORD_COUNT} from '../../analysis-core/kernels/fixed-point-accumulator';
import {
  validateCapacity,
  validateMaximumCount
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {MAXIMUM_RASTER_EMBEDDING_DIMENSIONS} from '../raster-embeddings/raster-embedding-common';

export const EMBEDDING_CHANGE_CLASSIFIER_ID = 'raster-embedding-change-classifier';

/** Keeps each pixel column within 4 MiB and pixel counts exact in float32. */
export const MAXIMUM_EMBEDDING_CHANGE_PIXEL_COUNT = 1_048_576;
/** Keeps the published Otsu implementation's moments exact: 65536 * 255 < 2^24. */
export const MAXIMUM_COSINE_OTSU_PIXEL_COUNT = 65_536;
/** Four feature blocks must fit the dense network's 1024-channel input. */
export const MAXIMUM_LEARNED_EMBEDDING_CHANGE_DIMENSIONS = 256;
/** Bounds row-local argmax and softmax loops. Index zero is the unchanged class. */
export const MAXIMUM_EMBEDDING_CHANGE_CLASS_COUNT = 16;
/** Keeps the optional hidden layer small. */
export const MAXIMUM_EMBEDDING_CHANGE_HIDDEN_WIDTH = 32;
/** Bounds the labelled-pixel gather and class-by-example fit. */
export const MAXIMUM_EMBEDDING_CHANGE_TRAINING_ROW_COUNT = 4096;
/** Keeps both the learned head and feature materialization within their mobile-sized scratch budget. */
export const MAXIMUM_LEARNED_EMBEDDING_CHANGE_SCRATCH_BYTES = 128 * 1024 * 1024;
/** Bounds the Otsu scan and matches the histogram's local bin capacity. */
export const EMBEDDING_CHANGE_HISTOGRAM_BIN_COUNT = 256;
/** Bounds zone reduction scratch and per-zone outputs. */
export const MAXIMUM_EMBEDDING_CHANGE_ZONE_COUNT = 65_536;
/** Total scratch for the published two-array mean reduction. */
export const EMBEDDING_CHANGE_ZONE_SCRATCH_BYTES = 8 * 1024 * 1024;
/** Keeps fit products (up to 2^30), 4096-row sums and squared centroid norms finite. */
export const MAXIMUM_EMBEDDING_CHANGE_FIT_COMPONENT_MAGNITUDE = 2 ** 15;

/**
 * Returns the packed float32 weight and bias layout of a linear or single-hidden-layer ReLU head.
 * The input is four contiguous blocks of `dimensions` features. The output has one logit per
 * class, with unchanged at index zero. Each layer stores input-major weights followed by biases.
 */
export function getGPURasterEmbeddingChangeClassifierLayout(
  dimensions: number,
  classCount: number,
  hiddenWidth?: number
): GPUDenseNetworkLayout {
  return planEmbeddingChangeClassifierHead(
    EMBEDDING_CHANGE_CLASSIFIER_ID,
    dimensions,
    classCount,
    hiddenWidth
  );
}

/** Validate the route's dimension limit and return the dense layout for a learned head. */
export function planEmbeddingChangeModel(
  id: string,
  dimensions: number,
  classCount?: number,
  hiddenWidth?: number
): GPUDenseNetworkLayout | undefined {
  if (classCount === undefined) {
    validateCapacity(id, 'dimensions', dimensions, 1, MAXIMUM_RASTER_EMBEDDING_DIMENSIONS);
    return undefined;
  }
  return planEmbeddingChangeClassifierHead(id, dimensions, classCount, hiddenWidth);
}

function planEmbeddingChangeClassifierHead(
  id: string,
  dimensions: number,
  classCount: number,
  hiddenWidth?: number
): GPUDenseNetworkLayout {
  validateCapacity(id, 'dimensions', dimensions, 1, MAXIMUM_LEARNED_EMBEDDING_CHANGE_DIMENSIONS);
  validateCapacity(id, 'classCount', classCount, 2, MAXIMUM_EMBEDDING_CHANGE_CLASS_COUNT);
  if (hiddenWidth !== undefined) {
    validateCapacity(
      id,
      'model.hiddenWidth',
      hiddenWidth,
      1,
      MAXIMUM_EMBEDDING_CHANGE_HIDDEN_WIDTH
    );
  }
  return planDenseNetworkLayout(id, 4 * dimensions, [
    ...(hiddenWidth === undefined ? [] : [{width: hiddenWidth, activation: 'relu' as const}]),
    {width: classCount}
  ]);
}

/** Names and lengths of the scratch allocations made by the learned path and dense network. */
export function planEmbeddingChangeScratch(
  id: string,
  pixelCount: number,
  layout: GPUDenseNetworkLayout,
  trainingRowCount: number
): Record<string, number> {
  const {inputWidth, outputWidth, parameterCount, layers} = layout;
  const scratch: Record<string, number> = {
    'paired features': pixelCount * inputWidth,
    'usable pixels': pixelCount,
    'dense controls': 2 * layers.length + 1,
    'dense logits': pixelCount * outputWidth,
    'dense certificate': 1,
    ...(trainingRowCount
      ? {
          'fit class sums': outputWidth * (inputWidth + 1) * FIXED_POINT_WORD_COUNT,
          'fit parameters': parameterCount
        }
      : {})
  };
  // Each dense layer writes a matrix product. Hidden layers also write an activation buffer.
  for (const [layerIndex, {width}] of layers.entries()) {
    scratch[`dense layer ${layerIndex} product`] = pixelCount * width;
    if (layerIndex < layers.length - 1) {
      scratch[`dense layer ${layerIndex} activation`] = pixelCount * width;
    }
  }
  const scratchByteLength = Object.values(scratch).reduce((total, length) => total + length * 4, 0);
  validateMaximumCount(
    id,
    'pixelCount, dimensions, classCount, model.hiddenWidth and trainingRowCount scratchByteLength',
    scratchByteLength,
    MAXIMUM_LEARNED_EMBEDDING_CHANGE_SCRATCH_BYTES
  );
  return scratch;
}
