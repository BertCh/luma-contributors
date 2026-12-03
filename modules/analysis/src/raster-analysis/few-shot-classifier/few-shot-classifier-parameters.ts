// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  MAXIMUM_RASTER_EMBEDDING_DIMENSIONS,
  validateRasterEmbeddingShape
} from '../raster-embeddings/raster-embedding-common';
import {MAXIMUM_RASTER_EMBEDDING_KNN_CLASS_COUNT} from '../raster-embeddings/gpu-raster-embedding-knn-classifier';

/** Bounds the packed classifier and the full-raster suggestion sort. */
export const GPU_EMBEDDING_FEW_SHOT_MAXIMUM_PIXEL_COUNT = 2 ** 20;
/** Bounds exact cosine search and fits a sum of finite float32 values in nine uint32 words. */
export const GPU_EMBEDDING_FEW_SHOT_MAXIMUM_LABEL_CAPACITY = 1024;
/** Bounds one ordered metadata commit and the per-component delta pass. */
export const GPU_EMBEDDING_FEW_SHOT_MAXIMUM_EDIT_CAPACITY = 32;
/** Bounds the worst-case number of component comparisons in one exhaustive classification. */
export const GPU_EMBEDDING_FEW_SHOT_MAXIMUM_SEARCH_COMPONENT_COUNT = 2 ** 28;
/** uint32 words for the float32 temperature bits, edit count, and reset flag. */
export const GPU_EMBEDDING_FEW_SHOT_PARAMETER_LENGTH = 3;

export const FEW_SHOT_CLASSIFIER_ID = 'embedding-few-shot-classifier';
export const FEW_SHOT_SUM_WORD_COUNT = 9;
export const FEW_SHOT_DIRTY_CLASSES_WORD = 0;
export const FEW_SHOT_INVALID_COUNT_WORD = 1;
export const FEW_SHOT_CLASS_COUNTS_BASE = 2;

// Keep reciprocals normal in the softmax and avoid overflow for a cosine difference of two.
const MINIMUM_TEMPERATURE = 2 ** -126;
const MAXIMUM_TEMPERATURE = 2 ** 126;
export const FEW_SHOT_MINIMUM_TEMPERATURE_BITS = 0x00800000;
export const FEW_SHOT_MAXIMUM_TEMPERATURE_BITS = 0x7e800000;

/** Settings for one replay of the compiled classifier. */
export type GPUEmbeddingFewShotClassifierSettings = {
  /** Positive softmax temperature, default 0.1. */
  temperature?: number;
  /** Number of front entries presented in the edits and positions buffers, default 0. */
  editCount?: number;
  /** Start with empty memory before applying the batch, default false. */
  reset?: boolean;
};

/** Packs the replay record for a caller-owned uint32 GPUParameterBuffer. */
export function getGPUEmbeddingFewShotClassifierParameterValues(
  settings: GPUEmbeddingFewShotClassifierSettings = {}
): Uint32Array {
  const {temperature = 0.1, editCount = 0, reset = false} = settings;
  const roundedTemperature = Math.fround(temperature);
  validateFiniteNumber(FEW_SHOT_CLASSIFIER_ID, 'temperature', temperature);
  validateRequirement(
    FEW_SHOT_CLASSIFIER_ID,
    roundedTemperature >= MINIMUM_TEMPERATURE && roundedTemperature <= MAXIMUM_TEMPERATURE,
    'temperature must round to float32 in [2^-126, 2^126]'
  );
  validateCapacity(FEW_SHOT_CLASSIFIER_ID, 'editCount', editCount, 0, 0xffffffff);
  validateRequirement(FEW_SHOT_CLASSIFIER_ID, typeof reset === 'boolean', 'reset must be boolean');
  const parameters = new Uint32Array(GPU_EMBEDDING_FEW_SHOT_PARAMETER_LENGTH);
  new Float32Array(parameters.buffer)[0] = roundedTemperature;
  parameters[1] = editCount;
  parameters[2] = Number(reset);
  return parameters;
}

/** Returns the exact number of uint32 rows required in the opaque persistent state.words view. */
export function getGPUEmbeddingFewShotClassifierStateWordCount(
  pixelCount: number,
  dimensions: number,
  classCount: number,
  labelCapacity: number
): number {
  return getFewShotStateLayout(
    FEW_SHOT_CLASSIFIER_ID,
    pixelCount,
    dimensions,
    classCount,
    labelCapacity
  ).wordCount;
}

/** Validates stable addressing and returns the bases of the persistent state sections. @internal */
export function getFewShotStateLayout(
  id: string,
  pixelCount: number,
  dimensions: number,
  classCount: number,
  labelCapacity: number
) {
  validateCapacity(id, 'pixelCount', pixelCount, 1, GPU_EMBEDDING_FEW_SHOT_MAXIMUM_PIXEL_COUNT);
  validateRasterEmbeddingShape(id, pixelCount, dimensions, MAXIMUM_RASTER_EMBEDDING_DIMENSIONS);
  validateCapacity(id, 'classCount', classCount, 1, MAXIMUM_RASTER_EMBEDDING_KNN_CLASS_COUNT);
  validateCapacity(
    id,
    'labelCapacity',
    labelCapacity,
    1,
    GPU_EMBEDDING_FEW_SHOT_MAXIMUM_LABEL_CAPACITY
  );
  const sumsBase = FEW_SHOT_CLASS_COUNTS_BASE + classCount;
  const slotPixelsBase = sumsBase + classCount * dimensions * FEW_SHOT_SUM_WORD_COUNT;
  const pixelOccupancyBase = slotPixelsBase + labelCapacity;
  return {
    sumsBase,
    slotPixelsBase,
    pixelOccupancyBase,
    wordCount: pixelOccupancyBase + pixelCount
  };
}

/** Packs the inverse linear transform and the high and residual words of both origins. @internal */
export function getFewShotInverseAffine(id: string, grid: GPURasterMetadata): Float32Array {
  const {affine} = grid;
  validateRequirement(
    id,
    affine.length === 6 && affine.every(Number.isFinite),
    'grid.affine must have six finite coefficients'
  );
  const [columnX, rowX, originX, columnY, rowY, originY] = affine;
  const determinant = columnX * rowY - rowX * columnY;
  validateRequirement(
    id,
    determinant !== 0 && Number.isFinite(determinant),
    'grid.affine must have a finite nonzero determinant'
  );
  const originXHigh = Math.fround(originX);
  const originYHigh = Math.fround(originY);
  const inverse = Float32Array.of(
    rowY / determinant,
    -rowX / determinant,
    -columnY / determinant,
    columnX / determinant,
    originXHigh,
    originYHigh,
    originX - originXHigh,
    originY - originYHigh
  );
  validateRequirement(
    id,
    inverse.every(Number.isFinite) &&
      inverse[0] * inverse[3] !== inverse[1] * inverse[2] &&
      inverse.subarray(0, 4).every(value => value === 0 || Math.abs(value) >= 2 ** -126),
    'grid.affine inverse must have a nonsingular normal float32 linear part and finite float32 origin'
  );
  return inverse;
}
