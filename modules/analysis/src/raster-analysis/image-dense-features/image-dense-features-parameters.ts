// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateCommandNodeBudget,
  validateMaximumCount,
  validateRequirement
} from '@luma-contributors/analysis/analysis-core';
import {
  DEPTH_STORAGE_ALIGNMENT_BYTES,
  DEPTH_WORD_BYTES,
  getDepthElementCount
} from '../monocular-depth/monocular-depth-parameters';

export const IMAGE_DENSE_FEATURES_MAXIMUM_INPUT_SIZE = 512;
export const IMAGE_DENSE_FEATURES_DEFAULT_WEIGHT_BUFFER_BYTES = 32 * 1024 * 1024;
export const IMAGE_DENSE_FEATURES_ID = 'image-dense-features';
// Linear shader addresses and dispatch indices are uint32.
export const MAXIMUM_IMAGE_DENSE_FEATURES_INDEX = 0xffffffff;
// The encoder uses 11 commands per block, plus the fixed image and publishing stages.
const COMMANDS_PER_BLOCK = 11;
const MAXIMUM_FIXED_COMMANDS = 13;
const ALIGNMENT = DEPTH_STORAGE_ALIGNMENT_BYTES / DEPTH_WORD_BYTES;

type ImageDenseFeaturesPosition =
  | {
      variant: 'dinov2';
      /** Side of the square learned positional table, in patches. Defaults to 37. */
      positionGridSize?: number;
      /** Use 'antialiased' for the released DINOv2 register checkpoint. Defaults to 'legacy'. */
      positionInterpolation?: 'legacy' | 'bicubic' | 'antialiased';
    }
  | {
      variant?: 'dinov3';
    };

export type ImageDenseFeaturesModel = ImageDenseFeaturesPosition & {
  /** Nonoverlapping square RGB patch edge. Defaults to 16. */
  patchSize?: number;
  /** Width of a token. Defaults to 384. */
  embeddingWidth?: number;
  /** Number of attention heads. Defaults to 6. */
  headCount?: number;
  /** Number of encoder blocks. Defaults to 12. */
  blockCount?: number;
  /** Number of register tokens after CLS. Defaults to 4 for DINOv3 and 0 for DINOv2. */
  registerCount?: number;
};

export const IMAGE_DENSE_FEATURES_SMALL_MODEL = Object.freeze({
  variant: 'dinov3',
  patchSize: 16,
  embeddingWidth: 384,
  headCount: 6,
  blockCount: 12,
  registerCount: 4
} as const satisfies ImageDenseFeaturesModel);

/** DINOv2 ViT-S/14 encoder topology from the Apache-2.0 Depth Anything V2 Small checkpoint. */
export const IMAGE_DENSE_FEATURES_DEPTH_ANYTHING_SMALL_MODEL = Object.freeze({
  ...IMAGE_DENSE_FEATURES_SMALL_MODEL,
  variant: 'dinov2',
  patchSize: 14,
  registerCount: 0,
  positionGridSize: 37,
  positionInterpolation: 'legacy'
} as const satisfies ImageDenseFeaturesModel);

export type ImageDenseFeaturesWeightTensor = {
  readonly buffer: number;
  /** Offset in float32 words from the start of this shard view. */
  readonly offset: number;
  readonly shape: readonly number[];
};

export type ImageDenseFeaturesWeightLayout = {
  readonly maximumBufferBytes: number;
  /** Length of each packed shard in float32 words including alignment. */
  readonly bufferLengths: readonly number[];
  readonly tensors: Readonly<Record<string, ImageDenseFeaturesWeightTensor>>;
};

/**
 * Plan canonical, 256-byte-aligned float32 weight shards; matrix weights use [input, output].
 * Patch matrix rows are flattened in channel, patch row, patch column order.
 */
export function getImageDenseFeaturesWeightLayout(
  model: ImageDenseFeaturesModel = IMAGE_DENSE_FEATURES_SMALL_MODEL,
  maximumBufferBytes = IMAGE_DENSE_FEATURES_DEFAULT_WEIGHT_BUFFER_BYTES
): ImageDenseFeaturesWeightLayout {
  return planImageDenseFeaturesWeights(
    IMAGE_DENSE_FEATURES_ID,
    resolveImageDenseFeaturesModel(IMAGE_DENSE_FEATURES_ID, model),
    maximumBufferBytes
  );
}

export function resolveImageDenseFeaturesModel(id: string, model: ImageDenseFeaturesModel) {
  const suppliedVariant = model.variant;
  const variant = suppliedVariant ?? 'dinov3';
  const {
    patchSize = IMAGE_DENSE_FEATURES_SMALL_MODEL.patchSize,
    embeddingWidth = IMAGE_DENSE_FEATURES_SMALL_MODEL.embeddingWidth,
    headCount = IMAGE_DENSE_FEATURES_SMALL_MODEL.headCount,
    blockCount = IMAGE_DENSE_FEATURES_SMALL_MODEL.blockCount,
    registerCount = variant === 'dinov3' ? IMAGE_DENSE_FEATURES_SMALL_MODEL.registerCount : 0
  } = model;
  const positionGridSize = suppliedVariant === 'dinov2' ? (model.positionGridSize ?? 37) : 0;
  const positionInterpolation =
    suppliedVariant === 'dinov2' ? (model.positionInterpolation ?? 'legacy') : 'bicubic';
  validateRequirement(
    id,
    variant === 'dinov2' || variant === 'dinov3',
    "model.variant must be 'dinov2' or 'dinov3'"
  );
  validateCapacity(
    id,
    'model.patchSize',
    patchSize,
    1,
    Math.floor(Math.sqrt(MAXIMUM_IMAGE_DENSE_FEATURES_INDEX / 3))
  );
  validateCapacity(id, 'model.embeddingWidth', embeddingWidth);
  validateCapacity(id, 'model.headCount', headCount, 1, embeddingWidth);
  validateCapacity(id, 'model.blockCount', blockCount);
  validateCapacity(
    id,
    'model.registerCount',
    registerCount,
    0,
    MAXIMUM_IMAGE_DENSE_FEATURES_INDEX - 2
  );
  validateCommandNodeBudget(id, COMMANDS_PER_BLOCK * blockCount + MAXIMUM_FIXED_COMMANDS);
  const headWidth = embeddingWidth / headCount;
  validateRequirement(
    id,
    Number.isInteger(headWidth),
    'model.embeddingWidth must be divisible by model.headCount'
  );
  if (variant === 'dinov3') {
    validateRequirement(
      id,
      headWidth % 4 === 0,
      'model.embeddingWidth / model.headCount must be a multiple of 4 for DINOv3 RoPE'
    );
  } else {
    validateCapacity(id, 'model.positionGridSize', positionGridSize);
    validateRequirement(
      id,
      positionInterpolation === 'legacy' ||
        positionInterpolation === 'bicubic' ||
        positionInterpolation === 'antialiased',
      "model.positionInterpolation must be 'legacy', 'bicubic' or 'antialiased'"
    );
  }
  return {
    variant,
    patchSize,
    embeddingWidth,
    headCount,
    headWidth,
    blockCount,
    registerCount,
    positionGridSize,
    positionInterpolation
  };
}

export type ResolvedImageDenseFeaturesModel = ReturnType<typeof resolveImageDenseFeaturesModel>;

export function planImageDenseFeaturesWeights(
  id: string,
  model: ResolvedImageDenseFeaturesModel,
  maximumBufferBytes: number,
  maximumTensorBytes = Number.MAX_SAFE_INTEGER
): ImageDenseFeaturesWeightLayout {
  validateCapacity(
    id,
    'weights.layout.maximumBufferBytes',
    maximumBufferBytes,
    DEPTH_WORD_BYTES,
    Number.MAX_SAFE_INTEGER
  );
  const {variant, patchSize, embeddingWidth, blockCount, registerCount, positionGridSize} = model;
  const bufferLengths = [0];
  const tensors: Record<string, ImageDenseFeaturesWeightTensor> = {};
  const append = (name: string, shape: number[]) => {
    const length = getDepthElementCount(shape);
    validateCapacity(
      id,
      `weights.layout.tensors.${name} elements`,
      length,
      1,
      MAXIMUM_IMAGE_DENSE_FEATURES_INDEX
    );
    validateMaximumCount(
      id,
      `weights.layout.tensors.${name} bytes`,
      length * DEPTH_WORD_BYTES,
      maximumTensorBytes,
      'maxStorageBufferBindingSize'
    );
    validateMaximumCount(
      id,
      `weights.layout.tensors.${name} bytes`,
      length * DEPTH_WORD_BYTES,
      maximumBufferBytes,
      'weights.layout.maximumBufferBytes'
    );
    let buffer = bufferLengths.length - 1;
    let offset = Math.ceil(bufferLengths[buffer] / ALIGNMENT) * ALIGNMENT;
    if ((offset + length) * DEPTH_WORD_BYTES > maximumBufferBytes) {
      buffer = bufferLengths.push(0) - 1;
      offset = 0;
    }
    tensors[name] = {buffer, offset, shape};
    bufferLengths[buffer] = offset + length;
  };
  const appendAffine = (name: string, shape: number[], width: number) => {
    append(`${name}.weight`, shape);
    append(`${name}.bias`, [width]);
  };
  append('cls_token', [1, embeddingWidth]);
  if (registerCount) append('register_tokens', [registerCount, embeddingWidth]);
  if (variant === 'dinov2') append('pos_embed', [1 + positionGridSize ** 2, embeddingWidth]);
  appendAffine('patch_embed.proj', [3 * patchSize ** 2, embeddingWidth], embeddingWidth);
  for (let block = 0; block < blockCount; block++) {
    const name = `blocks.${block}`;
    appendAffine(`${name}.norm1`, [embeddingWidth], embeddingWidth);
    appendAffine(`${name}.attn.qkv`, [embeddingWidth, 3 * embeddingWidth], 3 * embeddingWidth);
    appendAffine(`${name}.attn.proj`, [embeddingWidth, embeddingWidth], embeddingWidth);
    append(`${name}.ls1.gamma`, [embeddingWidth]);
    appendAffine(`${name}.norm2`, [embeddingWidth], embeddingWidth);
    appendAffine(`${name}.mlp.fc1`, [embeddingWidth, 4 * embeddingWidth], 4 * embeddingWidth);
    appendAffine(`${name}.mlp.fc2`, [4 * embeddingWidth, embeddingWidth], embeddingWidth);
    append(`${name}.ls2.gamma`, [embeddingWidth]);
  }
  appendAffine('norm', [embeddingWidth], embeddingWidth);
  return {maximumBufferBytes, bufferLengths, tensors};
}
