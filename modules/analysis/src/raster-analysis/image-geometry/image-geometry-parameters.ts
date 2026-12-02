// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {MONOCULAR_DEPTH_PATCH_SIZE} from '../monocular-depth/monocular-depth-parameters';

// Bounds input storage and the antialias filter support at the minimum patch size.
export const IMAGE_GEOMETRY_MAXIMUM_INPUT_SIZE = 1024;
export const IMAGE_GEOMETRY_DEFAULT_TOKENS = 1200;
export const IMAGE_GEOMETRY_MAXIMUM_TOKENS = 3600;
export const IMAGE_GEOMETRY_WEIGHT_SHARD_BYTES = 16 * 1024 * 1024;
export const IMAGE_GEOMETRY_WEIGHT_ALIGNMENT = 256;
export const IMAGE_GEOMETRY_ID = 'image-geometry-estimate';
export const IMAGE_GEOMETRY_WORD_BYTES = 4;
export const IMAGE_GEOMETRY_INDEX_LIMIT = 0xffffffff;
export const IMAGE_GEOMETRY_PATCH_SIZE = MONOCULAR_DEPTH_PATCH_SIZE;
export const IMAGE_GEOMETRY_HEADS = ['points_head', 'normal_head', 'mask_head'] as const;

// Bound normalization and convolution channel loops, position table size and graph topology.
const IMAGE_GEOMETRY_MODEL_LIMITS = {
  embeddingWidth: 2048,
  blockCount: 48,
  feedForwardWidth: 8192,
  positionGridSize: 128,
  scaleHiddenWidth: 2048,
  decoderWidth: 1024
} as const;

export type ImageGeometryModel = {
  readonly embeddingWidth: number;
  readonly headCount: number;
  readonly blockCount: number;
  readonly feedForwardWidth: number;
  readonly positionGridSize: number;
  /** Two increasing zero-based encoder block indices. */
  readonly featureBlocks: readonly [number, number];
  readonly decoderWidths: readonly [number, number, number, number, number];
  readonly scaleHiddenWidth: number;
};

export const IMAGE_GEOMETRY_SMALL_MODEL: ImageGeometryModel = Object.freeze({
  embeddingWidth: 384,
  headCount: 6,
  blockCount: 12,
  feedForwardWidth: 1536,
  positionGridSize: 37,
  featureBlocks: Object.freeze([5, 11] as const),
  decoderWidths: Object.freeze([384, 256, 128, 64, 32] as const),
  scaleHiddenWidth: 384
});

export type ImageGeometryWeightTensor = {
  readonly buffer: number;
  /** Offset in float32 elements from the start of the shard. */
  readonly offset: number;
  readonly shape: readonly number[];
};

export type ImageGeometryWeightLayout = {
  readonly bufferLengths: readonly number[];
  readonly tensors: Readonly<Record<string, ImageGeometryWeightTensor>>;
};

export function snapshotImageGeometryModel(
  id: string,
  source: ImageGeometryModel
): ImageGeometryModel {
  validateRequirement(
    id,
    source !== null,
    'model must supply encoder, decoder and scale dimensions'
  );
  const model = captureConstructionFields(source, [
    'embeddingWidth',
    'headCount',
    'blockCount',
    'feedForwardWidth',
    'positionGridSize',
    'scaleHiddenWidth',
    'featureBlocks',
    'decoderWidths'
  ]);
  const limits = IMAGE_GEOMETRY_MODEL_LIMITS;
  const {
    embeddingWidth,
    headCount,
    blockCount,
    feedForwardWidth,
    positionGridSize,
    scaleHiddenWidth
  } = model;
  validateCapacity(id, 'model.embeddingWidth', embeddingWidth, 1, limits.embeddingWidth);
  validateCapacity(id, 'model.headCount', headCount, 1, embeddingWidth);
  validateRequirement(
    id,
    embeddingWidth % headCount === 0,
    'model.headCount must divide model.embeddingWidth'
  );
  validateCapacity(id, 'model.blockCount', blockCount, 2, limits.blockCount);
  validateCapacity(id, 'model.feedForwardWidth', feedForwardWidth, 1, limits.feedForwardWidth);
  validateCapacity(id, 'model.positionGridSize', positionGridSize, 1, limits.positionGridSize);
  validateCapacity(id, 'model.scaleHiddenWidth', scaleHiddenWidth, 1, limits.scaleHiddenWidth);
  validateRequirement(
    id,
    Array.isArray(model.featureBlocks) && model.featureBlocks.length === 2,
    'model.featureBlocks must contain two block indices'
  );
  const [first, second] = model.featureBlocks;
  validateCapacity(id, 'model.featureBlocks[0]', first, 0, blockCount - 2);
  validateCapacity(id, 'model.featureBlocks[1]', second, first + 1, blockCount - 1);
  validateRequirement(
    id,
    Array.isArray(model.decoderWidths) && model.decoderWidths.length === 5,
    'model.decoderWidths must contain five positive widths'
  );
  const [firstWidth, secondWidth, thirdWidth, fourthWidth, fifthWidth] = model.decoderWidths;
  const decoderWidths = [firstWidth, secondWidth, thirdWidth, fourthWidth, fifthWidth] as const;
  for (const [level, width] of decoderWidths.entries()) {
    validateCapacity(id, `model.decoderWidths[${level}]`, width, 1, limits.decoderWidth);
  }
  return {...model, featureBlocks: [first, second], decoderWidths};
}

export function getImageGeometryTensorShapes(
  model: ImageGeometryModel
): Record<string, readonly number[]> {
  const {
    embeddingWidth,
    blockCount,
    feedForwardWidth,
    positionGridSize,
    decoderWidths,
    scaleHiddenWidth
  } = model;
  const backbone = 'encoder.backbone';
  const shapes: Record<string, readonly number[]> = {
    'encoder.image_mean': [1, 3, 1, 1],
    'encoder.image_std': [1, 3, 1, 1],
    [`${backbone}.cls_token`]: [1, 1, embeddingWidth],
    [`${backbone}.mask_token`]: [1, embeddingWidth],
    [`${backbone}.pos_embed`]: [1, 1 + positionGridSize ** 2, embeddingWidth]
  };
  const add = (name: string, shape: number[], bias: number) => {
    shapes[`${name}.weight`] = shape;
    shapes[`${name}.bias`] = [bias];
  };
  const matrix = (name: string, input: number, output: number) =>
    add(name, [input, output], output);
  const convolution = (name: string, input: number, output: number, size: number) =>
    add(name, [output, input, size, size], output);
  matrix(`${backbone}.patch_embed.proj`, 3 * IMAGE_GEOMETRY_PATCH_SIZE ** 2, embeddingWidth);
  add(`${backbone}.norm`, [embeddingWidth], embeddingWidth);
  for (let block = 0; block < blockCount; block++) {
    const prefix = `${backbone}.blocks.${block}`;
    add(`${prefix}.norm1`, [embeddingWidth], embeddingWidth);
    add(`${prefix}.norm2`, [embeddingWidth], embeddingWidth);
    shapes[`${prefix}.ls1.gamma`] = [embeddingWidth];
    shapes[`${prefix}.ls2.gamma`] = [embeddingWidth];
    matrix(`${prefix}.attn.qkv`, embeddingWidth, 3 * embeddingWidth);
    matrix(`${prefix}.attn.proj`, embeddingWidth, embeddingWidth);
    matrix(`${prefix}.mlp.fc1`, embeddingWidth, feedForwardWidth);
    matrix(`${prefix}.mlp.fc2`, feedForwardWidth, embeddingWidth);
  }
  matrix('encoder.output_projections.0', embeddingWidth, decoderWidths[0]);
  matrix('encoder.output_projections.1', embeddingWidth, decoderWidths[0]);
  matrix('scale_head.0', embeddingWidth, scaleHiddenWidth);
  matrix('scale_head.2', scaleHiddenWidth, scaleHiddenWidth);
  matrix('scale_head.4', scaleHiddenWidth, 1);
  for (const stack of ['neck', ...IMAGE_GEOMETRY_HEADS]) {
    for (const [level, width] of decoderWidths.entries()) {
      const inputWidth = stack === 'neck' ? (level === 0 ? decoderWidths[0] + 2 : 2) : width;
      convolution(`${stack}.input_blocks.${level}`, inputWidth, width, 1);
      if (level >= 1 && level <= 3) {
        const prefix = `${stack}.res_blocks.${level}.0.layers`;
        convolution(`${prefix}.2`, width, width, 3);
        convolution(`${prefix}.5`, width, width, 3);
      }
      if (level < 3) {
        const next = decoderWidths[level + 1];
        add(`${stack}.resamplers.${level}.0`, [width, next, 2, 2], next);
        convolution(`${stack}.resamplers.${level}.1`, next, next, 3);
      }
      if (level === 3) {
        convolution(`${stack}.resamplers.3.1`, width, decoderWidths[4], 3);
      }
    }
    if (stack !== 'neck') {
      convolution(`${stack}.output_blocks.4`, decoderWidths[4], stack === 'mask_head' ? 1 : 3, 1);
    }
  }
  return shapes;
}

export function getImageGeometryElementCount(shape: readonly number[]): number {
  return shape.reduce((count, axis) => count * axis, 1);
}

/** Calculate aligned shard lengths and tensor locations for caller-supplied float32 weights. */
export function getImageGeometryWeightLayout(
  model: ImageGeometryModel = IMAGE_GEOMETRY_SMALL_MODEL,
  maximumShardBytes = IMAGE_GEOMETRY_WEIGHT_SHARD_BYTES
): ImageGeometryWeightLayout {
  const id = IMAGE_GEOMETRY_ID;
  validateCapacity(
    id,
    'maximumShardBytes',
    maximumShardBytes,
    IMAGE_GEOMETRY_WEIGHT_ALIGNMENT,
    IMAGE_GEOMETRY_INDEX_LIMIT * IMAGE_GEOMETRY_WORD_BYTES
  );
  const shapes = getImageGeometryTensorShapes(snapshotImageGeometryModel(id, model));
  const tensors: Record<string, ImageGeometryWeightTensor> = {};
  const bufferLengths: number[] = [];
  let byteLength = 0;
  for (const name of Object.keys(shapes).sort()) {
    const shape = shapes[name];
    const bytes = getImageGeometryElementCount(shape) * IMAGE_GEOMETRY_WORD_BYTES;
    validateCapacity(id, `weights.layout.tensors.${name} byteLength`, bytes, 1, maximumShardBytes);
    let offset =
      Math.ceil(byteLength / IMAGE_GEOMETRY_WEIGHT_ALIGNMENT) * IMAGE_GEOMETRY_WEIGHT_ALIGNMENT;
    if (offset + bytes > maximumShardBytes) {
      bufferLengths.push(byteLength / IMAGE_GEOMETRY_WORD_BYTES);
      offset = 0;
    }
    tensors[name] = {
      buffer: bufferLengths.length,
      offset: offset / IMAGE_GEOMETRY_WORD_BYTES,
      shape
    };
    byteLength = offset + bytes;
  }
  bufferLengths.push(byteLength / IMAGE_GEOMETRY_WORD_BYTES);
  return {tensors, bufferLengths};
}
