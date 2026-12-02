// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateCapacity,
  validateCommandNodeBudget,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const MONOCULAR_DEPTH_PATCH_SIZE = 14;
export const MONOCULAR_DEPTH_MAXIMUM_INPUT_SIZE = 518;
export const MONOCULAR_DEPTH_DEFAULT_WEIGHT_BUFFER_BYTES = 32 * 1024 * 1024;
export const DEPTH_WORD_BYTES = Float32Array.BYTES_PER_ELEMENT;
// Graph storage bindings start on a 256-byte boundary.
export const DEPTH_STORAGE_ALIGNMENT_BYTES = 256;
const WEIGHT_ALIGNMENT = DEPTH_STORAGE_ALIGNMENT_BYTES / DEPTH_WORD_BYTES;
export const MAXIMUM_DEPTH_INDEX = 0xffffffff;
export const DEPTH_ATTENTION_AND_ENCODER_NODES_PER_BLOCK = 11;

export type MonocularDepthModel = {
  readonly blockCount: number;
  readonly embeddingWidth: number;
  readonly headCount: number;
  readonly positionGridSize: number;
  readonly reassemblyChannels: readonly [number, number, number, number];
  readonly fusionChannels: number;
  readonly headChannels: number;
};

export const MONOCULAR_DEPTH_SMALL_MODEL: MonocularDepthModel = Object.freeze({
  blockCount: 12,
  embeddingWidth: 384,
  headCount: 6,
  positionGridSize: 37,
  reassemblyChannels: Object.freeze([48, 96, 192, 384] as const),
  fusionChannels: 64,
  headChannels: 32
});

export type MonocularDepthWeightTensor = {
  readonly buffer: number;
  readonly offset: number;
  readonly shape: readonly number[];
};

export type MonocularDepthWeightLayout = {
  /** Number of floats in each packed shard, including alignment and synthesized zero biases. */
  readonly bufferLengths: readonly number[];
  readonly tensors: Readonly<Record<string, MonocularDepthWeightTensor>>;
  /** Original checkpoint float count, including its unused mask token and deepest skip unit. */
  readonly parameterCount: number;
};

export function getMonocularDepthWeightLayout(
  model: MonocularDepthModel = MONOCULAR_DEPTH_SMALL_MODEL,
  maximumBufferBytes = MONOCULAR_DEPTH_DEFAULT_WEIGHT_BUFFER_BYTES
): MonocularDepthWeightLayout {
  const id = 'raster-monocular-depth';
  return planMonocularDepthWeights(id, snapshotMonocularDepthModel(id, model), maximumBufferBytes);
}

export function snapshotMonocularDepthModel(
  id: string,
  model: MonocularDepthModel
): MonocularDepthModel {
  const {blockCount, embeddingWidth, headCount, positionGridSize, fusionChannels, headChannels} =
    model;
  const reassemblyChannels = model.reassemblyChannels;
  validateCapacity(id, 'model.blockCount', blockCount);
  // Reject a graph over budget before enumerating weights or generating block shaders.
  validateCommandNodeBudget(id, DEPTH_ATTENTION_AND_ENCODER_NODES_PER_BLOCK * blockCount);
  validateCapacity(id, 'model.embeddingWidth', embeddingWidth);
  validateCapacity(id, 'model.headCount', headCount, 1, embeddingWidth);
  validateRequirement(
    id,
    embeddingWidth % headCount === 0,
    'model.embeddingWidth must be divisible by model.headCount'
  );
  validateCapacity(id, 'model.positionGridSize', positionGridSize);
  validateCapacity(id, 'model.fusionChannels', fusionChannels, 2);
  validateRequirement(id, fusionChannels % 2 === 0, 'model.fusionChannels must be even');
  validateCapacity(id, 'model.headChannels', headChannels);
  validateRequirement(
    id,
    Array.isArray(reassemblyChannels) && reassemblyChannels.length === 4,
    'model.reassemblyChannels must have four positive channel counts'
  );
  const [first, second, third, fourth] = reassemblyChannels;
  for (const [index, channels] of [first, second, third, fourth].entries()) {
    validateCapacity(id, `model.reassemblyChannels[${index}]`, channels);
  }
  return {
    blockCount,
    embeddingWidth,
    headCount,
    positionGridSize,
    fusionChannels,
    headChannels,
    reassemblyChannels: [first, second, third, fourth]
  };
}

type WeightGroup = {
  name: string;
  entries: {name: string; shape: readonly number[]; zero?: boolean}[];
};

/** Builds the checkpoint tensor table, with K×N dense weights and unmodified spatial kernels. */
export function planMonocularDepthWeights(
  id: string,
  model: MonocularDepthModel,
  maximumBufferBytes: number
): MonocularDepthWeightLayout {
  validateCapacity(
    id,
    'weights.maximumBufferBytes',
    maximumBufferBytes,
    DEPTH_WORD_BYTES,
    Number.MAX_SAFE_INTEGER
  );
  const groups: WeightGroup[] = [];
  const single = (name: string, shape: readonly number[]) =>
    groups.push({name, entries: [{name, shape}]});
  const pair = (name: string, shape: readonly number[], outputWidth: number, zero = false) =>
    groups.push({
      name: `${name}.weight`,
      entries: [
        {name: `${name}.weight`, shape},
        {name: `${name}.bias`, shape: [outputWidth], zero}
      ]
    });
  const {embeddingWidth, positionGridSize, fusionChannels, headChannels} = model;
  single('pretrained.cls_token', [1, 1, embeddingWidth]);
  single('pretrained.mask_token', [1, embeddingWidth]);
  single('pretrained.pos_embed', [1, positionGridSize ** 2 + 1, embeddingWidth]);
  pair(
    'pretrained.patch_embed.proj',
    [3 * MONOCULAR_DEPTH_PATCH_SIZE ** 2, embeddingWidth],
    embeddingWidth
  );
  for (let block = 0; block < model.blockCount; block++) {
    const name = `pretrained.blocks.${block}`;
    pair(`${name}.norm1`, [embeddingWidth], embeddingWidth);
    pair(`${name}.norm2`, [embeddingWidth], embeddingWidth);
    pair(`${name}.attn.qkv`, [embeddingWidth, 3 * embeddingWidth], 3 * embeddingWidth);
    pair(`${name}.attn.proj`, [embeddingWidth, embeddingWidth], embeddingWidth);
    pair(`${name}.mlp.fc1`, [embeddingWidth, 4 * embeddingWidth], 4 * embeddingWidth);
    pair(`${name}.mlp.fc2`, [4 * embeddingWidth, embeddingWidth], embeddingWidth);
    single(`${name}.ls1.gamma`, [embeddingWidth]);
    single(`${name}.ls2.gamma`, [embeddingWidth]);
  }
  pair('pretrained.norm', [embeddingWidth], embeddingWidth);

  const scratch = 'depth_head.scratch';
  for (const [index, channels] of model.reassemblyChannels.entries()) {
    pair(`depth_head.projects.${index}`, [channels, embeddingWidth, 1, 1], channels);
    const kernel = [4, 2, 0, 3][index];
    if (kernel)
      pair(`depth_head.resize_layers.${index}`, [channels, channels, kernel, kernel], channels);
    pair(`${scratch}.layer${index + 1}_rn`, [fusionChannels, channels, 3, 3], fusionChannels, true);
    const refinement = `${scratch}.refinenet${index + 1}`;
    pair(`${refinement}.out_conv`, [fusionChannels, fusionChannels, 1, 1], fusionChannels);
    for (const unit of [1, 2]) {
      for (const convolution of [1, 2]) {
        pair(
          `${refinement}.resConfUnit${unit}.conv${convolution}`,
          [fusionChannels, fusionChannels, 3, 3],
          fusionChannels
        );
      }
    }
  }
  pair(`${scratch}.output_conv1`, [fusionChannels / 2, fusionChannels, 3, 3], fusionChannels / 2);
  pair(`${scratch}.output_conv2.0`, [headChannels, fusionChannels / 2, 3, 3], headChannels);
  pair(`${scratch}.output_conv2.2`, [1, headChannels, 1, 1], 1);

  groups.sort((first, second) =>
    first.name < second.name ? -1 : Number(first.name > second.name)
  );
  const bufferLengths = [0];
  const tensors: Record<string, MonocularDepthWeightTensor> = {};
  let parameterCount = 0;
  for (const group of groups) {
    const lengths = group.entries.map(({name, shape}) => {
      const length = getDepthElementCount(shape);
      validateCapacity(id, `weights ${name} elements`, length, 1, MAXIMUM_DEPTH_INDEX);
      return length;
    });
    const length = lengths.reduce((sum, count) => sum + count, 0);
    validateMaximumCount(id, `weights ${group.name} group elements`, length, MAXIMUM_DEPTH_INDEX);
    validateMaximumCount(
      id,
      `weights ${group.name} group bytes`,
      length * DEPTH_WORD_BYTES,
      maximumBufferBytes,
      'weights.maximumBufferBytes'
    );
    let buffer = bufferLengths.length - 1;
    let offset = Math.ceil(bufferLengths[buffer] / WEIGHT_ALIGNMENT) * WEIGHT_ALIGNMENT;
    if ((offset + length) * DEPTH_WORD_BYTES > maximumBufferBytes) {
      buffer = bufferLengths.push(0) - 1;
      offset = 0;
    }
    for (const [index, {name, shape, zero}] of group.entries.entries()) {
      tensors[name] = {buffer, offset, shape};
      offset += lengths[index];
      if (!zero) parameterCount += lengths[index];
    }
    bufferLengths[buffer] = offset;
  }
  return {bufferLengths, tensors, parameterCount};
}

export function getDepthElementCount(shape: readonly number[]): number {
  return shape.reduce((product, axis) => product * axis, 1);
}
