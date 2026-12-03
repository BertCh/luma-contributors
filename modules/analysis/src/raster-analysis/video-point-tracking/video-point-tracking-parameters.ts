// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Model axes are divisible by both the encoder stride (8) and the extra pyramid stride (2). */
export const BOOTS_TAPIR_GRID_MULTIPLE = 16;
export const BOOTS_TAPIR_DEFAULT_AXIS = 256;
/** Bounds convolution activations and the cost-volume heatmap (at most 64 by 64). */
export const MAXIMUM_BOOTS_TAPIR_MODEL_AXIS = 512;
/** Bounds native clip indexing and resize work. */
export const MAXIMUM_BOOTS_TAPIR_VIDEO_AXIS = 4096;
/** Bounds one bidirectional temporal mixer invocation for a single clip. */
export const MAXIMUM_BOOTS_TAPIR_FRAME_COUNT = 64;
/** Bounds dense per-query initialization and recurrent activations. */
export const MAXIMUM_BOOTS_TAPIR_QUERY_COUNT = 256;
/** Bounds the unrolled graph and the number of feature pyramids. */
export const MAXIMUM_BOOTS_TAPIR_REFINEMENT_GRIDS = 3;
export const BOOTS_TAPIR_ITERATIONS_PER_GRID = 4;
export const BOOTS_TAPIR_HIGH_CHANNELS = 128;
export const BOOTS_TAPIR_LOW_CHANNELS = 256;
export const BOOTS_TAPIR_STATE_WIDTH = 4 + BOOTS_TAPIR_HIGH_CHANNELS + BOOTS_TAPIR_LOW_CHANNELS;
export const BOOTS_TAPIR_MIXER_INPUT_WIDTH = BOOTS_TAPIR_STATE_WIDTH + 3 * 49;
export const BOOTS_TAPIR_MIXER_WIDTH = 512;
export const BOOTS_TAPIR_MIXER_BLOCK_COUNT = 12;
export const BOOTS_TAPIR_EXTRA_BLOCK_COUNT = 5;
export const BOOTS_TAPIR_TORCH_TEMPERATURE = 20;

export type BootsTapirGrid = {width: number; height: number};
export type BootsTapirWeightLayout = {
  elementCount: number;
  /** Required PyTorch state-dict keys mapped to their original contiguous shapes. */
  tensors: Readonly<Record<string, readonly number[]>>;
};

export const BOOTS_TAPIR_STEM = 'resnet_torch.initial_conv';
export const BOOTS_TAPIR_RESNET_CHANNELS = [
  64,
  BOOTS_TAPIR_HIGH_CHANNELS,
  256,
  BOOTS_TAPIR_LOW_CHANNELS
];
export const BOOTS_TAPIR_RESNET_STRIDES = [1, 2, 2, 1];
export const BOOTS_TAPIR_COST_HEAD = 'torch_cost_volume_track_mods';
export const BOOTS_TAPIR_MIXER = 'torch_pips_mixer';

export function getBootsTapirResNetBlock(group: number, block: number): string {
  return `resnet_torch.block_groups.${group}.blocks.${block}`;
}

export function getBootsTapirExtraBlock(block: number): string {
  return `extra_convs.blocks.${block}`;
}

export function getBootsTapirMixerBlock(block: number): string {
  return `${BOOTS_TAPIR_MIXER}.blocks.${block}`;
}

/** Exact required float32 tensor shapes for offline PyTorch BootsTAPIR v2. No weights are loaded. */
export function getBootsTapirWeightLayout(): BootsTapirWeightLayout {
  const tensors: Record<string, readonly number[]> = {};
  let elementCount = 0;
  function add(name: string, shape: readonly number[]): void {
    tensors[name] = shape;
    elementCount += shape.reduce((product, axis) => product * axis, 1);
  }
  function layer(name: string, shape: readonly number[], bias = true): void {
    add(`${name}.weight`, shape);
    if (bias) add(`${name}.bias`, [shape[0]]);
  }

  layer(BOOTS_TAPIR_STEM, [64, 3, 7, 7], false);
  let inputChannels = 64;
  for (const [group, channels] of BOOTS_TAPIR_RESNET_CHANNELS.entries()) {
    for (const block of [0, 1]) {
      const name = getBootsTapirResNetBlock(group, block);
      if (block === 0) layer(`${name}.proj_conv`, [channels, inputChannels, 1, 1], false);
      layer(`${name}.bn_0`, [inputChannels]);
      layer(`${name}.conv_0`, [channels, inputChannels, 3, 3], false);
      layer(`${name}.bn_1`, [channels]);
      layer(`${name}.conv_1`, [channels, channels, 3, 3], false);
      inputChannels = channels;
    }
  }
  for (let block = 0; block < BOOTS_TAPIR_EXTRA_BLOCK_COUNT; block++) {
    const name = getBootsTapirExtraBlock(block);
    layer(`${name}.layer_norm`, [BOOTS_TAPIR_LOW_CHANNELS]);
    layer(`${name}.conv`, [1024, BOOTS_TAPIR_LOW_CHANNELS, 3, 3]);
    layer(`${name}.conv_1`, [BOOTS_TAPIR_LOW_CHANNELS, 1024, 3, 3]);
  }
  layer(`${BOOTS_TAPIR_COST_HEAD}.hid1`, [16, 1, 3, 3]);
  layer(`${BOOTS_TAPIR_COST_HEAD}.hid2`, [1, 16, 3, 3]);
  layer(`${BOOTS_TAPIR_COST_HEAD}.hid3`, [32, 16, 3, 3]);
  layer(`${BOOTS_TAPIR_COST_HEAD}.hid4`, [16, 32]);
  layer(`${BOOTS_TAPIR_COST_HEAD}.occ_out`, [2, 16]);

  const width = BOOTS_TAPIR_MIXER_WIDTH;
  layer(`${BOOTS_TAPIR_MIXER}.linear`, [width, BOOTS_TAPIR_MIXER_INPUT_WIDTH]);
  for (let block = 0; block < BOOTS_TAPIR_MIXER_BLOCK_COUNT; block++) {
    const name = getBootsTapirMixerBlock(block);
    layer(`${name}.layer_norm`, [width], false);
    layer(`${name}.mlp1_up`, [4 * width, 1, 3]);
    layer(`${name}.mlp1_up_1`, [4 * width, 1, 3]);
    layer(`${name}.layer_norm_1`, [width], false);
    layer(`${name}.conv_channels_mixer.mlp2_up`, [4 * width, width]);
    layer(`${name}.conv_channels_mixer.mlp2_down`, [width, 4 * width]);
  }
  layer(`${BOOTS_TAPIR_MIXER}.layer_norm`, [width], false);
  layer(`${BOOTS_TAPIR_MIXER}.linear_1`, [BOOTS_TAPIR_STATE_WIDTH, width]);
  return {elementCount, tensors};
}
