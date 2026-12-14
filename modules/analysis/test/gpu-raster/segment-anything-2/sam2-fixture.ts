// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import type {SAM2ModelShape} from '../../../src/raster-analysis/segment-anything-2/sam2-parameters';
import type {SAM2Program} from '../../../src/raster-analysis/segment-anything-2/sam2-program';

export const TEST_MODEL: SAM2ModelShape = {
  imageSize: 32,
  firstChannels: 2,
  firstHeads: 1,
  stageDepths: [1, 1, 2, 1],
  windowSizes: [4, 2, 2, 2],
  globalBlocks: [3],
  positionSide: 2,
  channels: 16,
  decoderHeads: 2,
  decoderDepth: 2,
  maskInputChannels: 8
};

export const TEST_GRID = {width: 3, height: 2};
export const TEST_RED = [0, 64, 255, 192, 128, 32];
export const TEST_BACKGROUND = [0.125, -0.25, 0.375, 0.5];
export const TEST_POSITION_TILE = Array.from({length: 16}, (_, index) => (index - 7) / 32);
export const TEST_IOU_LOGITS = [0, -2, 3, 1];

export function band(
  id: string,
  values: GraphDataView<'float32'>,
  validity?: GraphDataView<'uint32'>
): GPURasterBufferBand<'float32'> {
  return {id, format: 'float32', storage: {kind: 'buffer', values}, validity};
}

/** Test values are in model tensor order. Write each nonzero test coefficient to its packed slot. */
export function packFixtureGroups(
  program: SAM2Program,
  overrides: Record<string, readonly number[]>
) {
  const groups = Object.fromEntries(
    [...program.weightGroups].map(([name, tensor]) => [
      `weights.${name}`,
      new Float32Array(tensor.length)
    ])
  );
  for (const [name, source] of Object.entries(overrides)) {
    const weight = program.weights.get(name);
    if (!weight) throw new Error(`Unknown fixture tensor ${name}`);
    const group = groups[`weights.${weight.group}`];
    const width = weight.length / weight.shape[0];
    for (const [index, value] of source.entries()) {
      const packedIndex =
        weight.packing === 'transpose'
          ? (index % width) * weight.shape[0] + Math.floor(index / width)
          : index;
      group[weight.offset + packedIndex] = value;
    }
  }
  return groups;
}

export function getEncoderFixtureWeights() {
  const patch = Array<number>(25).fill(0);
  // Kernel center for R, output channel zero.
  patch[24] = 1;
  return {
    'image_encoder.trunk.patch_embed.proj.weight': patch,
    'image_encoder.trunk.patch_embed.proj.bias': [0, -8],
    'image_encoder.trunk.pos_embed': TEST_BACKGROUND,
    'image_encoder.trunk.pos_embed_window': TEST_POSITION_TILE,
    'image_encoder.layers.0.norm1.weight': [1],
    'image_encoder.layers.0.attn.qkv.weight': [0, 0, 0, 0, 0, 0, 0, 0, 1],
    'image_encoder.layers.0.attn.proj.weight': [1],
    'image_encoder.layers.0.norm2.weight': [1],
    'image_encoder.layers.0.mlp.layers.0.weight': [1],
    'image_encoder.layers.0.mlp.layers.1.weight': [0.5],
    'image_encoder.neck.convs.3.conv.weight': [1],
    'image_encoder.neck.convs.2.conv.bias': [2],
    'image_encoder.neck.convs.1.conv.bias': [0.5],
    'image_encoder.neck.convs.0.conv.bias': [0.75],
    no_mem_embed: [0.25],
    'sam2_high_resolution.conv_s0.weight': [1],
    'sam2_high_resolution.conv_s0.bias': [0, 2],
    'sam2_high_resolution.conv_s1.weight': [1]
  };
}

/** One-layer transformer with separate click-query and image-key paths to mask zero. */
export function getPromptedMaskFixtureWeights() {
  const layer = 'mask_decoder.transformer.layers.0';
  const finalAttention = 'mask_decoder.transformer.final_attn_token_to_image';
  const norm = 'mask_decoder.transformer.norm_final_attn';
  const hypernetwork = 'mask_decoder.output_hypernetworks_mlps.0';
  return {
    'sam_prompt_encoder.pe_layer.positional_encoding_gaussian_matrix': [0.125],
    [`${layer}.self_attn.v_proj.weight`]: [1],
    [`${layer}.self_attn.out_proj.weight`]: [1],
    [`${layer}.norm1.weight`]: [1],
    [`${layer}.norm2.weight`]: [1],
    [`${layer}.norm3.weight`]: [1],
    [`${layer}.norm4.weight`]: [1],
    [`${finalAttention}.q_proj.weight`]: [1],
    [`${finalAttention}.k_proj.weight`]: [1],
    [`${finalAttention}.v_proj.weight`]: [1],
    [`${finalAttention}.out_proj.weight`]: [0, 0, 0, 0, 0, 0, 0, 0, 1],
    [`${norm}.weight`]: [0, 1],
    [`${norm}.bias`]: [0, 2],
    [`${hypernetwork}.layers.0.weight`]: [0, 1],
    [`${hypernetwork}.layers.1.weight`]: [1],
    [`${hypernetwork}.layers.2.weight`]: [1]
  };
}

export function getDecoderFixtureWeights() {
  return {
    'mask_decoder.transformer.layers.1.norm4.bias': [1],
    'mask_decoder.transformer.final_attn_token_to_image.v_proj.weight': [1],
    'mask_decoder.transformer.final_attn_token_to_image.out_proj.weight': [1],
    'mask_decoder.transformer.norm_final_attn.weight': [1],
    'mask_decoder.output_upscaling.1.weight': [1],
    'mask_decoder.output_upscaling.3.weight': [2, 0, -1, 0.1],
    'mask_decoder.iou_prediction_head.layers.2.bias': TEST_IOU_LOGITS,
    'mask_decoder.pred_obj_score_head.layers.0.weight': [1],
    'mask_decoder.pred_obj_score_head.layers.1.weight': [1],
    'mask_decoder.pred_obj_score_head.layers.2.weight': [1],
    'mask_decoder.pred_obj_score_head.layers.2.bias': [-7],
    'mask_decoder.output_hypernetworks_mlps.0.layers.2.bias': [0, 0.02],
    'mask_decoder.output_hypernetworks_mlps.1.layers.2.bias': [0.5, 0],
    'mask_decoder.output_hypernetworks_mlps.2.layers.2.bias': [40, 0],
    'mask_decoder.output_hypernetworks_mlps.3.layers.2.bias': [-1, 0.25]
  };
}
