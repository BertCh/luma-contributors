// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export type SmolVLMModel = Readonly<{
  imageSize: number;
  patchSize: number;
  scaleFactor: number;
  visionWidth: number;
  visionHeadCount: number;
  visionLayerCount: number;
  visionIntermediateWidth: number;
  visionEpsilon: number;
  textWidth: number;
  queryHeadCount: number;
  keyValueHeadCount: number;
  headWidth: number;
  textLayerCount: number;
  textIntermediateWidth: number;
  textEpsilon: number;
  rotaryTheta: number;
  vocabularySize: number;
  maximumPositionCount: number;
  imageTokenId: number;
  endTokenIds: readonly number[];
}>;

export const SMOLVLM_256M_INSTRUCT: SmolVLMModel = Object.freeze({
  imageSize: 512,
  patchSize: 16,
  scaleFactor: 4,
  visionWidth: 768,
  visionHeadCount: 12,
  visionLayerCount: 12,
  visionIntermediateWidth: 3072,
  visionEpsilon: 1e-6,
  textWidth: 576,
  queryHeadCount: 9,
  keyValueHeadCount: 3,
  headWidth: 64,
  textLayerCount: 30,
  textIntermediateWidth: 1536,
  textEpsilon: 1e-5,
  rotaryTheta: 100000,
  vocabularySize: 49280,
  maximumPositionCount: 8192,
  imageTokenId: 49190,
  endTokenIds: Object.freeze([49279])
});

export const SMOLVLM_ID = 'smolvlm';
export const SMOLVLM_WORD_BYTES = 4;
export const SMOLVLM_WORKGROUP_SIZE = 64;
// Caps bound the shader literals, unrolled decode work and tile count.
export const SMOLVLM_MAXIMUM_PROMPT_LENGTH = 2048;
export const SMOLVLM_MAXIMUM_UNROLLED_NEW_TOKENS = 32;
export const SMOLVLM_MAXIMUM_TILES = 32;
// The full vision score summary exceeds the 128 MiB core binding limit. These
// head groups fit the shared tiled attention kernel at its normal 16 KiB workgroup limit.
export function getSmolVLMVisionHeadsPerBatch(model: SmolVLMModel): number {
  return model.visionWidth / model.visionHeadCount <= 64 ? 6 : 3;
}

export function useSmolVLMGroupedPrefill(model: SmolVLMModel, promptLength: number): boolean {
  return promptLength <= 512 && model.queryHeadCount <= 12 && model.headWidth <= 64;
}

const SMOLVLM_MODEL_LIMITS = {
  imageSize: 512,
  patchSize: 32,
  scaleFactor: 4,
  visionWidth: 1024,
  visionHeadCount: 16,
  visionLayerCount: 12,
  visionIntermediateWidth: 4096,
  textWidth: 1024,
  queryHeadCount: 16,
  keyValueHeadCount: 16,
  headWidth: 128,
  textLayerCount: 32,
  textIntermediateWidth: 4096,
  vocabularySize: 65535,
  maximumPositionCount: 8192
} as const;

export function resolveSmolVLMModel(id: string, source: SmolVLMModel) {
  const model = {...source};
  for (const [name, limit] of Object.entries(SMOLVLM_MODEL_LIMITS)) {
    validateCapacity(
      id,
      `model.${name}`,
      model[name as keyof typeof SMOLVLM_MODEL_LIMITS],
      1,
      limit
    );
  }
  const patchSide = model.imageSize / model.patchSize;
  validateCapacity(id, 'model.imageSize / model.patchSize', patchSide, 1, 32);
  validateRequirement(
    id,
    patchSide % model.scaleFactor === 0,
    'model.scaleFactor must divide the patch grid side'
  );
  validateRequirement(
    id,
    model.visionWidth % model.visionHeadCount === 0,
    'model.visionHeadCount must divide model.visionWidth'
  );
  validateCapacity(
    id,
    'model.visionWidth / model.visionHeadCount',
    model.visionWidth / model.visionHeadCount,
    1,
    128
  );
  validateRequirement(
    id,
    model.queryHeadCount % model.keyValueHeadCount === 0,
    'model.keyValueHeadCount must divide model.queryHeadCount'
  );
  validateRequirement(
    id,
    model.headWidth % 2 === 0,
    'model.headWidth must be even for split-half RoPE'
  );
  validateFiniteNumber(id, 'model.visionEpsilon', model.visionEpsilon, 2 ** -126);
  validateFiniteNumber(id, 'model.textEpsilon', model.textEpsilon, 2 ** -126);
  validateFiniteNumber(id, 'model.rotaryTheta', model.rotaryTheta, 1);
  validateCapacity(id, 'model.imageTokenId', model.imageTokenId, 0, model.vocabularySize - 1);
  validateRequirement(id, Array.isArray(model.endTokenIds), 'model.endTokenIds must be an array');
  validateCapacity(id, 'model.endTokenIds.length', model.endTokenIds.length, 1, 8);
  const endTokenIds = [...model.endTokenIds];
  for (const [index, token] of endTokenIds.entries()) {
    validateCapacity(id, `model.endTokenIds[${index}]`, token, 0, model.vocabularySize - 1);
  }
  const imageTokenCount = (patchSide / model.scaleFactor) ** 2;
  // The chat template expands at most 256 slots for a single tile.
  validateCapacity(id, 'model image slots per tile', imageTokenCount, 1, 256);
  return {...model, endTokenIds, patchSide, patchCount: patchSide ** 2, imageTokenCount};
}

export type SmolVLMShape = ReturnType<typeof resolveSmolVLMModel>;

export function smolVLMWeightShapes(model: SmolVLMShape): Record<string, readonly number[]> {
  const {
    visionWidth,
    visionIntermediateWidth,
    patchCount,
    patchSize,
    scaleFactor,
    textWidth,
    textIntermediateWidth,
    vocabularySize,
    queryHeadCount,
    keyValueHeadCount,
    headWidth
  } = model;
  const weights: Record<string, readonly number[]> = {
    'model.vision_model.embeddings.patch_embedding.weight': [visionWidth, 3, patchSize, patchSize],
    'model.vision_model.embeddings.patch_embedding.bias': [visionWidth],
    'model.vision_model.embeddings.position_embedding.weight': [patchCount, visionWidth],
    'model.vision_model.post_layernorm.weight': [visionWidth],
    'model.vision_model.post_layernorm.bias': [visionWidth],
    'model.connector.modality_projection.proj.weight': [textWidth, scaleFactor ** 2 * visionWidth],
    'model.text_model.embed_tokens.weight': [vocabularySize, textWidth],
    'model.text_model.norm.weight': [textWidth],
    'lm_head.weight': [vocabularySize, textWidth]
  };
  for (let layer = 0; layer < model.visionLayerCount; layer++) {
    const prefix = `model.vision_model.encoder.layers.${layer}`;
    for (const projection of ['q_proj', 'k_proj', 'v_proj', 'out_proj']) {
      weights[`${prefix}.self_attn.${projection}.weight`] = [visionWidth, visionWidth];
      weights[`${prefix}.self_attn.${projection}.bias`] = [visionWidth];
    }
    for (const norm of ['layer_norm1', 'layer_norm2']) {
      weights[`${prefix}.${norm}.weight`] = [visionWidth];
      weights[`${prefix}.${norm}.bias`] = [visionWidth];
    }
    weights[`${prefix}.mlp.fc1.weight`] = [visionIntermediateWidth, visionWidth];
    weights[`${prefix}.mlp.fc1.bias`] = [visionIntermediateWidth];
    weights[`${prefix}.mlp.fc2.weight`] = [visionWidth, visionIntermediateWidth];
    weights[`${prefix}.mlp.fc2.bias`] = [visionWidth];
  }
  for (let layer = 0; layer < model.textLayerCount; layer++) {
    const prefix = `model.text_model.layers.${layer}`;
    weights[`${prefix}.input_layernorm.weight`] = [textWidth];
    weights[`${prefix}.post_attention_layernorm.weight`] = [textWidth];
    weights[`${prefix}.self_attn.q_proj.weight`] = [queryHeadCount * headWidth, textWidth];
    weights[`${prefix}.self_attn.k_proj.weight`] = [keyValueHeadCount * headWidth, textWidth];
    weights[`${prefix}.self_attn.v_proj.weight`] = [keyValueHeadCount * headWidth, textWidth];
    weights[`${prefix}.self_attn.o_proj.weight`] = [textWidth, queryHeadCount * headWidth];
    weights[`${prefix}.mlp.gate_proj.weight`] = [textIntermediateWidth, textWidth];
    weights[`${prefix}.mlp.up_proj.weight`] = [textIntermediateWidth, textWidth];
    weights[`${prefix}.mlp.down_proj.weight`] = [textWidth, textIntermediateWidth];
  }
  return weights;
}

/** Exact tensor names and checkpoint dimensions, with row-major PyTorch weight order. */
export function getSmolVLMWeightShapes(
  model: SmolVLMModel = SMOLVLM_256M_INSTRUCT
): Readonly<Record<string, readonly number[]>> {
  return smolVLMWeightShapes(resolveSmolVLMModel(SMOLVLM_ID, model));
}

export function smolVLMTensorLength(shape: readonly number[]): number {
  return shape.reduce((size, dimension) => size * dimension, 1);
}
