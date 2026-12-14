// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  getNeuralSafetensorsFloat32,
  parseNeuralSafetensors,
  type NeuralSafetensorsTensor
} from '../../analysis-core/neural-kernels/index';
import {
  FLORENCE2_BASE_MODEL,
  FLORENCE2_EMBEDDING_SHARD_ROWS,
  FLORENCE2_ID,
  resolveFlorence2Model,
  type Florence2Model
} from './florence2-parameters';

export type Florence2Stage = 'encode' | 'decode';
export type GPUFlorence2Weights = Readonly<Record<string, GraphDataView<'float32'>>>;
export type Florence2TensorLayout = Readonly<Record<string, readonly number[]>>;

const LANGUAGE_MODEL = 'language_model.model';
export const FLORENCE2_SHARED_EMBEDDINGS = `${LANGUAGE_MODEL}.shared.weight`;
export const FLORENCE2_LOGIT_BIAS = 'language_model.final_logits_bias';

export function getFlorence2EmbeddingShards(model: Florence2Model) {
  return Array.from(
    {length: Math.ceil(model.vocabularySize / FLORENCE2_EMBEDDING_SHARD_ROWS)},
    (_, index) => {
      const start = index * FLORENCE2_EMBEDDING_SHARD_ROWS;
      return {
        name: `${FLORENCE2_SHARED_EMBEDDINGS}.${index}`,
        start,
        rowCount: Math.min(FLORENCE2_EMBEDDING_SHARD_ROWS, model.vocabularySize - start)
      };
    }
  );
}

export function getFlorence2LanguagePrefix(side: 'encoder' | 'decoder'): string {
  return `${LANGUAGE_MODEL}.${side}`;
}

/** Layout uses the original Microsoft checkpoint names, except for the row-sharded shared table. */
export function getFlorence2WeightLayout(
  stage: Florence2Stage,
  model = FLORENCE2_BASE_MODEL
): Florence2TensorLayout {
  validateRequirement(
    FLORENCE2_ID,
    stage === 'encode' || stage === 'decode',
    'stage must be encode or decode'
  );
  return planFlorence2WeightLayout(stage, resolveFlorence2Model(FLORENCE2_ID, model));
}

export function planFlorence2WeightLayout(
  stage: Florence2Stage,
  model: Florence2Model
): Florence2TensorLayout {
  const shapes: Record<string, number[]> = {};
  const addLinear = (prefix: string, inputWidth: number, outputWidth: number) => {
    shapes[`${prefix}.weight`] = [outputWidth, inputWidth];
    shapes[`${prefix}.bias`] = [outputWidth];
  };
  const addNorm = (prefix: string, width: number) => {
    shapes[`${prefix}.weight`] = [width];
    shapes[`${prefix}.bias`] = [width];
  };
  const addAttention = (
    prefix: string,
    projections: readonly string[] = ['q_proj', 'k_proj', 'v_proj', 'out_proj']
  ) => {
    for (const projection of projections) {
      addLinear(`${prefix}.${projection}`, model.width, model.width);
    }
    addNorm(`${prefix}_layer_norm`, model.width);
  };

  for (const {name, rowCount} of getFlorence2EmbeddingShards(model)) {
    shapes[name] = [rowCount, model.width];
  }
  if (stage === 'encode') {
    let inputWidth = 3;
    model.visionStages.forEach((vision, stageIndex) => {
      const {width, patchSize, patchPrenorm} = vision;
      const patch = `vision_tower.convs.${stageIndex}`;
      shapes[`${patch}.proj.weight`] = [width, inputWidth, patchSize, patchSize];
      shapes[`${patch}.proj.bias`] = [width];
      addNorm(`${patch}.norm`, patchPrenorm ? inputWidth : width);
      for (let block = 0; block < vision.depth; block++) {
        for (const kind of ['spatial', 'channel'] as const) {
          const prefix = `vision_tower.blocks.${stageIndex}.${block}.${kind}_block`;
          const attention = `${prefix}.${kind === 'spatial' ? 'window' : 'channel'}_attn`;
          for (const convolution of ['conv1', 'conv2']) {
            const depthwise = `${prefix}.${convolution}.fn.dw`;
            shapes[`${depthwise}.weight`] = [width, 1, 3, 3];
            shapes[`${depthwise}.bias`] = [width];
          }
          addNorm(`${attention}.norm`, width);
          addLinear(`${attention}.fn.qkv`, width, 3 * width);
          addLinear(`${attention}.fn.proj`, width, width);
          addNorm(`${prefix}.ffn.norm`, width);
          addLinear(`${prefix}.ffn.fn.net.fc1`, width, 4 * width);
          addLinear(`${prefix}.ffn.fn.net.fc2`, 4 * width, width);
        }
      }
      inputWidth = width;
    });
    shapes['image_pos_embed.column_embeddings.weight'] = [model.imagePositionCount, inputWidth / 2];
    shapes['image_pos_embed.row_embeddings.weight'] = [model.imagePositionCount, inputWidth / 2];
    shapes['image_projection'] = [inputWidth, model.width];
    addNorm('image_proj_norm', model.width);
    for (let layer = 0; layer < model.decoderLayerCount; layer++) {
      const attention = `${getFlorence2LanguagePrefix('decoder')}.layers.${layer}.encoder_attn`;
      for (const projection of ['k_proj', 'v_proj'])
        addLinear(`${attention}.${projection}`, model.width, model.width);
    }
  } else {
    shapes[FLORENCE2_LOGIT_BIAS] = [1, model.vocabularySize];
  }

  const side = stage === 'encode' ? 'encoder' : 'decoder';
  const prefix = getFlorence2LanguagePrefix(side);
  shapes[`${prefix}.embed_positions.weight`] = [model.positionCount + 2, model.width];
  addNorm(`${prefix}.layernorm_embedding`, model.width);
  for (let layer = 0; layer < model[`${side}LayerCount`]; layer++) {
    const block = `${prefix}.layers.${layer}`;
    addAttention(`${block}.self_attn`);
    if (stage === 'decode') addAttention(`${block}.encoder_attn`, ['q_proj', 'out_proj']);
    const hiddenWidth = model[`${side}FeedForwardWidth`];
    addLinear(`${block}.fc1`, model.width, hiddenWidth);
    addLinear(`${block}.fc2`, hiddenWidth, model.width);
    addNorm(`${block}.final_layer_norm`, model.width);
  }
  for (const shape of Object.values(shapes)) Object.freeze(shape);
  return Object.freeze(shapes);
}

/** Converts one caller-supplied checkpoint tensor or vocabulary shard at a time for upload. */
export function* readFlorence2WeightData(
  source: ArrayBuffer | Uint8Array,
  stage: Florence2Stage,
  model = FLORENCE2_BASE_MODEL
): Generator<{name: string; values: Float32Array}> {
  const resolved = resolveFlorence2Model(FLORENCE2_ID, model);
  const layout = getFlorence2WeightLayout(stage, resolved);
  const {tensors} = parseNeuralSafetensors(source);
  const shared =
    tensors.get(FLORENCE2_SHARED_EMBEDDINGS) ??
    tensors.get(`${LANGUAGE_MODEL}.encoder.embed_tokens.weight`) ??
    tensors.get(`${LANGUAGE_MODEL}.decoder.embed_tokens.weight`) ??
    tensors.get('language_model.lm_head.weight');
  const shards = new Map(getFlorence2EmbeddingShards(resolved).map(shard => [shard.name, shard]));
  const inputs = Object.entries(layout).map(([name, shape]) => {
    const shard = shards.get(name);
    const tensor = shard ? shared : tensors.get(name);
    if (tensor === undefined && name === FLORENCE2_LOGIT_BIAS) return {name};
    const expected = shard ? [resolved.vocabularySize, resolved.width] : shape;
    validateRequirement(
      FLORENCE2_ID,
      tensor !== undefined &&
        tensor.shape.length === expected.length &&
        expected.every((axis, index) => tensor.shape[index] === axis),
      `weights.${name} must have checkpoint shape [${expected}]`
    );
    const {dtype, data} = tensor;
    validateRequirement(
      FLORENCE2_ID,
      dtype === 'F16' || dtype === 'BF16' || dtype === 'F32',
      `weights.${name} checkpoint dtype must be F16, BF16 or F32`
    );
    const bytesPerWord = dtype === 'F32' ? 4 : 2;
    const slice: NeuralSafetensorsTensor = shard
      ? {
          dtype,
          shape,
          data: new DataView(
            data.buffer,
            data.byteOffset + shard.start * resolved.width * bytesPerWord,
            shard.rowCount * resolved.width * bytesPerWord
          )
        }
      : tensor;
    return {name, tensor: slice};
  });
  for (const {name, tensor} of inputs) {
    yield {
      name,
      values: tensor
        ? getNeuralSafetensorsFloat32(tensor)
        : new Float32Array(resolved.vocabularySize)
    };
  }
}
