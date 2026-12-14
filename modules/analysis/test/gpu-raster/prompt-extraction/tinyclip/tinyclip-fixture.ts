// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {
  GPUTinyCLIPEncoderProps,
  TinyCLIPBlockWeights,
  TinyCLIPLinearWeights
} from '../../../../src/raster-analysis/prompt-extraction/tinyclip/gpu-tinyclip-encoder';
import type {GPUTinyCLIPDetectionSelectionOutput} from '../../../../src/raster-analysis/prompt-extraction/tinyclip/gpu-tinyclip-detection-selection';
import {prepareMobileSAMWeights} from '../../../../src/raster-analysis/segment-anything/index';
import {
  getSyntheticMobileSAMWeights,
  SYNTHETIC_MOBILE_SAM_CONFIGURATION
} from '../../segment-anything/mobile-sam-test-data';
import {
  TINYCLIP_CLASS_EMBEDDING,
  TINYCLIP_IMAGE,
  TINYCLIP_IMAGE_POSITIONS,
  TINYCLIP_INPUT_NORM,
  TINYCLIP_OUTPUT_NORM,
  TINYCLIP_PATCH_WEIGHTS,
  TINYCLIP_PROJECTION,
  TINYCLIP_TEST_BLOCK,
  TINYCLIP_TEST_SECOND_BLOCK,
  TINYCLIP_TEST_END,
  TINYCLIP_TEST_EPSILON_PACKED,
  TINYCLIP_TEST_HEAD_COUNT,
  TINYCLIP_TEST_TOKENS,
  TINYCLIP_TEXT_EMBEDDINGS,
  TINYCLIP_TEXT_POSITIONS
} from './tinyclip-oracle';

type Format = 'float32' | 'float32x4' | 'uint32';
export type TinyCLIPTestOutput = <ValueFormat extends Format>(
  name: string,
  format: ValueFormat,
  length: number
) => GraphDataView<ValueFormat>;
export type TinyCLIPTestInputs = {
  floats: (name: string, values: readonly number[]) => GraphDataView<'float32'>;
  integers: (name: string, values: readonly number[]) => GraphDataView<'uint32'>;
};

export function makeTinyCLIPEncoderFixture(
  id: string,
  kind: 'text' | 'image',
  {floats, integers}: TinyCLIPTestInputs,
  output: TinyCLIPTestOutput
): GPUTinyCLIPEncoderProps {
  const float = (name: string, values: readonly number[]) => floats(`${id}-${name}`, values);
  const integer = (name: string, values: readonly number[]) => integers(`${id}-${name}`, values);
  const norm = (name: string, weights: typeof TINYCLIP_INPUT_NORM) => ({
    scale: float(`${name}-scale`, weights.scale),
    shift: float(`${name}-shift`, weights.shift)
  });
  const linear = (
    name: string,
    weights: typeof TINYCLIP_TEST_BLOCK.query
  ): TinyCLIPLinearWeights => ({
    weights: float(`${name}-weights`, weights.weights.flat()),
    bias: float(`${name}-bias`, weights.bias)
  });
  const blocks = [TINYCLIP_TEST_BLOCK, TINYCLIP_TEST_SECOND_BLOCK].map(
    (weights, block): TinyCLIPBlockWeights => ({
      attentionNorm: norm(`block-${block}-attention-norm`, weights.attentionNorm),
      query: linear(`block-${block}-query`, weights.query),
      key: linear(`block-${block}-key`, weights.key),
      value: linear(`block-${block}-value`, weights.value),
      attentionOutput: linear(`block-${block}-attention-out`, weights.attentionOutput),
      feedForwardNorm: norm(`block-${block}-feedforward-norm`, weights.feedForwardNorm),
      feedForwardExpansion: linear(
        `block-${block}-feedforward-expansion`,
        weights.feedForwardExpansion
      ),
      feedForwardOutput: linear(`block-${block}-feedforward-output`, weights.feedForwardOutput)
    })
  );
  return {
    id,
    modelWidth: 4,
    headCount: TINYCLIP_TEST_HEAD_COUNT,
    hiddenWidth: 3,
    embeddingWidth: 3,
    tower:
      kind === 'text'
        ? {
            kind,
            contextLength: 4,
            vocabularySize: 9,
            startTokenId: 1,
            endTokenId: 2,
            tokenIds: integer('tokens', TINYCLIP_TEST_TOKENS),
            endTokenPosition: integer('end', [TINYCLIP_TEST_END]),
            tokenEmbedding: float('token-embedding', TINYCLIP_TEXT_EMBEDDINGS.flat())
          }
        : {
            kind,
            imageSize: 4,
            patchSize: 2,
            image: float('image', TINYCLIP_IMAGE.flat()),
            patchEmbedding: float('patch-embedding', TINYCLIP_PATCH_WEIGHTS.flat()),
            classEmbedding: float('class-embedding', TINYCLIP_CLASS_EMBEDDING),
            inputNorm: norm('image-input-norm', TINYCLIP_INPUT_NORM)
          },
    parameters: float('parameters', [TINYCLIP_TEST_EPSILON_PACKED]),
    positionEmbedding: float(
      'position-embedding',
      (kind === 'text' ? TINYCLIP_TEXT_POSITIONS : TINYCLIP_IMAGE_POSITIONS).flat()
    ),
    blocks,
    outputNorm: norm('output-norm', TINYCLIP_OUTPUT_NORM),
    projection: float('projection', TINYCLIP_PROJECTION.flat()),
    output: {
      pooledEmbedding: output(`${id}-pooled`, 'float32', 3),
      embedding: output(`${id}-embedding`, 'float32', 3),
      status: {complete: output(`${id}-complete`, 'uint32', 1)}
    }
  };
}

export function makeMinimalTextFixture(
  id: string,
  width: number,
  tokenIds: readonly number[],
  inputs: TinyCLIPTestInputs & {output: TinyCLIPTestOutput}
): GPUTinyCLIPEncoderProps {
  const float = (name: string, values: readonly number[]) => inputs.floats(`${id}-${name}`, values);
  const zero = (length: number) => Array<number>(length).fill(0);
  const scale = float('scale', Array<number>(width).fill(1));
  const shift = float('shift', zero(width));
  const normalization = {scale, shift};
  const zeroLinear = {weights: float('zero-linear-weights', zero(width ** 2)), bias: shift};
  return {
    id,
    modelWidth: width,
    headCount: 1,
    hiddenWidth: 1,
    embeddingWidth: width,
    tower: {
      kind: 'text',
      contextLength: tokenIds.length,
      vocabularySize: 9,
      startTokenId: 1,
      endTokenId: 2,
      tokenIds: inputs.integers(`${id}-tokens`, tokenIds),
      endTokenPosition: inputs.integers(`${id}-end`, [tokenIds.indexOf(2)]),
      tokenEmbedding: float('token-embedding', zero(9 * width))
    },
    parameters: float('parameters', [TINYCLIP_TEST_EPSILON_PACKED]),
    positionEmbedding: float('position', zero(tokenIds.length * width)),
    blocks: [
      {
        attentionNorm: normalization,
        query: zeroLinear,
        key: zeroLinear,
        value: zeroLinear,
        attentionOutput: zeroLinear,
        feedForwardNorm: normalization,
        feedForwardExpansion: {
          weights: float('expand', zero(width)),
          bias: float('hidden-bias', [0])
        },
        feedForwardOutput: {weights: float('contract', zero(width)), bias: shift}
      }
    ],
    outputNorm: {scale, shift: float('output-shift', zero(width))},
    projection: float(
      'projection',
      Array.from({length: width ** 2}, (_, index) =>
        Number(Math.floor(index / width) === index % width)
      )
    ),
    output: {
      pooledEmbedding: inputs.output(`${id}-pooled`, 'float32', width),
      embedding: inputs.output(`${id}-embedding`, 'float32', width),
      status: {complete: inputs.output(`${id}-complete`, 'uint32', 1)}
    }
  };
}

/** Two decoder channels paint opposite sides according to the sign of the box's horizontal phase. */
export function makePromptSensitiveMobileSAMWeights() {
  const {values, layout} = getSyntheticMobileSAMWeights();
  const tensors: Readonly<Record<string, {offset: number; shape: readonly number[]}>> =
    layout.tensors;
  function fill(name: string, value: number): void {
    const {offset, shape} = tensors[name];
    values.fill(value, offset, offset + shape.reduce((length, dimension) => length * dimension, 1));
  }
  function set(name: string, index: number, value: number): void {
    values[tensors[name].offset + index] = value;
  }
  for (const name of Object.keys(tensors)) {
    if (name.startsWith('mask_decoder.') || name.startsWith('prompt_encoder.')) fill(name, 0);
  }

  // With zero queries and keys, first-layer attention averages the first horizontal sine
  // channel of the two box corner tokens. Its sign differs for the fixture's opposite boxes.
  const transformer = 'mask_decoder.transformer';
  set('prompt_encoder.pe_layer.positional_encoding_gaussian_matrix', 0, -0.25);
  set(`${transformer}.layers.0.self_attn.v_proj.weight`, 0, 1);
  set(`${transformer}.layers.0.self_attn.out_proj.weight`, 0, 1);
  for (const layer of [0, 1]) {
    for (const norm of [1, 2, 3]) fill(`${transformer}.layers.${layer}.norm${norm}.weight`, 1);
  }
  fill(`${transformer}.norm_final_attn.weight`, 1);
  set(`${transformer}.layers.1.norm4.bias`, 0, 1);

  // First upscaler alternates which feature channel is high in each column.
  // The second copies those feature channels to both child columns.
  for (const row of [0, 1]) {
    set('mask_decoder.output_upscaling.0.weight', row * 2, 1);
    set('mask_decoder.output_upscaling.0.weight', 4 + row * 2 + 1, 1);
  }
  fill('mask_decoder.output_upscaling.1.weight', 1);
  for (const child of [0, 1, 2, 3]) {
    set('mask_decoder.output_upscaling.3.weight', child, 1);
    set('mask_decoder.output_upscaling.3.weight', 12 + child, 1);
  }

  const mask = 'mask_decoder.output_hypernetworks_mlps.0';
  const score = 'mask_decoder.iou_prediction_head';
  // A signed channel passes through the ReLUs as positive and negative parts.
  for (const head of [mask, score]) {
    set(`${head}.layers.0.weight`, 0, 1);
    set(`${head}.layers.0.weight`, 16, -1);
    set(`${head}.layers.1.weight`, 0, 1);
    set(`${head}.layers.1.weight`, 17, 1);
  }
  for (const [index, coefficient] of [
    [0, 1],
    [1, -1],
    [16, -1],
    [17, 1]
  ]) {
    set(`${mask}.layers.2.weight`, index, coefficient);
  }
  set(`${score}.layers.2.weight`, 0, 0.125);
  set(`${score}.layers.2.weight`, 1, -0.125);
  set(`${score}.layers.2.bias`, 0, 0.5);
  return prepareMobileSAMWeights(values, layout, SYNTHETIC_MOBILE_SAM_CONFIGURATION);
}

export function makeTinyCLIPSelectionOutput(
  output: TinyCLIPTestOutput,
  capacity: number,
  id = 'selected'
): GPUTinyCLIPDetectionSelectionOutput {
  return {
    scores: output(`${id}-scores`, 'float32', capacity),
    boxes: output(`${id}-boxes`, 'float32x4', capacity),
    objectRows: output(`${id}-rows`, 'uint32', capacity),
    objectIds: output(`${id}-ids`, 'uint32', capacity),
    status: {
      complete: output(`${id}-complete`, 'uint32', 1),
      count: output(`${id}-count`, 'uint32', 1),
      requiredCount: output(`${id}-required-count`, 'uint32', 1),
      overflow: output(`${id}-overflow`, 'uint32', 1)
    }
  };
}
