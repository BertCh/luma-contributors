// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {getWGSLKernelBinding} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUNeuralConvolution,
  GPUNeuralFlashAttention,
  GPUNeuralResidualLayerNorm
} from '../../analysis-core/neural-kernels/index';
import type {GPUModelTensorInputOutput} from '../model-tensor/index';
import {
  SMOLVLM_HEALTH,
  smolVLMFloatSlice,
  type SmolVLMFloatView,
  type SmolVLMKernelContext
} from './smolvlm-kernels';
import {getSmolVLMVisionHeadsPerBatch, type SmolVLMShape} from './smolvlm-parameters';

/**
 * Prepared model tensor port. SmolVLM requires packed float32 [1, 3, side, side],
 * checkpoint normalization, and valid pixels throughout the tile.
 */
export type GPUSmolVLMTensorTile = GPUModelTensorInputOutput;

export type SmolVLMTile = Omit<GPUSmolVLMTensorTile, 'tensor'> & {tensor: GraphDataView<'float32'>};

const VISION_PREFIX = 'model.vision_model';

export function encodeSmolVLMVision<Parameters>(
  context: SmolVLMKernelContext<Parameters>,
  model: SmolVLMShape,
  tiles: readonly SmolVLMTile[],
  epsilon: SmolVLMFloatView,
  observe?: (stage: string, view: SmolVLMFloatView) => void
): SmolVLMFloatView | undefined {
  if (!tiles.length) return undefined;
  const {
    imageSize,
    patchSize,
    patchCount,
    patchSide,
    visionWidth,
    visionHeadCount,
    visionLayerCount,
    visionIntermediateWidth,
    scaleFactor,
    textWidth,
    imageTokenCount
  } = model;
  const {graph, device, name, weight, floats, complete, checked, kernel, matrix, permuteHeads} =
    context;
  const headWidth = visionWidth / visionHeadCount;
  const headsPerBatch = getSmolVLMVisionHeadsPerBatch(model);
  const wordsPerHead = patchCount * headWidth;
  const imageTokens = floats('image-tokens', tiles.length * imageTokenCount * textWidth);
  const normalize = (input: SmolVLMFloatView, tensor: string) => {
    const values = floats('vision-layer-norm', input.length);
    checked(
      new GPUNeuralResidualLayerNorm({
        id: name('vision-layer-norm'),
        device,
        input,
        rowCount: patchCount,
        width: visionWidth,
        scale: weight(`${tensor}.weight`),
        shift: weight(`${tensor}.bias`),
        parameters: epsilon,
        output: {values, status: {complete}}
      })
    );
    return values;
  };

  for (const [tileIndex, tile] of tiles.entries()) {
    const {tensor: pixels, validity, status} = tile;
    context.check(status.complete);
    kernel('check-tile-validity', {
      invocationCount: imageSize ** 2,
      bindings: [
        getWGSLKernelBinding('validity', validity),
        getWGSLKernelBinding('state', context.state, 'atomic')
      ],
      body: `if (validity[validityOffset + index] == 0u) {
  atomicAnd(&state[stateOffset + ${SMOLVLM_HEALTH}u], 0u);
}`
    });
    observe?.(`vision-${tileIndex}-pixels`, pixels);
    const patchChannels = floats('patch-channels', patchCount * visionWidth);
    checked(
      new GPUNeuralConvolution({
        id: name('patch-convolution'),
        device,
        input: pixels,
        shape: {
          batchSize: 1,
          inputChannels: 3,
          outputChannels: visionWidth,
          inputHeight: imageSize,
          inputWidth: imageSize,
          kernelWidth: patchSize,
          kernelHeight: patchSize,
          strideX: patchSize,
          strideY: patchSize
        },
        weights: {
          format: 'float32',
          values: weight(`${VISION_PREFIX}.embeddings.patch_embedding.weight`)
        },
        bias: weight(`${VISION_PREFIX}.embeddings.patch_embedding.bias`),
        output: {values: patchChannels, status: {complete}}
      })
    );
    let hidden = floats('patch-tokens', patchChannels.length);
    kernel('add-learned-position', {
      invocationCount: hidden.length,
      bindings: [
        getWGSLKernelBinding('patchChannels', patchChannels),
        getWGSLKernelBinding(
          'positionWeights',
          weight(`${VISION_PREFIX}.embeddings.position_embedding.weight`)
        ),
        getWGSLKernelBinding('values', hidden, 'read_write')
      ],
      body: `
  let position = index / ${visionWidth}u;
  let channel = index % ${visionWidth}u;
  values[valuesOffset + index] = patchChannels[patchChannelsOffset + channel * ${patchCount}u + position]
    + positionWeights[positionWeightsOffset + index];`
    });

    for (let layer = 0; layer < visionLayerCount; layer++) {
      const prefix = `${VISION_PREFIX}.encoder.layers.${layer}`;
      const normalized = normalize(hidden, `${prefix}.layer_norm1`);
      const project = (projection: string) =>
        permuteHeads(
          projection,
          matrix(
            projection,
            normalized,
            patchCount,
            visionWidth,
            `${prefix}.self_attn.${projection}`,
            {bias: true}
          ),
          patchCount,
          visionHeadCount,
          headWidth,
          true
        );
      const query = project('q_proj');
      const key = project('k_proj');
      const inputValues = project('v_proj');
      const attention = floats('vision-attention', query.length);
      for (let firstHead = 0; firstHead < visionHeadCount; firstHead += headsPerBatch) {
        const headCount = Math.min(headsPerBatch, visionHeadCount - firstHead);
        const slice = (view: SmolVLMFloatView) =>
          smolVLMFloatSlice(graph, view, firstHead * wordsPerHead, headCount * wordsPerHead);
        checked(
          new GPUNeuralFlashAttention({
            id: name('vision-attention'),
            device,
            batchSize: 1,
            headCount,
            queryCount: patchCount,
            keyCount: patchCount,
            queryWidth: headWidth,
            valueWidth: headWidth,
            query: slice(query),
            key: slice(key),
            inputValues: slice(inputValues),
            output: {values: slice(attention), status: {complete}}
          })
        );
      }
      const attentionRows = permuteHeads(
        'vision-attention-rows',
        attention,
        patchCount,
        visionHeadCount,
        headWidth,
        false
      );
      const afterAttention = matrix(
        'vision-attention-project',
        attentionRows,
        patchCount,
        visionWidth,
        `${prefix}.self_attn.out_proj`,
        {bias: true, residual: hidden}
      );
      const feedInput = normalize(afterAttention, `${prefix}.layer_norm2`);
      const expanded = matrix(
        'vision-feed-expand',
        feedInput,
        patchCount,
        visionIntermediateWidth,
        `${prefix}.mlp.fc1`,
        {bias: true, activation: 'gelu'}
      );
      hidden = matrix(
        'vision-feed-project',
        expanded,
        patchCount,
        visionWidth,
        `${prefix}.mlp.fc2`,
        {bias: true, residual: afterAttention}
      );
      observe?.(`vision-${tileIndex}-layer-${layer}`, hidden);
    }

    const normalized = normalize(hidden, `${VISION_PREFIX}.post_layernorm`);
    const shuffledSide = patchSide / scaleFactor;
    const shuffledWidth = visionWidth * scaleFactor ** 2;
    const shuffled = floats('shuffled', normalized.length);
    kernel('pixel-shuffle', {
      invocationCount: shuffled.length,
      bindings: [
        getWGSLKernelBinding('features', normalized),
        getWGSLKernelBinding('shuffled', shuffled, 'read_write')
      ],
      body: `
  let imageRow = index / ${shuffledWidth}u;
  let localPatch = index / ${visionWidth}u % ${scaleFactor ** 2}u;
  let patchRow = imageRow / ${shuffledSide}u * ${scaleFactor}u + localPatch / ${scaleFactor}u;
  let patchColumn = imageRow % ${shuffledSide}u * ${scaleFactor}u + localPatch % ${scaleFactor}u;
  let source = (patchRow * ${patchSide}u + patchColumn) * ${visionWidth}u + index % ${visionWidth}u;
  shuffled[shuffledOffset + index] = features[featuresOffset + source];`
    });
    const projected = matrix(
      'modality-projection',
      shuffled,
      imageTokenCount,
      textWidth,
      'model.connector.modality_projection.proj'
    );
    observe?.(`vision-${tileIndex}-connector`, projected);
    kernel('store-image-tokens', {
      invocationCount: projected.length,
      bindings: [
        getWGSLKernelBinding('projected', projected),
        getWGSLKernelBinding('imageTokens', imageTokens, 'read_write')
      ],
      body: `imageTokens[imageTokensOffset + ${tileIndex * projected.length}u + index] = projected[projectedOffset + index];`
    });
  }
  return imageTokens;
}
