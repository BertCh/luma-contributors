// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {getWGSLKernelBinding} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUNeuralRotaryEmbedding,
  type GPUNeuralRotaryTable
} from '../../analysis-core/neural-kernels/index';
import {createGPUNeuralPrefillAttention} from '../../analysis-core/neural-kernels/gpu-neural-flash-attention';
import {
  GPUNeuralDecodeAttention,
  GPUNeuralKeyValueCache,
  GPUNeuralMatVec,
  GPUNeuralRMSNorm,
  GPUNeuralSwiGLU,
  type GPUNeuralKeyValueCacheState
} from '../../analysis-core/neural-kernels/decode/index';
import {
  smolVLMFloatSlice,
  type SmolVLMFloatView,
  type SmolVLMKernelContext,
  type SmolVLMUintView
} from './smolvlm-kernels';
import {useSmolVLMGroupedPrefill, type SmolVLMShape} from './smolvlm-parameters';

type SmolVLMDecodeInput =
  | {
      kind: 'prompt';
      tokenIds: Uint32Array;
      imageOrdinals: Uint32Array;
      imageTokens?: SmolVLMFloatView;
    }
  | {kind: 'token'; tokenId: SmolVLMUintView; position: SmolVLMUintView};

const TEXT_PREFIX = 'model.text_model';

export function createSmolVLMCaches<Parameters>(
  context: SmolVLMKernelContext<Parameters>,
  model: SmolVLMShape,
  capacity: number
): GPUNeuralKeyValueCacheState[] {
  const {keyValueHeadCount, headWidth, textLayerCount} = model;
  const size = capacity * keyValueHeadCount * headWidth;
  return Array.from({length: textLayerCount}, () => ({
    capacity,
    keyValueHeadCount,
    queryWidth: headWidth,
    valueWidth: headWidth,
    key: context.floats('cache-keys', size),
    values: context.floats('cache-values', size),
    status: {count: context.uints('cache-count')}
  }));
}

export function decodeSmolVLM<Parameters>(
  context: SmolVLMKernelContext<Parameters>,
  model: SmolVLMShape,
  caches: readonly GPUNeuralKeyValueCacheState[],
  rotary: GPUNeuralRotaryTable,
  epsilon: SmolVLMFloatView,
  input: SmolVLMDecodeInput,
  logits: SmolVLMFloatView,
  observe?: (stage: string, view: SmolVLMFloatView) => void
) {
  const {
    graph,
    device,
    floats,
    uints,
    weight,
    kernel,
    checked,
    name,
    complete,
    permuteHeads,
    matrix
  } = context;
  const {textWidth, textIntermediateWidth, headWidth, queryHeadCount, keyValueHeadCount} = model;
  const prefill = input.kind === 'prompt';
  const rowCount = prefill ? input.tokenIds.length : 1;
  const headsPerGroup = queryHeadCount / keyValueHeadCount;
  const groupedPrefill = useSmolVLMGroupedPrefill(model, rowCount);
  const queryRowsPerKeyHead = groupedPrefill ? rowCount * headsPerGroup : rowCount;
  const embedding = weight(`${TEXT_PREFIX}.embed_tokens.weight`);
  const cacheComplete = uints('cache-complete');
  const cacheOverflow = uints('cache-overflow');

  let hidden = floats('input-embeddings', rowCount * textWidth);
  const embeddingBindings = [
    getWGSLKernelBinding('embedding', embedding),
    getWGSLKernelBinding('values', hidden, 'read_write')
  ];
  if (prefill) {
    const {tokenIds, imageOrdinals, imageTokens} = input;
    const promptCount = tokenIds.length;
    const promptConstants = Array.from(tokenIds, token => `${token}u`).join(', ');
    const imageConstants = Array.from(imageOrdinals, ordinal => `${ordinal}u`).join(', ');
    kernel('interleave-image-and-text', {
      invocationCount: hidden.length,
      bindings: [
        ...embeddingBindings,
        ...(imageTokens ? [getWGSLKernelBinding('imageTokens', imageTokens)] : [])
      ],
      declarations: `
const PROMPT_TOKENS = array<u32, ${promptCount}>(${promptConstants});
${imageTokens ? `const IMAGE_ORDINALS = array<u32, ${promptCount}>(${imageConstants});` : ''}`,
      body: `
  let row = index / ${textWidth}u;
  let channel = index % ${textWidth}u;
  let token = PROMPT_TOKENS[row];
  ${
    imageTokens
      ? `
  if (token == ${model.imageTokenId}u) {
    values[valuesOffset + index] = imageTokens[imageTokensOffset + IMAGE_ORDINALS[row] * ${textWidth}u + channel];
    return;
  }`
      : ''
  }
  values[valuesOffset + index] = embedding[embeddingOffset + token * ${textWidth}u + channel];`
    });
  } else {
    kernel('generated-token-embedding', {
      invocationCount: hidden.length,
      bindings: [...embeddingBindings, getWGSLKernelBinding('tokenId', input.tokenId)],
      body: `
  let token = tokenId[tokenIdOffset];
  values[valuesOffset + index] = embedding[embeddingOffset + token * ${textWidth}u + index];`
    });
  }

  const mask = prefill ? floats('prefill-causal-mask', queryRowsPerKeyHead * rowCount) : undefined;
  if (mask) {
    kernel('prefill-causal-mask', {
      invocationCount: mask.length,
      bindings: [getWGSLKernelBinding('mask', mask, 'read_write')],
      body: `
  let keyPosition = index % ${rowCount}u;
  let queryPosition = (index / ${rowCount}u) % ${rowCount}u;
  mask[maskOffset + index] = bitcast<f32>(select(0xff800000u, 0u, keyPosition <= queryPosition));`
    });
  }

  const normalize = (valuesIn: SmolVLMFloatView, tensor: string) => {
    const values = floats('text-rms-norm', valuesIn.length);
    checked(
      new GPUNeuralRMSNorm({
        id: name('text-rms-norm'),
        device,
        rowCount: valuesIn.length / textWidth,
        width: textWidth,
        input: valuesIn,
        scale: weight(`${tensor}.weight`),
        parameters: epsilon,
        output: {values, status: {complete}}
      })
    );
    return values;
  };
  const projectVector = (
    label: string,
    valuesIn: SmolVLMFloatView,
    values: SmolVLMFloatView,
    tensor: string
  ) => {
    checked(
      new GPUNeuralMatVec({
        id: name(label),
        device,
        inputWidth: valuesIn.length,
        outputWidth: values.length,
        input: valuesIn,
        weights: {format: 'float32', values: weight(`${tensor}.weight`)},
        output: {values, status: {complete}}
      })
    );
    return values;
  };
  const project = (
    label: string,
    valuesIn: SmolVLMFloatView,
    width: number,
    tensor: string,
    residual?: SmolVLMFloatView
  ) => {
    if (prefill) return matrix(label, valuesIn, rowCount, width, tensor, {residual});
    const values = projectVector(label, valuesIn, floats(label, width), tensor);
    if (!residual) return values;
    const sum = floats('residual', width);
    kernel('add-text-residual', {
      invocationCount: width,
      bindings: [
        getWGSLKernelBinding('projection', values),
        getWGSLKernelBinding('residual', residual),
        getWGSLKernelBinding('sum', sum, 'read_write')
      ],
      body: 'sum[sumOffset + index] = projection[projectionOffset + index] + residual[residualOffset + index];'
    });
    return sum;
  };
  const rotate = (valuesIn: SmolVLMFloatView, headCount: number) => {
    const values = floats('rotated', valuesIn.length);
    checked(
      new GPUNeuralRotaryEmbedding({
        id: name('rotary'),
        device,
        input: valuesIn,
        sequenceCount: headCount,
        positionCount: rowCount,
        width: headWidth,
        rotary,
        parameters: prefill ? undefined : input.position,
        output: {values, status: {complete}}
      })
    );
    return values;
  };

  for (const [layer, cache] of caches.entries()) {
    const prefix = `${TEXT_PREFIX}.layers.${layer}`;
    const normalized = normalize(hidden, `${prefix}.input_layernorm`);
    const heads = (projection: string, headCount: number) =>
      permuteHeads(
        projection,
        project(projection, normalized, headCount * headWidth, `${prefix}.self_attn.${projection}`),
        rowCount,
        headCount,
        headWidth,
        true
      );
    const query = rotate(heads('q_proj', queryHeadCount), queryHeadCount);
    const key = rotate(heads('k_proj', keyValueHeadCount), keyValueHeadCount);
    const inputValues = heads('v_proj', keyValueHeadCount);
    if (prefill) {
      kernel('reset-cache', {
        invocationCount: 1,
        bindings: [getWGSLKernelBinding('cacheCount', cache.status.count, 'read_write')],
        body: 'cacheCount[cacheCountOffset] = 0u;'
      });
    }
    checked(
      new GPUNeuralKeyValueCache({
        id: name('append-cache'),
        device,
        operation: 'append',
        tokenCount: rowCount,
        key,
        inputValues,
        output: {cache, status: {complete: cacheComplete, overflow: cacheOverflow}}
      }),
      cacheComplete
    );

    const attention = floats('text-attention', query.length);
    const attentionOutput = {values: attention, status: {complete}};
    if (mask && groupedPrefill) {
      // Consecutive Q heads belonging to a K/V head are stacked as independent query rows.
      // The mask repeats across those groups and broadcasts across K/V heads.
      checked(
        createGPUNeuralPrefillAttention({
          id: name('prefill-attention'),
          device,
          batchSize: 1,
          headCount: keyValueHeadCount,
          queryCount: queryRowsPerKeyHead,
          keyCount: rowCount,
          queryWidth: headWidth,
          valueWidth: headWidth,
          query,
          key,
          inputValues,
          mask: {values: mask, shape: [1, 1, queryRowsPerKeyHead, rowCount]},
          output: attentionOutput
        })
      );
    } else if (mask) {
      // Long prefixes use one query head per dispatch to bound the tiled summary buffers.
      const headWords = rowCount * headWidth;
      for (let queryHead = 0; queryHead < queryHeadCount; queryHead++) {
        const keyHead = Math.floor(queryHead / headsPerGroup);
        const slice = (view: SmolVLMFloatView, head: number) =>
          smolVLMFloatSlice(graph, view, head * headWords, headWords);
        checked(
          createGPUNeuralPrefillAttention({
            id: name('prefill-attention-head'),
            device,
            batchSize: 1,
            headCount: 1,
            queryCount: rowCount,
            keyCount: rowCount,
            queryWidth: headWidth,
            valueWidth: headWidth,
            query: slice(query, queryHead),
            key: slice(key, keyHead),
            inputValues: slice(inputValues, keyHead),
            mask: {values: mask, shape: [1, 1, rowCount, rowCount]},
            output: {values: slice(attention, queryHead), status: {complete}}
          })
        );
      }
    } else if (input.kind === 'token') {
      checked(
        new GPUNeuralDecodeAttention({
          id: name('decode-attention'),
          device,
          queryHeadCount,
          query,
          cache,
          queryPosition: input.position,
          cacheComplete,
          output: attentionOutput
        })
      );
    }
    const attentionRows = permuteHeads(
      'text-attention-rows',
      attention,
      rowCount,
      queryHeadCount,
      headWidth,
      false
    );
    const afterAttention = project(
      'text-attention-project',
      attentionRows,
      textWidth,
      `${prefix}.self_attn.o_proj`,
      hidden
    );
    const feedInput = normalize(afterAttention, `${prefix}.post_attention_layernorm`);
    const gate = project(
      'text-feed-gate',
      feedInput,
      textIntermediateWidth,
      `${prefix}.mlp.gate_proj`
    );
    const up = project(
      'text-feed-expand',
      feedInput,
      textIntermediateWidth,
      `${prefix}.mlp.up_proj`
    );
    const activated = floats('text-swiglu', gate.length);
    checked(
      new GPUNeuralSwiGLU({
        id: name('text-swiglu'),
        device,
        width: gate.length,
        gate,
        up,
        output: {values: activated, status: {complete}}
      })
    );
    hidden = project(
      'text-feed-project',
      activated,
      textWidth,
      `${prefix}.mlp.down_proj`,
      afterAttention
    );
    observe?.(`layer-${layer}`, hidden);
  }

  let last = hidden;
  if (rowCount > 1) {
    last = floats('last-token', textWidth);
    kernel('select-last-prompt-row', {
      invocationCount: textWidth,
      bindings: [
        getWGSLKernelBinding('hidden', hidden),
        getWGSLKernelBinding('last', last, 'read_write')
      ],
      body: `last[lastOffset + index] = hidden[hiddenOffset + ${(rowCount - 1) * textWidth}u + index];`
    });
  }
  projectVector('language-model-head', normalize(last, `${TEXT_PREFIX}.norm`), logits, 'lm_head');
  observe?.('logits', logits);
}
