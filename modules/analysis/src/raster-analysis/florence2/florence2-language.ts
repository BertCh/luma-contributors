// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {GPUNeuralMatMul} from '../../analysis-core/neural-kernels/index';
import {
  GPUNeuralDecodeAttention,
  GPUNeuralKeyValueCache,
  GPUNeuralTokenSampling,
  type GPUNeuralKeyValueCacheState
} from '../../analysis-core/neural-kernels/decode/index';
import type {GPUFlorence2DecodeProps, GPUFlorence2EncodeProps} from './gpu-florence2';
import type {
  Florence2Binding,
  Florence2FloatView,
  Florence2Nodes,
  Florence2UintView
} from './florence2-nodes';
import {
  FLORENCE2_LOGIT_BIAS,
  getFlorence2EmbeddingShards,
  getFlorence2LanguagePrefix
} from './florence2-weights';
import type {Florence2Model} from './florence2-parameters';

type Tensor = {values: Florence2FloatView; rows: number; width: number};

function addTextEmbeddings<Parameters>(
  builder: Florence2Nodes<Parameters>,
  tokens: Florence2UintView,
  model: Florence2Model,
  prefix: string,
  image?: Tensor,
  tokenPosition?: Florence2UintView
): Tensor {
  const {width, positionCount} = model;
  const imageRows = image?.rows ?? 0;
  const rows = imageRows + tokens.length;
  const values = builder.float('text-embeddings', rows * width);
  const positions = builder.weight(`${prefix}.embed_positions.weight`);
  if (image) {
    builder.kernel(
      'image-prefix',
      imageRows * width,
      [
        ['source', image.values],
        ['positions', positions],
        ['destination', values, 'read_write']
      ],
      `
      destination[destinationOffset + index] =
        source[sourceOffset + index] + positions[positionsOffset + ${2 * width}u + index];
    `
    );
  }
  for (const {name, start, rowCount} of getFlorence2EmbeddingShards(model)) {
    const bindings: Florence2Binding[] = [
      ['tokens', tokens],
      ['table', builder.weight(name)],
      ['positions', positions],
      ['destination', values, 'read_write']
    ];
    if (tokenPosition) bindings.push(['tokenPosition', tokenPosition]);
    builder.kernel(
      'embed-token-shard',
      tokens.length * width,
      bindings,
      `
      let row = index / ${width}u;
      let channel = index % ${width}u;
      let token = tokens[tokensOffset + row];
      let absoluteRow = ${tokenPosition ? 'tokenPosition[tokenPositionOffset]' : `row + ${imageRows}u`};
      let destinationWord = destinationOffset + ${imageRows * width}u + index;
      ${start === 0 ? 'destination[destinationWord] = getNaN();' : ''}
      if (token >= ${start}u && token < ${start + rowCount}u && absoluteRow < ${positionCount}u) {
        destination[destinationWord] = table[tableOffset + (token - ${start}u) * ${width}u + channel]
          + positions[positionsOffset + (absoluteRow + 2u) * ${width}u + channel];
      }
    `,
      start === 0 ? GET_NAN_WGSL : undefined
    );
  }
  return builder.normalize({values, rows, width}, `${prefix}.layernorm_embedding`);
}

function attentionBlock<Parameters>(
  builder: Florence2Nodes<Parameters>,
  source: Tensor,
  memoryRows: number,
  name: string,
  headCount: number,
  key: Florence2FloatView,
  value: Florence2FloatView
): Tensor {
  const {rows, width} = source;
  const query = builder.moveHeads(builder.linear(source, `${name}.q_proj`, width), headCount, true);
  const attended = builder.attention(
    1,
    headCount,
    rows,
    memoryRows,
    width / headCount,
    query.values,
    key,
    value
  );
  const merged = builder.moveHeads({...source, values: attended}, headCount, false);
  const projected = builder.linear(merged, `${name}.out_proj`, width);
  return builder.normalize(projected, `${name}_layer_norm`, source.values);
}

export function addFlorence2Encoder<Parameters>(
  builder: Florence2Nodes<Parameters>,
  props: GPUFlorence2EncodeProps,
  model: Florence2Model,
  image: Tensor
): void {
  const prefix = getFlorence2LanguagePrefix('encoder');
  let source = addTextEmbeddings(builder, props.promptTokens, model, prefix, image);
  for (let layer = 0; layer < model.encoderLayerCount; layer++) {
    const name = `${prefix}.layers.${layer}`;
    const attention = `${name}.self_attn`;
    const key = builder.moveHeads(
      builder.linear(source, `${attention}.k_proj`, model.width),
      model.encoderHeadCount,
      true
    );
    const value = builder.moveHeads(
      builder.linear(source, `${attention}.v_proj`, model.width),
      model.encoderHeadCount,
      true
    );
    const attended = attentionBlock(
      builder,
      source,
      source.rows,
      attention,
      model.encoderHeadCount,
      key.values,
      value.values
    );
    source = builder.normalize(
      builder.feedForward(attended, `${name}.fc1`, `${name}.fc2`, model.encoderFeedForwardWidth),
      `${name}.final_layer_norm`,
      attended.values
    );
  }
  props.output.crossAttention.forEach(({key, values}, layer) => {
    const prefix = `${getFlorence2LanguagePrefix('decoder')}.layers.${layer}.encoder_attn`;
    for (const [projection, destination] of [
      ['k_proj', key],
      ['v_proj', values]
    ] as const) {
      const projected = builder.moveHeads(
        builder.linear(source, `${prefix}.${projection}`, model.width),
        model.decoderHeadCount,
        true
      );
      builder.kernel(
        'publish-cross-attention',
        destination.length,
        [
          ['source', projected.values],
          ['destination', destination, 'read_write']
        ],
        'destination[destinationOffset + index] = source[sourceOffset + index];'
      );
    }
  });
  builder.kernel(
    'publish-encoder-memory',
    source.values.length,
    [
      ['source', source.values],
      ['destination', props.output.memory, 'read_write'],
      ['complete', builder.complete]
    ],
    `
    destination[destinationOffset + index] =
      select(getNaN(), source[sourceOffset + index], complete[completeOffset] == 1u);
  `,
    GET_NAN_WGSL
  );
  builder.kernel(
    'publish-encoder-complete',
    1,
    [
      ['source', builder.complete],
      ['destination', props.output.status.complete, 'read_write']
    ],
    'destination[destinationOffset] = source[sourceOffset];'
  );
}

export function addFlorence2Decoder<Parameters>(
  builder: Florence2Nodes<Parameters>,
  props: GPUFlorence2DecodeProps,
  model: Florence2Model
): void {
  const prefix = getFlorence2LanguagePrefix('decoder');
  const {decoderHeadCount, width} = model;
  const {cacheCapacity, position, crossAttention, memoryComplete, token, output} = props;
  const headWidth = width / decoderHeadCount;
  const memoryRows = crossAttention[0].key.length / width;

  builder.kernel(
    'initialize-decoder',
    1,
    [
      ['position', position],
      ['memoryComplete', memoryComplete],
      ['complete', builder.complete, 'read_write']
    ],
    `
    complete[completeOffset] = select(0u, 1u, memoryComplete[memoryCompleteOffset] == 1u &&
      position[positionOffset] < ${cacheCapacity}u);
  `
  );
  let source = addTextEmbeddings(builder, token, model, prefix, undefined, position);
  const count = builder.scratch('cache-count', 'uint32', 1);
  const overflow = builder.scratch('cache-overflow', 'uint32', 1);

  for (let layer = 0; layer < model.decoderLayerCount; layer++) {
    const name = `${prefix}.layers.${layer}`;
    const self = `${name}.self_attn`;
    const query = builder.linear(source, `${self}.q_proj`, width);
    const key = builder.linear(source, `${self}.k_proj`, width);
    const value = builder.linear(source, `${self}.v_proj`, width);
    const cache: GPUNeuralKeyValueCacheState = {
      ...props.output.cache[layer],
      capacity: cacheCapacity,
      status: {count},
      keyValueHeadCount: decoderHeadCount,
      queryWidth: headWidth,
      valueWidth: headWidth
    };
    // Each layer starts from the caller's committed position. An unsuccessful step can
    // have touched that position in earlier layers, but it never changes the prior prefix.
    builder.kernel(
      'initialize-cache-count',
      1,
      [
        ['position', position],
        ['complete', builder.complete],
        ['count', count, 'read_write']
      ],
      `
      count[countOffset] = select(${cacheCapacity}u, position[positionOffset], complete[completeOffset] == 1u);
    `
    );
    builder.add(
      new GPUNeuralKeyValueCache({
        id: builder.name('cache-append'),
        device: builder.graph.device,
        operation: 'append',
        key: key.values,
        inputValues: value.values,
        output: {cache, status: {complete: builder.kernelComplete, overflow}}
      })
    );
    const attended = builder.float('decode-attention', width);
    // Cache append's status must remain live through attention's own status initialization.
    builder.add(
      new GPUNeuralDecodeAttention({
        id: builder.name('decode-attention'),
        device: builder.graph.device,
        queryHeadCount: decoderHeadCount,
        query: query.values,
        cache,
        cacheComplete: builder.complete,
        output: builder.output(attended)
      })
    );
    const projected = builder.linear({...source, values: attended}, `${self}.out_proj`, width);
    const selfAttended = builder.normalize(projected, `${self}_layer_norm`, source.values);
    const cross = crossAttention[layer];
    const crossed = attentionBlock(
      builder,
      selfAttended,
      memoryRows,
      `${name}.encoder_attn`,
      decoderHeadCount,
      cross.key,
      cross.values
    );
    source = builder.normalize(
      builder.feedForward(crossed, `${name}.fc1`, `${name}.fc2`, model.decoderFeedForwardWidth),
      `${name}.final_layer_norm`,
      crossed.values
    );
  }

  const bias = builder.weight(FLORENCE2_LOGIT_BIAS);
  for (const {name, start, rowCount} of getFlorence2EmbeddingShards(model)) {
    const values = builder.float('logit-shard', rowCount);
    builder.add(
      new GPUNeuralMatMul({
        id: builder.name('tied-logits'),
        device: builder.graph.device,
        rowCount: 1,
        innerWidth: width,
        columnCount: rowCount,
        left: source.values,
        right: {format: 'float32', values: builder.weight(name)},
        transposeRight: true,
        output: builder.output(values)
      })
    );
    builder.kernel(
      'write-logits',
      rowCount,
      [
        ['source', values],
        ['bias', bias],
        ['logits', output.logits, 'read_write'],
        ['complete', builder.complete, 'atomic']
      ],
      `
      let word = index + ${start}u;
      let logit = source[sourceOffset + index] + bias[biasOffset + word];
      logits[logitsOffset + word] = logit;
      if ((bitcast<u32>(logit) & 0x7f800000u) == 0x7f800000u) { atomicAnd(&complete[completeOffset], 0u); }
    `
    );
  }
  const selected = builder.scratch('selected-token', 'uint32', 1);
  builder.add(
    new GPUNeuralTokenSampling({
      id: builder.name('greedy-token'),
      device: builder.graph.device,
      mode: 'greedy',
      vocabularySize: model.vocabularySize,
      logits: output.logits,
      output: {token: selected, status: {complete: builder.kernelComplete}}
    })
  );
  builder.kernel(
    'publish-decoder',
    1,
    [
      ['selected', selected],
      ['complete', builder.complete],
      ['token', output.token, 'read_write'],
      ['destination', output.status.complete, 'read_write']
    ],
    `
    let valid = complete[completeOffset] == 1u;
    token[tokenOffset] = select(0xffffffffu, selected[selectedOffset], valid);
    destination[destinationOffset] = select(0u, 1u, valid);
  `
  );
}
