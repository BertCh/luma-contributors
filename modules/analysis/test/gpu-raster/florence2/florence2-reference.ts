// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getFlorence2WeightLayout,
  type Florence2Model
} from '../../../src/raster-analysis/florence2/index';

type Matrix = number[][];
type TestWeights = Readonly<Record<string, Float32Array>>;

export const TINY_IMAGE_SIZE = 5;
export const TINY_MODEL: Florence2Model = {
  visionStages: [
    {
      width: 4,
      headCount: 2,
      groupCount: 2,
      depth: 1,
      patchSize: 3,
      patchStride: 1,
      patchPadding: 1,
      patchPrenorm: false
    },
    {
      width: 6,
      headCount: 2,
      groupCount: 3,
      depth: 1,
      patchSize: 3,
      patchStride: 2,
      patchPadding: 1,
      patchPrenorm: true
    }
  ],
  windowSize: 2,
  imagePositionCount: 4,
  width: 6,
  vocabularySize: 11,
  positionCount: 16,
  encoderHeadCount: 3,
  decoderHeadCount: 2,
  encoderLayerCount: 1,
  decoderLayerCount: 2,
  encoderFeedForwardWidth: 8,
  decoderFeedForwardWidth: 9
};

export function makeFlorence2Fixture(model = TINY_MODEL) {
  // Deterministic independent coefficients, deliberately asymmetric across every tensor axis.
  let state = 94731;
  const next = () => {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
  const weightData: Record<string, Float32Array> = {};
  for (const [name, shape] of Object.entries({
    ...getFlorence2WeightLayout('encode', model),
    ...getFlorence2WeightLayout('decode', model)
  })) {
    const length = shape.reduce((product, axis) => product * axis, 1);
    const unitScale = shape.length === 1 && name.endsWith('.weight');
    weightData[name] = Float32Array.from({length}, () =>
      unitScale ? 0.8 + 0.4 * next() : (next() - 0.5) * 0.42
    );
  }
  const image = Float32Array.from(
    {length: 3 * TINY_IMAGE_SIZE ** 2},
    (_, index) => next() + index / 50 - 1
  );
  return {weightData, image, prompt: Uint32Array.of(0, model.vocabularySize - 1, 2)};
}

function dot(first: number[], second: number[]): number {
  return first.reduce((sum, value, index) => sum + value * second[index], 0);
}

function add(first: Matrix, second: Matrix): Matrix {
  return first.map((row, index) => row.map((value, column) => value + second[index][column]));
}

function transpose(matrix: Matrix): Matrix {
  return matrix[0].map((_, column) => matrix.map(row => row[column]));
}

export function referenceAttention(
  query: Matrix,
  key: Matrix,
  values: Matrix,
  causal = false
): Matrix {
  return query.map((row, position) => {
    const scores = key
      .slice(0, causal ? position + 1 : key.length)
      .map(source => dot(row, source) / Math.sqrt(row.length));
    const peak = Math.max(...scores);
    const mass = scores.map(score => Math.exp(score - peak));
    const sum = mass.reduce((total, value) => total + value, 0);
    return values[0].map(
      (_, channel) =>
        mass.reduce((total, value, index) => total + value * values[index][channel], 0) / sum
    );
  });
}

// Composite Simpson integration of the normal density, independent from shader erf.
function gelu(value: number): number {
  const limit = Math.min(Math.abs(value), 9);
  const intervals = 192;
  const step = limit / intervals;
  let integral = 1 + Math.exp(-(limit ** 2) / 2);
  for (let index = 1; index < intervals; index++) {
    integral += (index % 2 === 0 ? 2 : 4) * Math.exp(-((step * index) ** 2) / 2);
  }
  return value * (0.5 + (Math.sign(value) * integral * step) / (3 * Math.sqrt(2 * Math.PI)));
}

function linear(source: Matrix, weights: TestWeights, name: string, outWidth: number): Matrix {
  const weight = weights[`${name}.weight`];
  const bias = weights[`${name}.bias`];
  return source.map(row =>
    Array.from({length: outWidth}, (_, index) => {
      const start = index * row.length;
      return dot(row, Array.from(weight.subarray(start, start + row.length))) + bias[index];
    })
  );
}

function normalize(source: Matrix, weights: TestWeights, name: string): Matrix {
  const gain = weights[`${name}.weight`];
  const bias = weights[`${name}.bias`];
  return source.map(row => {
    const mean = row.reduce((sum, value) => sum + value, 0) / row.length;
    const deviates = row.map(value => value - mean);
    const scale = Math.sqrt(dot(deviates, deviates) / row.length + 1e-5);
    return deviates.map((value, index) => (value * gain[index]) / scale + bias[index]);
  });
}

function feedForward(source: Matrix, weights: TestWeights, name: string, hidden: number) {
  return linear(
    linear(source, weights, `${name}.fc1`, hidden).map(row => row.map(gelu)),
    weights,
    `${name}.fc2`,
    source[0].length
  );
}

function convolution(
  input: Matrix,
  inputSize: number,
  outputWidth: number,
  kernelSize: number,
  stride: number,
  padding: number,
  name: string,
  weights: TestWeights,
  depthwise = false
): Matrix {
  const outputSize = Math.floor((inputSize + padding * 2 - kernelSize) / stride) + 1;
  const coefficients = weights[`${name}.weight`];
  const bias = weights[`${name}.bias`];
  const inputWidth = input[0].length;
  return Array.from({length: outputSize ** 2}, (_, cell) => {
    const originX = (cell % outputSize) * stride - padding;
    const originY = Math.floor(cell / outputSize) * stride - padding;
    return Array.from({length: outputWidth}, (_, channel) => {
      let total = bias[channel];
      const sourceChannelCount = depthwise ? 1 : inputWidth;
      for (let sourceChannel = 0; sourceChannel < sourceChannelCount; sourceChannel++) {
        for (let kernelY = 0; kernelY < kernelSize; kernelY++) {
          for (let kernelX = 0; kernelX < kernelSize; kernelX++) {
            const x = originX + kernelX;
            const y = originY + kernelY;
            if (x >= 0 && x < inputSize && y >= 0 && y < inputSize) {
              const filterWord =
                ((channel * sourceChannelCount + sourceChannel) * kernelSize + kernelY) *
                  kernelSize +
                kernelX;
              total +=
                coefficients[filterWord] *
                input[y * inputSize + x][depthwise ? channel : sourceChannel];
            }
          }
        }
      }
      return total;
    });
  });
}

function visionAttention(
  source: Matrix,
  weights: TestWeights,
  name: string,
  headCount: number,
  width: number,
  channelAttention: boolean
): Matrix {
  const projected = linear(source, weights, `${name}.qkv`, 3 * width);
  const output: Matrix = source.map(() => []);
  const headWidth = width / headCount;
  for (let head = 0; head < headCount; head++) {
    const projections = [0, 1, 2].map(index => {
      const start = index * width + head * headWidth;
      return projected.map(row => row.slice(start, start + headWidth));
    });
    const [query, key, value] = channelAttention ? projections.map(transpose) : projections;
    const result = referenceAttention(query, key, value);
    (channelAttention ? transpose(result) : result).forEach((row, index) =>
      output[index].push(...row)
    );
  }
  return output;
}

function referenceVision(
  image: Float32Array,
  size: number,
  model: Florence2Model,
  weights: TestWeights
): Matrix {
  let tokens = Array.from({length: size ** 2}, (_, cell) => [
    image[cell],
    image[size ** 2 + cell],
    image[2 * size ** 2 + cell]
  ]);
  model.visionStages.forEach((stage, stageIndex) => {
    const patch = `vision_tower.convs.${stageIndex}`;
    const {width, patchSize, patchStride, patchPadding} = stage;
    if (stage.patchPrenorm) tokens = normalize(tokens, weights, `${patch}.norm`);
    tokens = convolution(
      tokens,
      size,
      width,
      patchSize,
      patchStride,
      patchPadding,
      `${patch}.proj`,
      weights
    );
    size = Math.sqrt(tokens.length);
    if (!stage.patchPrenorm) tokens = normalize(tokens, weights, `${patch}.norm`);
    const window = model.windowSize;
    for (let block = 0; block < stage.depth; block++) {
      for (const kind of ['spatial', 'channel'] as const) {
        const name = `vision_tower.blocks.${stageIndex}.${block}.${kind}_block`;
        const attention = `${name}.${kind === 'spatial' ? 'window' : 'channel'}_attn`;
        tokens = add(
          tokens,
          convolution(tokens, size, width, 3, 1, 1, `${name}.conv1.fn.dw`, weights, true)
        );
        const normalized = normalize(tokens, weights, `${attention}.norm`);
        let attended: Matrix;
        if (kind === 'channel') {
          attended = visionAttention(
            normalized,
            weights,
            `${attention}.fn`,
            stage.groupCount,
            width,
            true
          );
        } else {
          attended = normalized.map(() => []);
          for (let top = 0; top < size; top += window) {
            for (let left = 0; left < size; left += window) {
              const indices = Array.from({length: window ** 2}, (_, slot) => {
                const y = top + Math.floor(slot / window);
                const x = left + (slot % window);
                return y < size && x < size ? y * size + x : -1;
              });
              const tile = indices.map(index =>
                index < 0 ? new Array<number>(width).fill(0) : normalized[index]
              );
              const result = visionAttention(
                tile,
                weights,
                `${attention}.fn`,
                stage.headCount,
                width,
                false
              );
              indices.forEach((index, slot) => {
                if (index >= 0) attended[index] = result[slot];
              });
            }
          }
        }
        tokens = add(tokens, linear(attended, weights, `${attention}.fn.proj`, width));
        tokens = add(
          tokens,
          convolution(tokens, size, width, 3, 1, 1, `${name}.conv2.fn.dw`, weights, true)
        );
        tokens = add(
          tokens,
          feedForward(
            normalize(tokens, weights, `${name}.ffn.norm`),
            weights,
            `${name}.ffn.fn.net`,
            4 * width
          )
        );
      }
    }
  });

  const width = tokens[0].length;
  const half = width / 2;
  const columns = weights['image_pos_embed.column_embeddings.weight'];
  const rows = weights['image_pos_embed.row_embeddings.weight'];
  const positioned = tokens.map((row, index) =>
    row.map((value, channel) => {
      const location =
        channel < half
          ? columns[(index % size) * half + channel]
          : rows[Math.floor(index / size) * half + channel - half];
      return value + location + (channel % 2);
    })
  );
  const pooled = transpose(positioned).map(
    channel => channel.reduce((sum, value) => sum + value, 0) / tokens.length
  );
  const projection = weights['image_projection'];
  const projected = [pooled, ...positioned].map(row =>
    Array.from({length: model.width}, (_, index) =>
      row.reduce(
        (sum, value, channel) => sum + value * projection[channel * model.width + index],
        0
      )
    )
  );
  return normalize(projected, weights, 'image_proj_norm');
}

function bartAttention(
  source: Matrix,
  memory: Matrix,
  weights: TestWeights,
  name: string,
  heads: number,
  causal = false
): Matrix {
  const width = source[0].length;
  const packed = [
    linear(source, weights, `${name}.q_proj`, width),
    linear(memory, weights, `${name}.k_proj`, width),
    linear(memory, weights, `${name}.v_proj`, width)
  ];
  const result: Matrix = source.map(() => []);
  for (let start = 0; start < width; start += width / heads) {
    const [query, key, values] = packed.map(matrix =>
      matrix.map(row => row.slice(start, start + width / heads))
    );
    referenceAttention(query, key, values, causal).forEach((row, index) =>
      result[index].push(...row)
    );
  }
  return normalize(
    add(source, linear(result, weights, `${name}.out_proj`, width)),
    weights,
    `${name}_layer_norm`
  );
}

function getWord(weights: TestWeights, width: number, token: number): number[] {
  const table = weights[`language_model.model.shared.weight.${Math.floor(token / 8192)}`];
  const start = (token % 8192) * width;
  return Array.from(table.subarray(start, start + width));
}

function textPositions(source: Matrix, weights: TestWeights, name: string): Matrix {
  const width = source[0].length;
  const positions = weights[`${name}.embed_positions.weight`];
  const values = source.map((row, index) =>
    row.map((value, channel) => value + positions[(index + 2) * width + channel])
  );
  return normalize(values, weights, `${name}.layernorm_embedding`);
}

export function referenceEncode(
  fixture: ReturnType<typeof makeFlorence2Fixture>,
  model = TINY_MODEL
): Matrix {
  const {weightData, image, prompt} = fixture;
  const prefix = 'language_model.model.encoder';
  let source = textPositions(
    [
      ...referenceVision(image, TINY_IMAGE_SIZE, model, weightData),
      ...Array.from(prompt, token => getWord(weightData, model.width, token))
    ],
    weightData,
    prefix
  );
  for (let layer = 0; layer < model.encoderLayerCount; layer++) {
    const name = `${prefix}.layers.${layer}`;
    const attended = bartAttention(
      source,
      source,
      weightData,
      `${name}.self_attn`,
      model.encoderHeadCount
    );
    source = normalize(
      add(attended, feedForward(attended, weightData, name, model.encoderFeedForwardWidth)),
      weightData,
      `${name}.final_layer_norm`
    );
  }
  return source;
}

/** Full causal recomputation from the token prefix, independent of the GPU cache. */
export function referenceDecode(
  memory: Matrix,
  tokens: number[],
  weights: TestWeights,
  model = TINY_MODEL
) {
  const prefix = 'language_model.model.decoder';
  let source = textPositions(
    tokens.map(token => getWord(weights, model.width, token)),
    weights,
    prefix
  );
  for (let layer = 0; layer < model.decoderLayerCount; layer++) {
    const name = `${prefix}.layers.${layer}`;
    const attended = bartAttention(
      source,
      source,
      weights,
      `${name}.self_attn`,
      model.decoderHeadCount,
      true
    );
    const crossed = bartAttention(
      attended,
      memory,
      weights,
      `${name}.encoder_attn`,
      model.decoderHeadCount
    );
    source = normalize(
      add(crossed, feedForward(crossed, weights, name, model.decoderFeedForwardWidth)),
      weights,
      `${name}.final_layer_norm`
    );
  }
  const bias = weights['language_model.final_logits_bias'];
  const last = source[source.length - 1];
  const logits = Array.from(
    {length: model.vocabularySize},
    (_, token) => dot(last, getWord(weights, model.width, token)) + bias[token]
  );
  return {logits, token: logits.indexOf(Math.max(...logits))};
}
