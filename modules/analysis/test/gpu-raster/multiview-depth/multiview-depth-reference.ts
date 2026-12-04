// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Float64 reference. Attention uses explicit scores and a separate softmax. The
// DPT branch runs one view at a time, with pixel-major storage and scatter transpose.
import type {
  MultiviewDepthModel,
  MultiviewDepthWeightLayout
} from '../../../src/raster-analysis/multiview-depth/multiview-depth-parameters';

export const FIXTURE_MODEL = {
  width: 16,
  headCount: 2,
  positionGridSize: 4,
  projectionWidths: [4, 8, 12, 16] as const,
  fusionWidth: 8,
  predictionWidth: 4
};
export const CAMERA_FIXTURE_MODEL = {...FIXTURE_MODEL, width: 32, headCount: 4};
export const CAMERA_FIXTURE_MAXIMUM_SHARD_BYTES = 128 * 1024;

export const FIXTURE_WIDTH = 42;
export const FIXTURE_HEIGHT = 28;
export const FIXTURE_VIEW_COUNT = 3;
export const FIXTURE_MAXIMUM_SHARD_BYTES = 64 * 1024;
/** With two heads, two key tiles and 12 words per summary, each query needs 192 bytes. */
export const FIXTURE_ATTENTION_SUMMARY_BYTES = 1728;
export const FIXTURE_BACKBONE = 'model.backbone.pretrained';

type ReferenceStrategy = 'first' | 'saddle-balanced';

export function makeDepthFixture(
  layout: MultiviewDepthWeightLayout,
  strategy: ReferenceStrategy = 'saddle-balanced',
  model: MultiviewDepthModel = FIXTURE_MODEL
) {
  let state = 19237;
  function random() {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    return (state >>> 0) / 4294967296;
  }
  const tensors = new Map<string, Float32Array>();
  const shards = layout.shardLengths.map(length => new Float32Array(length));
  for (const {name, shape, length} of layout.tensors) {
    const inner = shape.slice(1).reduce((product, size) => product * size, 1);
    const values = Float32Array.from({length}, () => {
      if (name.endsWith('.gamma')) return 0.7 + random() * 0.3;
      if (name.endsWith('.weight') && shape.length === 1) return 0.9 + random() * 0.2;
      return (random() - 0.5) * (shape.length === 1 ? 0.35 : 1.1 / Math.sqrt(inner));
    });
    if (name === 'model.cam_dec.fc_qvec.bias') values.set([0.2, -0.4, 0.7, 0.9]);
    if (name === 'model.cam_dec.fc_t.bias') values.set([1, 2, 3]);
    if (name === 'model.cam_dec.fc_fov.0.bias') values.set([1.1, 0.7]);
    if (name === 'model.head.scratch.output_conv2.2.bias') values.set([-0.2, 0.3]);
    tensors.set(name, values);
  }
  const colorBands = [0, 1, 2].map(color =>
    Float32Array.from(
      {length: FIXTURE_WIDTH * FIXTURE_HEIGHT * FIXTURE_VIEW_COUNT},
      (_, index) => (color + random() * 3 + (index % 5)) / 10
    )
  );
  const width = model.width;
  const backbone = FIXTURE_BACKBONE;
  const get = (name: string) => tensors.get(`${backbone}.${name}`)!;
  get('cls_token').fill(0)[0] = 2;
  const positions = get('pos_embed');
  positions.fill(0, 0, width);
  for (let index = width; index < positions.length; index++) positions[index] *= 0.02;
  get('patch_embed.proj.weight').fill(0)[0] = 1;
  get('patch_embed.proj.bias').fill(0);
  // Only the first red sample contributes to each patch. Views have 0, 1 and 3 positive patches.
  const plane = FIXTURE_WIDTH * FIXTURE_HEIGHT;
  for (const [viewIndex, positiveCount] of [0, 1, 3].entries()) {
    for (let patchIndex = 0; patchIndex < 6; patchIndex++) {
      const firstPixel = Math.floor(patchIndex / 3) * 14 * FIXTURE_WIDTH + (patchIndex % 3) * 14;
      colorBands[0][viewIndex * plane + firstPixel] = Number(patchIndex < positiveCount);
    }
  }

  // Uniform attention adds one unit for each positive patch to class channel zero.
  // The class vectors enter block 3 near [1, .25], [2, .25], [4, .25].
  // Block 3 shifts their first components by -2.75, changing the winning view from 1 to 2.
  for (let block = 0; block <= 3; block++) {
    get(`blocks.${block}.ls2.gamma`).fill(0);
    get(`blocks.${block}.ls1.gamma`).fill(Number(block === 0 || block === 3));
  }
  get('blocks.0.norm1.weight').fill(1);
  get('blocks.0.norm1.bias').fill(0);
  get('blocks.0.attn.qkv.weight').fill(0)[2 * width * width] = 3.5 / Math.sqrt(width - 1);
  get('blocks.0.attn.qkv.bias').fill(0);
  get('blocks.0.attn.proj.weight').fill(0)[0] = 1;
  get('blocks.0.attn.proj.bias').fill(0).set([1.5, 0.25]);
  get('blocks.3.attn.proj.weight').fill(0);
  get('blocks.3.attn.proj.bias').fill(0)[0] = -2.75;
  // The second horizontal pair enters block 4's rotation as (1, 0) in every head.
  get('blocks.4.attn.q_norm.weight')[5] = 0;
  get('blocks.4.attn.q_norm.weight')[7] = 0;
  get('blocks.4.attn.q_norm.bias')[5] = 1;
  get('blocks.4.attn.q_norm.bias')[7] = 0;

  if (strategy === 'first') {
    // Give block 5 uniform logits and one value channel. Its known output is the
    // mean normalized channel zero of all 21 tokens, including B's six patches.
    get('blocks.4.ls1.gamma').fill(0);
    get('blocks.4.ls2.gamma').fill(0);
    get('blocks.5.norm1.weight').fill(1);
    get('blocks.5.norm1.bias').fill(0);
    get('blocks.5.attn.qkv.weight').fill(0)[2 * width * width] = 1;
    get('blocks.5.attn.qkv.bias').fill(0);
    get('blocks.5.attn.q_norm.bias').fill(0);
    get('blocks.5.attn.k_norm.bias').fill(0);
    get('blocks.5.attn.proj.weight').fill(0)[width] = 1;
    get('blocks.5.attn.proj.bias').fill(0);
    get('blocks.5.ls1.gamma').fill(1);
    get('blocks.5.ls2.gamma').fill(0);

    // Carry global channel one of tap 5 to depth. Zero the coarser path and use
    // center taps in the last refinement so the cross-view change has a visible readout.
    const head = (name: string) => tensors.get(`model.head.${name}`)!;
    head('projects.0.weight').fill(0)[width + 1] = 1;
    head('projects.0.bias').fill(0);
    head('resize_layers.0.weight').fill(0).fill(1, 0, 16);
    head('resize_layers.0.bias').fill(0);
    head('scratch.layer1_rn.weight').fill(0)[4] = 1;
    for (const layer of [
      'refinenet2.out_conv',
      'refinenet1.resConfUnit1.conv2',
      'refinenet1.resConfUnit2.conv2'
    ]) {
      head(`scratch.${layer}.weight`).fill(0);
      head(`scratch.${layer}.bias`).fill(0);
    }
    head('scratch.refinenet1.out_conv.weight').fill(0)[0] = 1;
    head('scratch.refinenet1.out_conv.bias').fill(0);
    head('scratch.output_conv1.weight').fill(0)[4] = 1;
    head('scratch.output_conv1.bias').fill(0);
    head('scratch.output_conv2.0.weight').fill(0)[4] = 1;
    head('scratch.output_conv2.0.bias').fill(0)[0] = 8;
    head('scratch.output_conv2.2.weight').fill(0)[0] = 0.45;
    head('scratch.output_conv2.2.bias').set([-3.6, 0.3]);
  }

  for (const {name, shard, offset} of layout.tensors) shards[shard].set(tensors.get(name)!, offset);
  return {tensors, shards, colorBands};
}

export function makeConditionedDepthFixture(layout: MultiviewDepthWeightLayout) {
  const {width} = CAMERA_FIXTURE_MODEL;
  const fixture = makeDepthFixture(layout, 'first', CAMERA_FIXTURE_MODEL);
  const get = (name: string) => fixture.tensors.get(`model.cam_enc.${name}`)!;
  // The two known centers have x=1 and x=-2. GELU(x+3)-2 has opposite signs, so with
  // only feature zero nonzero the normalized feature is close to +sqrt(31) or -sqrt(31).
  get('pose_branch.fc1.weight').fill(0)[0] = 1;
  get('pose_branch.fc1.bias').fill(0)[0] = 3;
  get('pose_branch.fc2.weight').fill(0)[0] = 1;
  get('pose_branch.fc2.bias').fill(0)[0] = -2;
  for (const layer of ['token_norm', 'trunk.0.norm1']) {
    get(`${layer}.weight`).fill(1);
    get(`${layer}.bias`).fill(0);
  }
  const matrix = get('trunk.0.attn.qkv.weight');
  const bias = get('trunk.0.attn.qkv.bias');
  for (const [row, scale, shift] of [
    [0, 0, 1],
    [1, 0, 1],
    [width, 0, 0],
    [width + 1, 0.25, 0],
    [2 * width, 0.25, 0],
    [2 * width + 1, 0, 2]
  ]) {
    matrix.fill(0, row * width, (row + 1) * width)[row * width] = scale;
    bias[row] = shift;
  }
  for (const {name, shard, offset} of layout.tensors) {
    fixture.shards[shard].set(fixture.tensors.get(name)!, offset);
  }
  return fixture;
}

/** Switch only the middle view's six red patch samples to positive values. */
export function perturbDepthFixtureView(colorBands: Float32Array[]) {
  const changed = colorBands.map(band => band.slice());
  const plane = FIXTURE_WIDTH * FIXTURE_HEIGHT;
  for (let patchIndex = 0; patchIndex < 6; patchIndex++) {
    const firstPixel = Math.floor(patchIndex / 3) * 14 * FIXTURE_WIDTH + (patchIndex % 3) * 14;
    changed[0][plane + firstPixel] = 1;
  }
  return changed;
}

const sum = (values: number[]) => values.reduce((total, value) => total + value, 0);
const dot = (first: number[], second: number[]) =>
  sum(first.map((value, index) => value * second[index]));
const range = (count: number) => Array.from({length: count}, (_, index) => index);
const relu = (value: number) => Math.max(value, 0);

export function rotateDepthHead(row: number[], vertical: number, horizontal: number) {
  const pairCount = row.length / 4;
  const output = row.slice();
  for (const [axis, position] of [vertical, horizontal].entries()) {
    for (let pair = 0; pair < pairCount; pair++) {
      const angle = position / 100 ** (pair / pairCount);
      const start = axis * pairCount * 2 + pair;
      const real = row[start];
      const imaginary = row[start + pairCount];
      output[start] = real * Math.cos(angle) - imaginary * Math.sin(angle);
      output[start + pairCount] = real * Math.sin(angle) + imaginary * Math.cos(angle);
    }
  }
  return output;
}

export function attendDepthHead(query: number[], keys: number[][], values: number[][]) {
  const logits = keys.map(key => dot(query, key) / Math.sqrt(query.length));
  const maximum = Math.max(...logits);
  const exponentials = logits.map(value => Math.exp(value - maximum));
  const denominator = sum(exponentials);
  return values[0].map((_, channel) =>
    sum(values.map((row, index) => (row[channel] * exponentials[index]) / denominator))
  );
}

export function selectDepthReference(classes: number[][]) {
  const lengths = classes.map(row => Math.hypot(...row));
  if (
    lengths.some(length => {
      const squared = Math.fround(length ** 2);
      return !(squared > 0) || !Number.isFinite(squared);
    })
  )
    return undefined;
  const unit = classes.map((row, index) => row.map(value => value / lengths[index]));
  const similarities = unit.map(
    (first, index) =>
      sum(unit.filter((_, other) => other !== index).map(second => dot(first, second))) /
      (unit.length - 1)
  );
  const variances = unit.map(row => {
    const mean = sum(row) / row.length;
    return sum(row.map(value => (value - mean) ** 2)) / (row.length - 1);
  });
  const metrics = [similarities, lengths, variances];
  const scores = classes.map((_, index) =>
    sum(
      metrics.map(metric => {
        const minimum = Math.min(...metric);
        return Math.abs((metric[index] - minimum) / (Math.max(...metric) - minimum + 1e-8) - 0.5);
      })
    )
  );
  return scores.indexOf(Math.min(...scores));
}

export function depthCameraReference(
  center: number[],
  quaternion: number[],
  [vertical, horizontal]: number[],
  width: number,
  height: number
) {
  const length = Math.hypot(...quaternion);
  const imaginary = quaternion.slice(0, 3).map(value => -value / length);
  const scalar = quaternion[3] / length;
  const cross = ([firstX, firstY, firstZ]: number[], [secondX, secondY, secondZ]: number[]) => [
    firstY * secondZ - firstZ * secondY,
    firstZ * secondX - firstX * secondZ,
    firstX * secondY - firstY * secondX
  ];
  const rotate = (vector: number[]) => {
    const first = cross(imaginary, vector);
    const second = cross(imaginary, first);
    return vector.map((value, index) => value + 2 * (scalar * first[index] + second[index]));
  };
  const columns = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1]
  ].map(rotate);
  const translation = rotate(center.map(value => -value));
  const extrinsics = translation.flatMap((value, row) => [
    ...columns.map(column => column[row]),
    value
  ]);
  const intrinsics = [
    width / 2 / Math.max(Math.tan(horizontal / 2), 1e-6),
    0,
    width / 2,
    0,
    height / 2 / Math.max(Math.tan(vertical / 2), 1e-6),
    height / 2,
    0,
    0,
    1
  ];
  return {extrinsics, intrinsics};
}

type Image = {width: number; height: number; channels: number; data: number[]};

export function resizeDepthReference(image: Image, width: number, height: number): Image {
  const {channels, data} = image;
  const values = range(height).flatMap(row =>
    range(width).flatMap(column => {
      const horizontal = width === 1 ? 0 : (column / (width - 1)) * (image.width - 1);
      const vertical = height === 1 ? 0 : (row / (height - 1)) * (image.height - 1);
      const left = Math.floor(horizontal);
      const top = Math.floor(vertical);
      const right = Math.ceil(horizontal);
      const bottom = Math.ceil(vertical);
      const fractionX = horizontal - left;
      const fractionY = vertical - top;
      return range(channels).map(channel => {
        const at = (x: number, y: number) => data[(y * image.width + x) * channels + channel];
        return (
          at(left, top) * (1 - fractionX) * (1 - fractionY) +
          at(right, top) * fractionX * (1 - fractionY) +
          at(left, bottom) * (1 - fractionX) * fractionY +
          at(right, bottom) * fractionX * fractionY
        );
      });
    })
  );
  return {width, height, channels, data: values};
}

export function addDepthUvReference(image: Image, imageWidth: number, imageHeight: number): Image {
  const {width, height, channels, data} = image;
  const hypotenuse = Math.hypot(imageWidth, imageHeight);
  const values = range(height).flatMap(row =>
    range(width).flatMap(column => {
      const coordinates = [
        ((column + 0.5 - width / 2) * 2 * imageWidth) / (width * hypotenuse),
        ((row + 0.5 - height / 2) * 2 * imageHeight) / (height * hypotenuse)
      ];
      const encode = (coordinate: number) => {
        const arguments_ = range(channels / 4).map(
          channel => coordinate / 100 ** ((4 * channel) / channels)
        );
        return [...arguments_.map(Math.sin), ...arguments_.map(Math.cos)];
      };
      return coordinates
        .flatMap(encode)
        .map((value, channel) => data[(row * width + column) * channels + channel] + 0.1 * value);
    })
  );
  return {...image, data: values};
}

export function transposeDepthReference(
  image: Image,
  stride: number,
  weights: ArrayLike<number>,
  bias: ArrayLike<number>
): Image {
  const width = image.width * stride;
  const height = image.height * stride;
  const channels = image.channels;
  const data = range(width * height).flatMap(() => Array.from(bias));
  for (const row of range(image.height)) {
    for (const column of range(image.width)) {
      for (const input of range(channels)) {
        const value = image.data[(row * image.width + column) * channels + input];
        for (const output of range(channels)) {
          for (const tap of range(stride ** 2)) {
            const kernelIndex = (input * channels + output) * stride ** 2 + tap;
            const y = row * stride + Math.floor(tap / stride);
            const x = column * stride + (tap % stride);
            data[(y * width + x) * channels + output] += weights[kernelIndex] * value;
          }
        }
      }
    }
  }
  return {width, height, channels, data};
}

function cubic(distance: number) {
  const absolute = Math.abs(distance);
  if (absolute <= 1) return 1 - 2.25 * absolute ** 2 + 1.25 * absolute ** 3;
  if (absolute < 2) return 3 - 6 * absolute + 3.75 * absolute ** 2 - 0.75 * absolute ** 3;
  return 0;
}

export function positionalDepthReference(
  position: ArrayLike<number>,
  gridSize: number,
  width: number,
  height: number,
  channelCount: number,
  column: number,
  row: number,
  channel: number
) {
  if (width === gridSize && height === gridSize)
    return position[(1 + row * width + column) * channelCount + channel];
  const sourceX = ((column + 0.5) * gridSize) / (width + 0.1) - 0.5;
  const sourceY = ((row + 0.5) * gridSize) / (height + 0.1) - 0.5;
  const nearest = (value: number) => Math.max(0, Math.min(gridSize - 1, value));
  // Iterate across a four-point cubic stencil on each axis using direct products.
  let value = 0;
  for (const y of range(4).map(offset => Math.floor(sourceY) + offset - 1)) {
    for (const x of range(4).map(offset => Math.floor(sourceX) + offset - 1)) {
      value +=
        cubic(x - sourceX) *
        cubic(y - sourceY) *
        position[(1 + nearest(y) * gridSize + nearest(x)) * channelCount + channel];
    }
  }
  return value;
}

function gelu(value: number) {
  // Simpson integration of the normal CDF, separate from the GPU's erfc polynomial.
  const intervals = 80;
  const step = value / intervals;
  const integral =
    (sum(
      range(intervals + 1).map(index => {
        const position = step * index;
        const weight = index === 0 || index === intervals ? 1 : index % 2 ? 4 : 2;
        return weight * Math.exp(-(position ** 2) / 2);
      })
    ) *
      step) /
    3;
  return value * (0.5 + integral / Math.sqrt(2 * Math.PI));
}

/** Runs the camera model on only the available poses, using row-major dense arrays. */
export function encodeKnownDepthCamerasReference(
  tensors: ReadonlyMap<string, Float32Array>,
  poses: number[][],
  model: MultiviewDepthModel = FIXTURE_MODEL
) {
  const width = model.width;
  const headWidth = width / 16;
  const encoder = 'model.cam_enc';
  function linear(rows: number[][], layer: string, activation = (value: number) => value) {
    const matrix = tensors.get(`${encoder}.${layer}.weight`)!;
    const offsets = tensors.get(`${encoder}.${layer}.bias`)!;
    return rows.map(row =>
      Array.from(offsets, (offset, channel) =>
        activation(
          offset +
            dot(row, Array.from(matrix.subarray(channel * row.length, (channel + 1) * row.length)))
        )
      )
    );
  }
  function normalize(rows: number[][], layer: string) {
    const scale = tensors.get(`${encoder}.${layer}.weight`)!;
    const shift = tensors.get(`${encoder}.${layer}.bias`)!;
    return rows.map(row => {
      const mean = sum(row) / width;
      const standardDeviation = Math.sqrt(
        1e-5 + sum(row.map(value => (value - mean) ** 2)) / width
      );
      return row.map(
        (value, channel) => shift[channel] + (scale[channel] * (value - mean)) / standardDeviation
      );
    });
  }
  function residual(rows: number[][], delta: number[][], layer: string) {
    const scale = tensors.get(`${encoder}.${layer}.gamma`)!;
    return rows.map((row, view) =>
      row.map((value, channel) => value + scale[channel] * delta[view][channel])
    );
  }
  const normalizedTokens = normalize(
    linear(linear(poses, 'pose_branch.fc1', gelu), 'pose_branch.fc2'),
    'token_norm'
  );
  let tokens = normalizedTokens;
  let joinedAttention: number[][] = [];
  for (const block of range(4)) {
    const stage = `trunk.${block}`;
    const packed = linear(normalize(tokens, `${stage}.norm1`), `${stage}.attn.qkv`);
    const vector = (row: number[], part: number, head: number) => {
      const start = part * width + head * headWidth;
      return row.slice(start, start + headWidth);
    };
    const attended = packed.map(row =>
      range(16).flatMap(head =>
        attendDepthHead(
          vector(row, 0, head),
          packed.map(key => vector(key, 1, head)),
          packed.map(value => vector(value, 2, head))
        )
      )
    );
    if (block === 0) joinedAttention = attended;
    tokens = residual(tokens, linear(attended, `${stage}.attn.proj`), `${stage}.ls1`);
    const expanded = linear(normalize(tokens, `${stage}.norm2`), `${stage}.mlp.fc1`, gelu);
    tokens = residual(tokens, linear(expanded, `${stage}.mlp.fc2`), `${stage}.ls2`);
  }
  return {normalizedTokens, joinedAttention, encodedTokens: normalize(tokens, 'trunk_norm')};
}

export function computeMultiviewDepthReference(
  tensors: ReadonlyMap<string, Float32Array>,
  colorBands: Float32Array[],
  strategy: ReferenceStrategy = 'saddle-balanced',
  conditionedTokens?: readonly (number[] | undefined)[],
  model: MultiviewDepthModel = FIXTURE_MODEL
) {
  const scoreReference = !conditionedTokens && strategy === 'saddle-balanced';
  const width = FIXTURE_WIDTH;
  const height = FIXTURE_HEIGHT;
  const viewCount = FIXTURE_VIEW_COUNT;
  const {
    width: channels,
    headCount,
    positionGridSize,
    projectionWidths,
    fusionWidth,
    predictionWidth
  } = model;
  const patchWidth = width / 14;
  const patchHeight = height / 14;
  const tokenCount = 1 + patchWidth * patchHeight;
  const headWidth = channels / headCount;
  const backbone = 'model.backbone.pretrained';
  const head = 'model.head';
  const get = (name: string) => tensors.get(name)!;
  const stages: Record<string, number[]> = {};

  function layerNorm(rows: number[][], name: string, epsilon: number) {
    const scale = get(`${name}.weight`);
    const shift = get(`${name}.bias`);
    return rows.map(row => {
      const mean = sum(row) / row.length;
      const deviations = row.map(value => value - mean);
      const variance = dot(deviations, deviations) / row.length;
      return deviations.map(
        (value, channel) =>
          (value / Math.sqrt(variance + epsilon)) * scale[channel] + shift[channel]
      );
    });
  }

  function linear(rows: number[][], name: string, activation = (value: number) => value) {
    const weights = get(`${name}.weight`);
    return rows.map(row =>
      Array.from(get(`${name}.bias`), (bias, output) =>
        activation(
          bias + sum(row.map((value, input) => weights[output * row.length + input] * value))
        )
      )
    );
  }

  function convolve(
    image: Image,
    name: string,
    outputChannels: number,
    kernel: number,
    stride = 1,
    padding = Math.floor(kernel / 2)
  ) {
    const {channels: inputChannels} = image;
    const weights = get(`${name}.weight`);
    const bias = get(`${name}.bias`);
    const outputWidth = 1 + Math.floor((image.width + 2 * padding - kernel) / stride);
    const outputHeight = 1 + Math.floor((image.height + 2 * padding - kernel) / stride);
    const data: number[] = [];
    for (const row of range(outputHeight)) {
      for (const column of range(outputWidth)) {
        for (const output of range(outputChannels)) {
          let value = bias?.[output] ?? 0;
          for (const input of range(inputChannels)) {
            for (const tap of range(kernel * kernel)) {
              const y = row * stride + Math.floor(tap / kernel) - padding;
              const x = column * stride + (tap % kernel) - padding;
              if (x < 0 || x >= image.width || y < 0 || y >= image.height) continue;
              value +=
                image.data[(y * image.width + x) * inputChannels + input] *
                weights[(output * inputChannels + input) * kernel ** 2 + tap];
            }
          }
          data.push(value);
        }
      }
    }
    return {width: outputWidth, height: outputHeight, channels: outputChannels, data};
  }

  const positions = get(`${backbone}.pos_embed`);
  const classToken = get(`${backbone}.cls_token`);
  let hidden = range(viewCount).flatMap(viewIndex => {
    const data = range(width * height).flatMap(pixel =>
      colorBands.map(
        (band, color) =>
          (band[viewIndex * width * height + pixel] - [0.485, 0.456, 0.406][color]) /
          [0.229, 0.224, 0.225][color]
      )
    );
    const embedded = convolve(
      {width, height, channels: 3, data},
      `${backbone}.patch_embed.proj`,
      channels,
      14,
      14,
      0
    );
    return [
      Array.from(classToken, (value, channel) => value + positions[channel]),
      ...range(patchWidth * patchHeight).map(pixel =>
        range(channels).map(
          channel =>
            embedded.data[pixel * channels + channel] +
            positionalDepthReference(
              positions,
              positionGridSize,
              patchWidth,
              patchHeight,
              channels,
              pixel % patchWidth,
              Math.floor(pixel / patchWidth),
              channel
            )
        )
      )
    ];
  });
  stages['input-tokens'] = hidden.flat();
  const features: number[][][] = [];
  let local = hidden;
  let cameraRows: number[][] = [];
  let reference = 0;
  let referenceAfterBlock3: number | undefined;
  for (const block of range(12)) {
    if (block === 3 && scoreReference) {
      const selected = selectDepthReference(hidden.filter((_, row) => row % tokenCount === 0));
      if (selected === undefined) throw new Error('fixture has no usable reference direction');
      reference = selected;
    }
    if (block === 4) {
      // Diagnostic only: these vectors have already passed through block 3.
      if (scoreReference) {
        referenceAfterBlock3 = selectDepthReference(
          hidden.filter((_, row) => row % tokenCount === 0)
        );
      }
      const camera = get(`${backbone}.camera_token`);
      hidden = hidden.map((row, index) =>
        index % tokenCount
          ? row
          : (conditionedTokens?.[index / tokenCount] ??
            Array.from(
              camera.subarray(
                index / tokenCount === reference ? 0 : channels,
                index / tokenCount === reference ? channels : 2 * channels
              )
            ))
      );
      stages['camera-token-injection'] = hidden.flat();
    }
    const global = block >= 4 && block % 2 === 1;
    const name = `${backbone}.blocks.${block}`;
    const packed = linear(layerNorm(hidden, `${name}.norm1`, 1e-6), `${name}.attn.qkv`);
    const project = (part: number, norm?: string) => {
      let rows = packed.flatMap(row =>
        range(headCount).map(headIndex => {
          const begin = part * channels + headIndex * headWidth;
          return row.slice(begin, begin + headWidth);
        })
      );
      if (block >= 4 && norm) {
        rows = layerNorm(rows, `${name}.attn.${norm}`, 1e-5);
        if (block === 4 && norm === 'q_norm') {
          stages['block-4-query-norm'] = range(viewCount).flatMap(viewIndex =>
            range(headCount).flatMap(headIndex =>
              range(tokenCount).flatMap(
                token => rows[(viewIndex * tokenCount + token) * headCount + headIndex]
              )
            )
          );
        }
        rows = rows.map((row, index) => {
          const token = Math.floor(index / headCount) % tokenCount;
          if (!token) return row;
          return rotateDepthHead(
            row,
            global ? 1 : 1 + Math.floor((token - 1) / patchWidth),
            global ? 1 : 1 + ((token - 1) % patchWidth)
          );
        });
      }
      return rows;
    };
    const queries = project(0, 'q_norm');
    const keys = project(1, 'k_norm');
    const values = project(2);
    if (block >= 4) {
      const sequences = global ? 1 : viewCount;
      const length = global ? hidden.length : tokenCount;
      stages[`block-${block}-rotary-query`] = range(sequences).flatMap(sequence =>
        range(headCount).flatMap(headIndex =>
          range(length).flatMap(
            token => queries[(sequence * length + token) * headCount + headIndex]
          )
        )
      );
    }
    const attention = hidden.map((_, row) => {
      const candidateTokens = global
        ? range(hidden.length)
        : range(tokenCount).map(token => Math.floor(row / tokenCount) * tokenCount + token);
      return range(headCount).flatMap(headIndex => {
        const candidateRows = candidateTokens.map(token => token * headCount + headIndex);
        return attendDepthHead(
          queries[row * headCount + headIndex],
          candidateRows.map(candidate => keys[candidate]),
          candidateRows.map(candidate => values[candidate])
        );
      });
    });
    stages[`block-${block}-attended`] = attention.flat();
    const addLayer = (before: number[][], delta: number[][], scale: string) =>
      before.map((row, index) =>
        row.map((value, channel) => value + delta[index][channel] * get(scale)[channel])
      );
    const updated = addLayer(hidden, linear(attention, `${name}.attn.proj`), `${name}.ls1.gamma`);
    const inner = linear(layerNorm(updated, `${name}.norm2`, 1e-6), `${name}.mlp.fc1`, gelu);
    hidden = addLayer(updated, linear(inner, `${name}.mlp.fc2`), `${name}.ls2.gamma`);
    if (!global) local = hidden;
    if ([5, 7, 9, 11].includes(block)) {
      const normalized = layerNorm(hidden, `${backbone}.norm`, 1e-5);
      const tap = local.flatMap((row, index) =>
        index % tokenCount ? [[...row, ...normalized[index]]] : []
      );
      stages[`tap-${block}`] = tap.flat();
      features.push(tap);
      if (block === 11) {
        cameraRows = local.flatMap((row, index) =>
          index % tokenCount ? [] : [[...row, ...hidden[index]]]
        );
        stages['camera-features'] = cameraRows.flat();
      }
    }
  }

  function captureImage(name: string, image: Image) {
    const {width: axisX, height: axisY, channels: count, data} = image;
    stages[name] ??= [];
    stages[name].push(
      ...range(count).flatMap(channel =>
        range(axisX * axisY).map(pixel => data[pixel * count + channel])
      )
    );
    return image;
  }
  const scratch = `${head}.scratch`;
  const result = range(viewCount).map(viewIndex => {
    const area = patchWidth * patchHeight;
    const pyramid = features.map((tap, level) => {
      const normalized = layerNorm(
        tap.slice(viewIndex * area, (viewIndex + 1) * area),
        `${head}.norm`,
        1e-5
      );
      const projected = convolve(
        {width: patchWidth, height: patchHeight, channels: channels * 2, data: normalized.flat()},
        `${head}.projects.${level}`,
        projectionWidths[level],
        1
      );
      let adjusted = addDepthUvReference(projected, width, height);
      if (level < 2)
        adjusted = transposeDepthReference(
          adjusted,
          level === 0 ? 4 : 2,
          get(`${head}.resize_layers.${level}.weight`),
          get(`${head}.resize_layers.${level}.bias`)
        );
      if (level === 3)
        adjusted = convolve(adjusted, `${head}.resize_layers.3`, projectionWidths[level], 3, 2);
      return captureImage(
        `reassemble-${level}`,
        convolve(adjusted, `${scratch}.layer${level + 1}_rn`, fusionWidth, 3)
      );
    });
    const add = (first: Image, second: Image): Image => ({
      ...first,
      data: first.data.map((value, index) => value + second.data[index])
    });
    const residual = (image: Image, name: string) => {
      const first = convolve(
        {...image, data: image.data.map(relu)},
        `${name}.conv1`,
        fusionWidth,
        3
      );
      const second = convolve(
        {...first, data: first.data.map(relu)},
        `${name}.conv2`,
        fusionWidth,
        3
      );
      return add(image, second);
    };
    let top = pyramid[3];
    for (const level of [3, 2, 1, 0]) {
      const name = `${scratch}.refinenet${level + 1}`;
      if (level < 3) top = add(top, residual(pyramid[level], `${name}.resConfUnit1`));
      const combined = residual(top, `${name}.resConfUnit2`);
      const size = level
        ? pyramid[level - 1]
        : {width: combined.width * 2, height: combined.height * 2};
      top = captureImage(
        `fusion-${level}`,
        convolve(
          resizeDepthReference(combined, size.width, size.height),
          `${name}.out_conv`,
          fusionWidth,
          1
        )
      );
    }
    const neck = convolve(top, `${scratch}.output_conv1`, fusionWidth / 2, 3);
    const upsampled = addDepthUvReference(resizeDepthReference(neck, width, height), width, height);
    const decoded = convolve(upsampled, `${scratch}.output_conv2.0`, predictionWidth, 3);
    return captureImage(
      'depth-logits',
      convolve({...decoded, data: decoded.data.map(relu)}, `${scratch}.output_conv2.2`, 2, 1)
    );
  });

  const camera = 'model.cam_dec';
  const cameraFeatures = linear(
    linear(cameraRows, `${camera}.backbone.0`, relu),
    `${camera}.backbone.2`,
    relu
  );
  const centers = linear(cameraFeatures, `${camera}.fc_t`);
  const quaternion = linear(cameraFeatures, `${camera}.fc_qvec`);
  const fieldOfView = linear(cameraFeatures, `${camera}.fc_fov.0`, relu);
  const calibrated = centers.map((center, index) =>
    depthCameraReference(center, quaternion[index], fieldOfView[index], width, height)
  );
  return {
    stages,
    reference,
    referenceAfterBlock3,
    depth: result.flatMap(image =>
      range(width * height).map(pixel => Math.exp(image.data[pixel * 2]))
    ),
    confidence: result.flatMap(image =>
      range(width * height).map(pixel => 1 + Math.exp(image.data[pixel * 2 + 1]))
    ),
    extrinsics: calibrated.flatMap(value => value.extrinsics),
    intrinsics: calibrated.flatMap(value => value.intrinsics)
  };
}
