// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {DEPTH_GELU_WGSL} from '../monocular-depth/monocular-depth-kernels';
import {
  getRaftConvolutionBody,
  RAFT_CONVOLUTION_DECLARATIONS
} from '../optical-flow/optical-flow-convolution';
import {getTesseraNanoSoftmaxDeclarations} from '../tessera-encoder/tessera-nano-kernels';
import {MOBILE_SAM_ATTENTION_LANES} from './mobile-sam-parameters';
import type {MobileSAMProgram, MobileSAMTensor, MobileSAMWeight} from './mobile-sam-program';

type Activation = 'linear' | 'gelu' | 'relu';
export type MobileSAMImage = {
  data: MobileSAMTensor;
  side: number;
  channels: number;
};

function getActivation(activation: Activation) {
  return activation === 'gelu'
    ? 'gelu(value)'
    : activation === 'relu'
      ? 'max(value, 0.0)'
      : 'value';
}

function finishProjection(
  program: MobileSAMProgram,
  name: string,
  source: MobileSAMTensor,
  width: number,
  bias: MobileSAMWeight | undefined,
  activation: Activation,
  residual?: MobileSAMTensor
) {
  if (!bias && activation === 'linear' && !residual) return source;
  const destination = source;
  program.kernel(
    name,
    {
      ...(bias && {weights: program.weightTensor(bias)}),
      ...(residual && {residual})
    },
    {destination},
    source.length,
    /* wgsl */ `
    let value = destination[destinationOffset + index]
      ${bias ? `+ weights[weightsOffset + ${bias.offset}u + index % ${width}u]` : ''}
      ${residual ? '+ residual[residualOffset + index]' : ''};
    destination[destinationOffset + index] = ${getActivation(activation)};
  `,
    {declarations: activation === 'gelu' ? DEPTH_GELU_WGSL : undefined}
  );
  return destination;
}

export function projectMobileSAM(
  program: MobileSAMProgram,
  name: string,
  input: MobileSAMTensor,
  rows: number,
  inputWidth: number,
  outputWidth: number,
  activation: Activation = 'linear'
) {
  const weight = program.weight(`${name}.weight`, [outputWidth, inputWidth], 'transpose');
  const bias = program.weight(`${name}.bias`, [outputWidth]);
  return finishProjection(
    program,
    name,
    program.multiply(input, weight, rows, inputWidth, outputWidth),
    outputWidth,
    bias,
    activation
  );
}

function getNormalizationBody(
  width: number,
  epsilon: number,
  gain: MobileSAMWeight,
  bias: MobileSAMWeight,
  activation: Activation
) {
  return /* wgsl */ `
    var magnitude = sqrt(${epsilon});
    for (var channel = 0u; channel < ${width}u; channel++) {
      magnitude = max(magnitude, abs(readNormalizationValue(index, channel)));
    }
    // Power-of-two scaling keeps finite channel differences and bounds the square accumulator.
    let scale = bitcast<f32>(bitcast<u32>(magnitude) & 0x7f800000u);
    let anchor = readNormalizationValue(index, 0u) / scale;
    var sum = 0.0;
    for (var channel = 0u; channel < ${width}u; channel++) {
      sum += readNormalizationValue(index, channel) / scale - anchor;
    }
    let mean = sum / ${width}.0;
    var squares = 0.0;
    for (var channel = 0u; channel < ${width}u; channel++) {
      let centered = (readNormalizationValue(index, channel) / scale - anchor) - mean;
      squares += centered * centered;
    }
    let scaledEpsilonRoot = sqrt(${epsilon}) / scale;
    let deviation = sqrt(squares / ${width}.0 + scaledEpsilonRoot * scaledEpsilonRoot);
    // At extreme scales epsilon can underflow for an exactly constant row. Its centered values
    // are all zero, so the normalized row is zero and the output is the affine shift.
    let safeDeviation = select(deviation, 1.0, deviation == 0.0);
    for (var channel = 0u; channel < ${width}u; channel++) {
      let centered = (readNormalizationValue(index, channel) / scale - anchor) - mean;
      let value = (centered / safeDeviation) * weights[weightsOffset + ${gain.offset}u + channel]
        + weights[weightsOffset + ${bias.offset}u + channel];
      destination[destinationOffset + index * ${width}u + channel] = ${getActivation(activation)};
    }
  `;
}

export function normalizeMobileSAM(
  program: MobileSAMProgram,
  name: string,
  source: MobileSAMTensor,
  width: number,
  epsilon: 0.00001 | 0.000001 = 0.00001,
  residual?: MobileSAMTensor
) {
  const gain = program.weight(`${name}.weight`, [width]);
  const bias = program.weight(`${name}.bias`, [width]);
  const destination = program.allocate(name, source.length, 'float32');
  program.kernel(
    name,
    {source, weights: program.weightTensor(gain), ...(residual && {residual})},
    {destination},
    source.length / width,
    getNormalizationBody(width, epsilon, gain, bias, 'linear'),
    {
      declarations: /* wgsl */ `
      fn readNormalizationValue(row: u32, channel: u32) -> f32 {
        let scalar = row * ${width}u + channel;
        return source[sourceOffset + scalar] ${residual ? '+ residual[residualOffset + scalar]' : ''};
      }
    `
    }
  );
  return destination;
}

type ConvolutionOptions = {
  kernel: 1 | 3;
  stride: 1 | 2;
  batchNorm?: boolean;
  depthwise?: boolean;
  direct?: boolean;
  activation?: Activation;
  residual?: MobileSAMTensor;
};

export function convolveMobileSAM(
  program: MobileSAMProgram,
  name: string,
  input: MobileSAMImage,
  channels: number,
  options: ConvolutionOptions
): MobileSAMImage {
  const {kernel, stride, batchNorm, depthwise, direct, activation = 'linear', residual} = options;
  const side = Math.ceil(input.side / stride);
  const inputChannels = depthwise ? 1 : input.channels;
  const weight = program.weight(
    batchNorm ? `${name}.c.weight` : `${name}.weight`,
    [channels, inputChannels, kernel, kernel],
    depthwise || direct ? 'raw' : 'transpose',
    batchNorm ? `${name}.bn` : undefined
  );
  const bias = batchNorm
    ? program.weight(`${name}.folded.bias`, [channels], 'batchnorm-bias', `${name}.bn`)
    : undefined;
  const weights = program.weightTensor(weight);
  const length = side ** 2 * channels;
  if (depthwise) {
    const destination = program.allocate(name, length, 'float32');
    program.kernel(
      name,
      {
        source: input.data,
        weights,
        ...(residual && {residual})
      },
      {destination},
      length,
      /* wgsl */ `
      let channel = index % ${channels}u;
      let pixel = index / ${channels}u;
      let anchorX = i32(pixel % ${side}u * ${stride}u) - 1;
      let anchorY = i32(pixel / ${side}u * ${stride}u) - 1;
      var value = weights[weightsOffset + ${bias!.offset}u + channel];
      for (var kernelY = 0; kernelY < 3; kernelY++) {
        let sourceY = anchorY + kernelY;
        if (sourceY < 0 || sourceY >= ${input.side}) { continue; }
        for (var kernelX = 0; kernelX < 3; kernelX++) {
          let sourceX = anchorX + kernelX;
          if (sourceX < 0 || sourceX >= ${input.side}) { continue; }
          let scalar = (u32(sourceY) * ${input.side}u + u32(sourceX)) * ${channels}u + channel;
          value += source[sourceOffset + scalar] * weights[weightsOffset + ${weight.offset}u + channel * 9u +
            u32(kernelY * 3 + kernelX)];
        }
      }
      ${residual ? 'value += residual[residualOffset + index];' : ''}
      destination[destinationOffset + index] = ${getActivation(activation)};
    `,
      {declarations: activation === 'gelu' ? DEPTH_GELU_WGSL : undefined}
    );
    return {data: destination, side, channels};
  }
  if (direct) {
    const result = program.allocate(`${name}-convolution`, length, 'float32');
    program.kernel(
      `${name}-convolution`,
      {source: input.data, weights},
      {destination: result},
      length,
      getRaftConvolutionBody('linear'),
      {
        declarations: RAFT_CONVOLUTION_DECLARATIONS,
        constants: {
          INPUT_WIDTH: input.side,
          INPUT_HEIGHT: input.side,
          INPUT_CHANNELS: inputChannels,
          OUTPUT_WIDTH: side,
          OUTPUT_CHANNELS: channels,
          KERNEL_SIZE: kernel,
          STRIDE: stride,
          WEIGHT_START: weight.offset,
          BIAS_START: bias!.offset
        }
      }
    );
    return {
      data: finishProjection(program, name, result, channels, undefined, activation, residual),
      side,
      channels
    };
  }
  let matrix = input.data;
  if (kernel === 3) {
    // Form fixed OIHW-compatible patches for the published tiled matrix multiply.
    matrix = program.allocate(`${name}-patches`, side ** 2 * inputChannels * 9, 'float32');
    program.kernel(
      `${name}-patches`,
      {source: input.data},
      {destination: matrix},
      matrix.length,
      /* wgsl */ `
      let kernelIndex = index % 9u;
      let channel = index / 9u % ${inputChannels}u;
      let pixel = index / ${inputChannels * 9}u;
      let sourceX = i32(pixel % ${side}u * ${stride}u + kernelIndex % 3u) - 1;
      let sourceY = i32(pixel / ${side}u * ${stride}u + kernelIndex / 3u) - 1;
      var value = 0.0;
      if (sourceX >= 0 && sourceX < ${input.side} && sourceY >= 0 && sourceY < ${input.side}) {
        value = source[sourceOffset + (u32(sourceY) * ${input.side}u + u32(sourceX)) * ${inputChannels}u + channel];
      }
      destination[destinationOffset + index] = value;
    `
    );
  }
  const projected = program.multiply(
    matrix,
    weight,
    side ** 2,
    inputChannels * kernel ** 2,
    channels
  );
  return {
    data: finishProjection(program, name, projected, channels, bias, activation, residual),
    side,
    channels
  };
}

type MobileSAMUpscaling = MobileSAMImage & {bias: MobileSAMWeight};

export function projectMobileSAMUpscaling(
  program: MobileSAMProgram,
  name: string,
  input: MobileSAMImage,
  channels: number
): MobileSAMUpscaling {
  // ConvTranspose2d uses IOHW weights. Each row of the product represents four child pixels.
  const weight = program.weight(`${name}.weight`, [input.channels, channels, 2, 2]);
  const bias = program.weight(`${name}.bias`, [channels]);
  const data = program.multiply(input.data, weight, input.side ** 2, input.channels, channels * 4);
  return {data, side: input.side * 2, channels, bias};
}

export function getMobileSAMUpscalingRead(
  source: MobileSAMUpscaling,
  activation: 'linear' | 'gelu'
) {
  const {side, channels, bias} = source;
  return /* wgsl */ `
    ${DEPTH_GELU_WGSL}
    fn readUpscaled(pixel: u32, channel: u32) -> f32 {
      let column = pixel % ${side}u;
      let row = pixel / ${side}u;
      let parent = row / 2u * ${side / 2}u + column / 2u;
      let child = row % 2u * 2u + column % 2u;
      let value = features[featuresOffset + parent * ${channels * 4}u + channel * 4u + child]
        + weights[weightsOffset + ${bias.offset}u + channel];
      return ${getActivation(activation)};
    }
  `;
}

export function normalizeMobileSAMUpscaling(
  program: MobileSAMProgram,
  name: string,
  source: MobileSAMUpscaling
): MobileSAMImage {
  const {side, channels} = source;
  const gain = program.weight(`${name}.weight`, [channels]);
  const bias = program.weight(`${name}.bias`, [channels]);
  const destination = program.allocate(name, side ** 2 * channels, 'float32');
  program.kernel(
    name,
    {features: source.data, weights: program.weightTensor(gain)},
    {destination},
    side ** 2,
    getNormalizationBody(channels, 1e-6, gain, bias, 'gelu'),
    {
      declarations: /* wgsl */ `
      ${getMobileSAMUpscalingRead(source, 'linear')}
      fn readNormalizationValue(row: u32, channel: u32) -> f32 {
        return readUpscaled(row, channel);
      }
    `
    }
  );
  return {data: destination, side, channels};
}

const CROSS_ATTENTION_PARTITION_SIZE = 128;

export function attendMobileSAM(
  program: MobileSAMProgram,
  name: string,
  query: MobileSAMTensor,
  key: MobileSAMTensor,
  value: MobileSAMTensor,
  queries: number,
  keys: number,
  channels: number,
  heads: number,
  window?: {side: number; count: number; bias: MobileSAMWeight}
) {
  const headWidth = channels / heads;
  const lanes = MOBILE_SAM_ATTENTION_LANES;
  const partitionSize = window?.side ? keys : Math.min(keys, CROSS_ATTENTION_PARTITION_SIZE);
  const partitions = Math.ceil(keys / partitionSize);
  const queryHeads = queries * heads * (window?.count ?? 1);
  const destination = program.allocate(name, queryHeads * headWidth, 'float32');
  const partialWidth = headWidth + 2;
  const partial =
    partitions > 1
      ? program.allocate(
          `${name}-softmax-partials`,
          queryHeads * partitions * partialWidth,
          'float32'
        )
      : destination;
  const packed = window !== undefined;
  const relative =
    window &&
    `
    let rowDistance = u32(abs(i32(queryRow % ${keys}u / ${window.side}u) - i32(keyRow % ${keys}u / ${window.side}u)));
    let columnDistance = u32(abs(i32(queryRow % ${window.side}u) - i32(keyRow % ${window.side}u)));
    score += weights[weightsOffset + ${window.bias.offset}u + head * ${keys}u + rowDistance * ${window.side}u + columnDistance];
  `;
  program.kernel(
    `${name}-attention`,
    {
      query,
      ...(!packed && {key, value}),
      ...(window && {weights: program.weightTensor(window.bias)})
    },
    {result: partial},
    queryHeads * partitions * lanes,
    /* wgsl */ `
    if (workgroupIndex >= ${queryHeads * partitions}u) { return; }
    let lane = localInvocationIndex;
    let queryHead = workgroupIndex / ${partitions}u;
    let partitionIndex = workgroupIndex % ${partitions}u;
    let head = queryHead % ${heads}u;
    let queryRow = queryHead / ${heads}u;
    let windowFirst = queryRow / ${queries}u * ${keys}u;
    let keyFirst = partitionIndex * ${partitionSize}u;
    let activeKeys = min(${partitionSize}u, ${keys}u - keyFirst);
    let queryStart = queryOffset + queryRow * ${packed ? 3 * channels : channels}u + head * ${packed ? 3 * headWidth : headWidth}u;
    let queryScale = inverseSqrt(${headWidth}.0);
    var laneMaximum = NEGATIVE_FLOAT_LIMIT;
    for (var sequence = lane; sequence < activeKeys; sequence += ATTENTION_LANES) {
      let keyRow = windowFirst + keyFirst + sequence;
      let keyStart = ${
        packed
          ? `queryOffset + keyRow * ${3 * channels}u + (head * 3u + 1u) * ${headWidth}u`
          : `keyOffset + keyRow * ${channels}u + head * ${headWidth}u`
      };
      var score = 0.0;
      for (var channel = 0u; channel < ${headWidth}u; channel++) {
        let scaledQuery = query[queryStart + channel] * queryScale;
        score += scaledQuery * ${packed ? 'query' : 'key'}[keyStart + channel];
      }
      ${relative ?? ''}
      scores[sequence] = score;
      laneMaximum = max(laneMaximum, score);
    }
    let total = softmax(lane, activeKeys, laneMaximum);
    // Workgroup storage keeps normalization ahead of the value products even when the backend
    // reassociates floating-point expressions. Other lanes consume these probabilities.
    for (var sequence = lane; sequence < activeKeys; sequence += ATTENTION_LANES) {
      scores[sequence] = scores[sequence] / total;
    }
    workgroupBarrier();
    if (lane < ${headWidth}u) {
      var weighted = 0.0;
      for (var sequence = 0u; sequence < activeKeys; sequence++) {
        let valueRow = windowFirst + keyFirst + sequence;
        let valueIndex = ${
          packed
            ? `queryOffset + valueRow * ${3 * channels}u + (head * 3u + 2u) * ${headWidth}u + lane`
            : `valueOffset + valueRow * ${channels}u + head * ${headWidth}u + lane`
        };
        weighted += scores[sequence] * ${packed ? 'query' : 'value'}[valueIndex];
      }
      result[resultOffset + workgroupIndex * ${partitions > 1 ? partialWidth : headWidth}u + lane] = weighted;
    }
    ${
      partitions > 1
        ? `if (lane == 0u) {
      result[resultOffset + workgroupIndex * ${partialWidth}u + ${headWidth}u] = maxima[0];
      result[resultOffset + workgroupIndex * ${partialWidth}u + ${headWidth + 1}u] = total;
    }`
        : ''
    }
  `,
    {declarations: getTesseraNanoSoftmaxDeclarations(partitionSize), workgroupSize: lanes}
  );
  if (partitions > 1) {
    // Separate dispatches prevent backend reassociation from multiplying a large value by the
    // unnormalized mass before division. Compute the probabilities once per query head.
    const probabilities = program.allocate(
      `${name}-partition-probabilities`,
      queryHeads * partitions,
      'float32'
    );
    program.kernel(
      `${name}-normalize-attention-partitions`,
      {partial},
      {probabilities},
      queryHeads,
      /* wgsl */ `
      let base = partialOffset + index * ${partitions * partialWidth}u;
      let probabilityBase = probabilitiesOffset + index * ${partitions}u;
      var maximum = -3.4028234663852886e38;
      for (var partitionIndex = 0u; partitionIndex < ${partitions}u; partitionIndex++) {
        maximum = max(maximum, partial[base + partitionIndex * ${partialWidth}u + ${headWidth}u]);
      }
      var sum = 0.0;
      for (var partitionIndex = 0u; partitionIndex < ${partitions}u; partitionIndex++) {
        let row = base + partitionIndex * ${partialWidth}u;
        sum += getPartitionWeight(row, maximum);
      }
      for (var partitionIndex = 0u; partitionIndex < ${partitions}u; partitionIndex++) {
        let row = base + partitionIndex * ${partialWidth}u;
        probabilities[probabilityBase + partitionIndex] = getPartitionWeight(row, maximum) / sum;
      }
      `,
      {
        declarations: /* wgsl */ `
        fn getPartitionWeight(row: u32, maximum: f32) -> f32 {
          return partial[row + ${headWidth + 1}u] * exp(partial[row + ${headWidth}u] - maximum);
        }
      `
      }
    );
    program.kernel(
      `${name}-merge-attention`,
      {partial, probabilities},
      {destination},
      destination.length,
      /* wgsl */ `
      let channel = index % ${headWidth}u;
      let head = index / ${headWidth}u;
      let base = partialOffset + head * ${partitions * partialWidth}u;
      let probabilityBase = probabilitiesOffset + head * ${partitions}u;
      var weighted = 0.0;
      for (var partitionIndex = 0u; partitionIndex < ${partitions}u; partitionIndex++) {
        let row = base + partitionIndex * ${partialWidth}u;
        weighted += probabilities[probabilityBase + partitionIndex] * partial[row + channel];
      }
      destination[destinationOffset + index] = weighted;
      `
    );
  }
  return destination;
}
