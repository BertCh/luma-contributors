// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import type {
  GPUNeuralActivationKind,
  NeuralConvolutionShape
} from '../../../src/analysis-core/neural-kernels';

type Values = ArrayLike<number>;
type Epilogue = {bias?: Values; residual?: Values; activation?: GPUNeuralActivationKind};

/** Float64 reference adapted from Rigi's independent CPU backend. */
export function referenceActivation(
  value: number,
  activation: GPUNeuralActivationKind = 'identity'
): number {
  switch (activation) {
    case 'identity':
      return value;
    case 'relu':
      return Math.max(0, value);
    case 'gelu':
      return (
        0.5 * value * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (value + 0.044715 * value ** 3)))
      );
    case 'silu':
      return value / (1 + Math.exp(-value));
    case 'sigmoid':
      return 1 / (1 + Math.exp(-value));
    case 'tanh':
      return Math.tanh(value);
  }
}

export function referenceEpilogue(input: Values, width: number, options: Epilogue): Float64Array {
  return Float64Array.from(
    input,
    (value, index) =>
      referenceActivation(value + (options.bias?.[index % width] ?? 0), options.activation) +
      (options.residual?.[index] ?? 0)
  );
}

export function referenceMatMul(
  left: Values,
  right: Values,
  shape: {rows: number; inner: number; columns: number; transposeRight?: boolean},
  epilogue: Epilogue = {}
): Float64Array {
  const {rows, inner, columns, transposeRight} = shape;
  const result = new Float64Array(rows * columns);
  for (let row = 0; row < rows; row++) {
    for (let channel = 0; channel < inner; channel++) {
      const leftValue = left[row * inner + channel];
      for (let column = 0; column < columns; column++) {
        result[row * columns + column] +=
          leftValue * right[transposeRight ? column * inner + channel : channel * columns + column];
      }
    }
  }
  return referenceEpilogue(result, columns, epilogue);
}

export function referenceConvolution(
  input: Values,
  weights: Values,
  shape: NeuralConvolutionShape,
  options: Epilogue & {
    groups?: number;
    deformable?: {offsetGroups: number; offsets: Values; modulation?: Values};
  } = {}
): Float64Array {
  const {
    batchSize,
    inputChannels,
    outputChannels,
    inputHeight,
    inputWidth,
    kernelHeight,
    kernelWidth,
    paddingY = 0,
    paddingX = 0,
    strideY = 1,
    strideX = 1,
    dilationY = 1,
    dilationX = 1
  } = shape;
  const {groups = 1, deformable} = options;
  const outputHeight =
    Math.floor((inputHeight + paddingY * 2 - dilationY * (kernelHeight - 1) - 1) / strideY) + 1;
  const outputWidth =
    Math.floor((inputWidth + paddingX * 2 - dilationX * (kernelWidth - 1) - 1) / strideX) + 1;
  const outputArea = outputHeight * outputWidth;
  const output = new Float64Array(batchSize * outputChannels * outputArea);
  const patch = new Float64Array(inputChannels * kernelHeight * kernelWidth);
  const kernelArea = kernelHeight * kernelWidth;
  const channelsPerGroup = inputChannels / groups;
  for (let batch = 0; batch < batchSize; batch++) {
    for (let pixel = 0; pixel < outputArea; pixel++) {
      for (let channel = 0; channel < inputChannels; channel++) {
        const plane = (batch * inputChannels + channel) * inputHeight * inputWidth;
        const at = (row: number, column: number) =>
          row >= 0 && row < inputHeight && column >= 0 && column < inputWidth
            ? input[plane + row * inputWidth + column]
            : 0;
        for (let tap = 0; tap < kernelArea; tap++) {
          let row =
            Math.floor(pixel / outputWidth) * strideY -
            paddingY +
            Math.floor(tap / kernelWidth) * dilationY;
          let column = (pixel % outputWidth) * strideX - paddingX + (tap % kernelWidth) * dilationX;
          let sample: number;
          if (deformable) {
            const offsetGroup = Math.floor(channel / (inputChannels / deformable.offsetGroups));
            const offsetBase =
              ((batch * deformable.offsetGroups + offsetGroup) * kernelArea + tap) * outputArea;
            row += deformable.offsets[2 * offsetBase + pixel];
            column += deformable.offsets[2 * offsetBase + outputArea + pixel];
            sample = 0;
            for (const sourceRow of [Math.floor(row), Math.floor(row) + 1]) {
              for (const sourceColumn of [Math.floor(column), Math.floor(column) + 1]) {
                sample +=
                  at(sourceRow, sourceColumn) *
                  (1 - Math.abs(sourceRow - row)) *
                  (1 - Math.abs(sourceColumn - column));
              }
            }
            sample *= deformable.modulation?.[offsetBase + pixel] ?? 1;
          } else {
            sample = at(row, column);
          }
          patch[channel * kernelArea + tap] = sample;
        }
      }
      for (let channel = 0; channel < outputChannels; channel++) {
        const group = Math.floor(channel / (outputChannels / groups));
        const rowWidth = channelsPerGroup * kernelArea;
        let value = 0;
        for (let word = 0; word < rowWidth; word++) {
          value += patch[group * rowWidth + word] * weights[channel * rowWidth + word];
        }
        const index = (batch * outputChannels + channel) * outputArea + pixel;
        output[index] =
          referenceActivation(value + (options.bias?.[channel] ?? 0), options.activation) +
          (options.residual?.[index] ?? 0);
      }
    }
  }
  return output;
}

type RotaryReference = {
  width: number;
  cosine: Values;
  sine: Values;
  pairing?: 'split-half' | 'interleaved';
};

export function referenceRotary(
  input: Values,
  positionCount: number,
  width: number,
  positionOffset: number,
  rotary: RotaryReference
): Float64Array {
  const output = Float64Array.from(input);
  const pairCount = rotary.width / 2;
  for (let row = 0; row < input.length / width; row++) {
    const base = row * width;
    const position = (row % positionCount) + positionOffset;
    for (let pair = 0; pair < pairCount; pair++) {
      const first = base + (rotary.pairing === 'interleaved' ? 2 * pair : pair);
      const second = first + (rotary.pairing === 'interleaved' ? 1 : pairCount);
      const cosine = rotary.cosine[position * pairCount + pair];
      const sine = rotary.sine[position * pairCount + pair];
      output[first] = input[first] * cosine - input[second] * sine;
      output[second] = input[first] * sine + input[second] * cosine;
    }
  }
  return output;
}

export function referenceAttention(
  query: Values,
  key: Values,
  values: Values,
  shape: {
    batchSize: number;
    headCount: number;
    queryCount: number;
    keyCount: number;
    queryWidth: number;
    valueWidth: number;
  },
  options: {
    scale?: number;
    mask?: {values: Values; shape: readonly [number, number, number, number]};
    rotary?: RotaryReference & {queryPositionOffset?: number; keyPositionOffset?: number};
  } = {}
): Float64Array {
  const {batchSize, headCount, queryCount, keyCount, queryWidth, valueWidth} = shape;
  const {scale = 1 / Math.sqrt(queryWidth), rotary, mask} = options;
  const preparedQueries = rotary
    ? referenceRotary(query, queryCount, queryWidth, rotary.queryPositionOffset ?? 0, rotary)
    : query;
  const preparedKeys = rotary
    ? referenceRotary(key, keyCount, queryWidth, rotary.keyPositionOffset ?? 0, rotary)
    : key;
  const output = new Float64Array(batchSize * headCount * queryCount * valueWidth);
  const scores = new Float64Array(keyCount);
  const included = new Uint8Array(keyCount);
  for (let headBatch = 0; headBatch < batchSize * headCount; headBatch++) {
    for (let queryRow = 0; queryRow < queryCount; queryRow++) {
      const queryBase = (headBatch * queryCount + queryRow) * queryWidth;
      let invalid = false;
      for (let keyRow = 0; keyRow < keyCount; keyRow++) {
        let adjustment = 0;
        if (mask) {
          const indices = [
            Math.floor(headBatch / headCount),
            headBatch % headCount,
            queryRow,
            keyRow
          ];
          const index = mask.shape.reduce(
            (offset, extent, axis) => offset * extent + (extent === 1 ? 0 : indices[axis]),
            0
          );
          adjustment = mask.values[index];
        }
        included[keyRow] = adjustment === -Infinity ? 0 : 1;
        if (included[keyRow] === 0) {
          scores[keyRow] = -Infinity;
          continue;
        }
        const keyBase = (headBatch * keyCount + keyRow) * queryWidth;
        let product = 0;
        for (let channel = 0; channel < queryWidth; channel++) {
          product += preparedQueries[queryBase + channel] * preparedKeys[keyBase + channel];
        }
        const score = product * scale + adjustment;
        invalid ||= !Number.isFinite(Math.fround(score));
        scores[keyRow] = score;
      }
      const destination = (headBatch * queryCount + queryRow) * valueWidth;
      if (invalid) {
        output.fill(NaN, destination, destination + valueWidth);
        continue;
      }
      const maximum = scores.reduce((current, score) => Math.max(current, score), -Infinity);
      if (maximum === -Infinity) continue;
      const probabilities = scores.map(score => Math.exp(score - maximum));
      const denominator = probabilities.reduce((sum, probability) => sum + probability, 0);
      for (let channel = 0; channel < valueWidth; channel++) {
        let sum = 0;
        for (let keyRow = 0; keyRow < keyCount; keyRow++) {
          if (included[keyRow] !== 0 && probabilities[keyRow] > 0) {
            sum +=
              probabilities[keyRow] *
              values[(headBatch * keyCount + keyRow) * valueWidth + channel];
          }
        }
        output[destination + channel] = sum / denominator;
      }
    }
  }
  return output;
}

export function referenceLayerNorm(
  input: Values,
  width: number,
  epsilon: number,
  residual?: Values,
  scale?: Values,
  shift?: Values
): {values: Float64Array; sum: Float64Array} {
  const sum = Float64Array.from(input, (value, index) =>
    Math.fround(value + (residual?.[index] ?? 0))
  );
  const values = new Float64Array(sum.length);
  for (let row = 0; row < sum.length / width; row++) {
    const samples = sum.subarray(row * width, (row + 1) * width);
    const mean = samples.reduce((total, value) => total + value, 0) / width;
    const variance = samples.reduce((total, value) => total + (value - mean) ** 2, 0) / width;
    values.set(
      samples.map(
        (value, channel) =>
          ((value - mean) / Math.sqrt(variance + epsilon)) * (scale?.[channel] ?? 1) +
          (shift?.[channel] ?? 0)
      ),
      row * width
    );
  }
  return {values, sum};
}

export function sampleNeuralValues(length: number, seed: number): Float32Array {
  let state = seed;
  return Float32Array.from({length}, () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 31 - 1;
  });
}

/** Two exact representable binary16 group scales. Original values are clipped to the legal range. */
export function makeQuantizedReference(
  rows: number,
  columns: number,
  groupSize: number,
  bits: 4 | 8
) {
  const groupCount = Math.ceil(columns / groupSize);
  const scales = Uint16Array.from({length: rows * groupCount}, (_, index) =>
    index % 2 === 0 ? 0x3000 : 0x2c00
  ); // 1/8 and 1/16
  const random = sampleNeuralValues(rows * columns, 179);
  const packedValues = new Uint8Array(Math.ceil((rows * columns * bits) / 8));
  const scalesDecoded = Float64Array.from(scales, half => (half === 0x3000 ? 1 / 8 : 1 / 16));
  const original = Float64Array.from(random, (value, index) => {
    const group =
      Math.floor(index / columns) * groupCount + Math.floor((index % columns) / groupSize);
    return value * (bits === 4 ? 7 : 127) * scalesDecoded[group];
  });
  const dequantized = Float64Array.from(original, (value, index) => {
    const group =
      Math.floor(index / columns) * groupCount + Math.floor((index % columns) / groupSize);
    const scale = scalesDecoded[group];
    const quantized = Math.round(value / scale);
    if (bits === 8) packedValues[index] = quantized & 0xff;
    else packedValues[Math.floor(index / 2)] |= (quantized + 8) << (index % 2 === 0 ? 0 : 4);
    return scale * quantized;
  });
  return {packedValues, scales, original, dequantized};
}
