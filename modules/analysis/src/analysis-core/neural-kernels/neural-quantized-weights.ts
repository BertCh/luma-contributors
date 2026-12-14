// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {ShaderModule} from '@luma.gl/shaders';
import {captureConstructionFields} from '../kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement,
  validateViewLength
} from '../kernels/gpu-contributor-utils';
import {
  neuralBinding,
  neuralElementCount,
  NEURAL_MAXIMUM_WORD_COUNT,
  type NeuralFloatView
} from './neural-kernel';

export type NeuralQuantizedWeightLayout = {
  /** Signed two's-complement bytes or offset-binary nibbles (stored value minus eight). */
  bits: 8 | 4;
  /** Number of consecutive columns sharing a scale. The final group of each row can be short. */
  groupSize: number;
};

export type GPUNeuralWeights =
  | {format: 'float32'; values: NeuralFloatView}
  | ({format: 'int8' | 'int4'; words: GraphDataView<'uint32'>} & {groupSize: number});

function getQuantizedWeightLayout(
  id: string,
  layout: NeuralQuantizedWeightLayout,
  rows: number,
  columns: number,
  port = 'weights'
) {
  const {bits, groupSize} = layout;
  validateCapacity(id, `${port} rows`, rows, 1, NEURAL_MAXIMUM_WORD_COUNT);
  validateCapacity(id, `${port} columns`, columns, 1, NEURAL_MAXIMUM_WORD_COUNT);
  validateRequirement(id, bits === 4 || bits === 8, `${port}.bits must be 4 or 8`);
  validateCapacity(id, `${port}.groupSize`, groupSize, 1, NEURAL_MAXIMUM_WORD_COUNT);
  const elementCount = neuralElementCount(id, `${port} element count`, rows, columns);
  const groupCount = Math.ceil(columns / groupSize);
  const scaleCount = rows * groupCount;
  const valueByteLength = Math.ceil(elementCount / (8 / bits));
  const scaleWordOffset = Math.ceil(valueByteLength / 4);
  const wordCount = scaleWordOffset + Math.ceil(scaleCount / 2);
  return {groupCount, scaleCount, valueByteLength, scaleWordOffset, wordCount};
}

/**
 * Packs Rigi's U8 value bytes and little-endian binary16 scales into one caller-uploadable buffer.
 * Weights occupy the first words in flat row-major order, low lanes first. The next whole word
 * starts the half scales, lower half first, with one scale per row group. Padding is zeroed.
 */
export function packNeuralQuantizedWeights(
  packedValues: Uint8Array,
  scales: Uint16Array | DataView,
  layout: NeuralQuantizedWeightLayout,
  rows: number,
  columns: number
): Uint32Array {
  const id = 'neural-quantized-weights';
  const {valueByteLength, scaleCount, scaleWordOffset, wordCount} = getQuantizedWeightLayout(
    id,
    layout,
    rows,
    columns
  );
  validateViewLength(id, 'packedValues', packedValues, valueByteLength);
  validateViewLength(id, 'scales bytes', {length: scales.byteLength}, scaleCount * 2);
  const words = new Uint32Array(wordCount);
  for (let index = 0; index < packedValues.length; index++) {
    words[Math.floor(index / 4)] |= packedValues[index] << ((index % 4) * 8);
  }
  for (let index = 0; index < scaleCount; index++) {
    const half = scales instanceof DataView ? scales.getUint16(index * 2, true) : scales[index];
    words[scaleWordOffset + Math.floor(index / 2)] |= half << ((index % 2) * 16);
  }
  return words;
}

const SHADER_HALF_SCALES: ShaderModule = {name: 'neuralHalfScales', source: 'enable f16;'};

export function getNeuralWeightShader(
  id: string,
  weights: GPUNeuralWeights,
  rows: number,
  columns: number,
  shaderFloat16: boolean,
  port = 'weights',
  allowQuantized = true
) {
  validateRequirement(id, Boolean(weights), `${port} must supply a float32, int8 or int4 view`);
  const {format} = weights;
  if (format === 'float32') {
    const {values} = captureConstructionFields(weights, ['values']);
    return {
      floatValues: values,
      binding: neuralBinding(id, port, values, 'float32', rows * columns, 'read', 'weights'),
      declarations: `fn loadWeight(row: u32, column: u32) -> f32 {
        return weights[weightsOffset + row * ${columns}u + column];
      }`
    };
  }
  validateRequirement(
    id,
    format === 'int8' || format === 'int4',
    `${port}.format must be float32, int8 or int4`
  );
  validateRequirement(id, allowQuantized, `${port} must be float32 unless transposeRight is true`);
  const {groupSize, words} = captureConstructionFields(weights, ['groupSize', 'words']);
  const bits = format === 'int8' ? 8 : 4;
  const {groupCount, scaleWordOffset, wordCount} = getQuantizedWeightLayout(
    id,
    {bits, groupSize},
    rows,
    columns,
    port
  );
  const lanesPerWord = 32 / bits;
  const getScale = shaderFloat16
    ? `let scaleHalf = (scaleWord >> (scaleLane * 16u)) & 0xffffu;
      var scale: f32;
      if ((scaleHalf & 0x7c00u) == 0u) {
        // Widen a binary16 subnormal without f16 arithmetic that may flush it to zero.
        scale = unpack2x16float(scaleWord)[scaleLane];
      } else {
        scale = f32(bitcast<vec2<f16>>(scaleWord)[scaleLane]);
      }`
    : 'let scale = unpack2x16float(scaleWord)[scaleLane];';
  const signed = bits === 8 ? 'bitcast<i32>(bits << 24u) >> 24u' : 'i32(bits) - 8';
  return {
    binding: neuralBinding(id, port, words, 'uint32', wordCount, 'read', 'weights'),
    modules: shaderFloat16 ? [SHADER_HALF_SCALES] : undefined,
    declarations: `fn loadWeight(row: u32, column: u32) -> f32 {
      let element = row * ${columns}u + column;
      let word = weights[weightsOffset + element / ${lanesPerWord}u];
      let bits = (word >> ((element % ${lanesPerWord}u) * ${bits}u)) & ${2 ** bits - 1}u;
      let scaleIndex = row * ${groupCount}u + column / ${groupSize}u;
      let scaleWord = weights[weightsOffset + ${scaleWordOffset}u + scaleIndex / 2u];
      let scaleLane = scaleIndex & 1u;
      ${getScale}
      return f32(${signed}) * scale;
    }`
  };
}
