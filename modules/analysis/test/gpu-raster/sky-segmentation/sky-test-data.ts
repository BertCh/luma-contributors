// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {ReferenceModel} from './u2netp-reference';

type TestTensor = {shape: number[]; values: Float32Array; halfWords?: Uint16Array};

export const RANDOM_PROGRAM = [
  ['conv', 'early', 'input', 'encoder', 2, 2],
  ['relu', 'nonlinear', 'early'],
  ['pool', 'pooled', 'nonlinear'],
  ['conv', 'low', 'pooled', 'bottleneck', 1, 0],
  ['up', 'upsampled', 'low', 'nonlinear'],
  ['cat', 'joined', ['upsampled', 'nonlinear']],
  ['conv', 'mixed', 'joined', 'decoder', 1, 0],
  ['conv', 'skip', 'input', 'skip', 1, 0],
  ['add', 'logit', 'mixed', 'skip'],
  ['sigmoid', 'output', 'logit']
];

export function encodeTestWeights(
  operations: readonly unknown[],
  tensors: Record<string, TestTensor>,
  metadata: Record<string, unknown> = {}
): Uint8Array {
  const header: Record<string, unknown> = {
    __metadata__: {
      layout: 'rigi-u2netp-1',
      input: 'input',
      output: 'output',
      program: JSON.stringify(operations),
      ...metadata
    }
  };
  let length = 0;
  for (const [name, tensor] of Object.entries(tensors)) {
    const byteLength = (tensor.halfWords ?? tensor.values).byteLength;
    header[name] = {
      dtype: tensor.halfWords ? 'F16' : 'F32',
      shape: tensor.shape,
      data_offsets: [length, length + byteLength]
    };
    length += byteLength;
  }
  const text = new TextEncoder().encode(JSON.stringify(header));
  const bytes = new Uint8Array(8 + text.length + length);
  bytes.set(text, 8);
  const data = new DataView(bytes.buffer);
  data.setBigUint64(0, BigInt(text.length), true);
  let offset = 8 + text.length;
  for (const tensor of Object.values(tensors)) {
    if (tensor.halfWords) {
      for (const word of tensor.halfWords) {
        data.setUint16(offset, word, true);
        offset += 2;
      }
    } else {
      for (const value of tensor.values) {
        data.setFloat32(offset, value, true);
        offset += 4;
      }
    }
  }
  return bytes;
}

export function randomWeights() {
  // Fixed seed and non-center taps distinguish dilated convolution from center-only and ordinary convolution.
  let seed = 5129;
  const random = () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return (seed / 0x100000000 - 0.5) * 0.4;
  };
  const tensors: Record<string, TestTensor> = {};
  for (const [name, outputs, inputs, kernel] of [
    ['encoder', 3, 3, 3],
    ['bottleneck', 2, 3, 1],
    ['decoder', 1, 5, 1],
    ['skip', 1, 3, 1]
  ] as const) {
    tensors[`${name}.w`] = {
      shape: [outputs, inputs, kernel, kernel],
      values: Float32Array.from({length: outputs * inputs * kernel ** 2}, random)
    };
    tensors[`${name}.b`] = {shape: [outputs], values: Float32Array.from({length: outputs}, random)};
  }
  return {
    tensors,
    bytes: encodeTestWeights(RANDOM_PROGRAM, tensors),
    model: referenceModel(RANDOM_PROGRAM, tensors)
  };
}

function referenceModel(
  operations: readonly unknown[],
  tensors: Record<string, TestTensor>
): ReferenceModel {
  return {
    input: 'input',
    output: 'output',
    operations,
    tensors: new Map(
      Object.entries(tensors).map(([name, {shape, values}]) => [
        name,
        {shape, read: (index: number) => values[index]}
      ])
    )
  };
}

export function blueSkyWeights(logitRange = 4) {
  const operations = [
    ['conv', 'logit', 'input', 'blue', 1, 0],
    ['sigmoid', 'output', 'logit']
  ];
  // Undo ImageNet normalization and center the logits on half the blue channel range.
  const tensors = {
    'blue.w': {shape: [1, 3, 1, 1], values: Float32Array.of(0, 0, logitRange * 0.225)},
    'blue.b': {shape: [1], values: Float32Array.of(logitRange * (0.406 - 0.5))}
  };
  return {
    bytes: encodeTestWeights(operations, tensors),
    model: referenceModel(operations, tensors)
  };
}

/** Independently specified IEEE binary16 words and their mathematical values. */
export function halfTileWeights() {
  const stemWeights = new Uint16Array(27);
  const stemValues = new Float32Array(27);
  stemWeights.set([0x3e00, 0xb600, 0x0001], 24);
  stemValues.set([1.5, -0.375, 2 ** -24], 24);
  const stemBias = new Uint16Array(9).fill(0x4000);
  const biasValues = new Float32Array(9).fill(2);
  stemBias.set([0x8001, 0xb800], 7);
  biasValues.set([-(2 ** -24), -0.5], 7);
  const projection = new Uint16Array(9);
  const projectionValues = new Float32Array(9);
  projection[8] = 0x3a00;
  projectionValues[8] = 0.75;
  const tensors = {
    'stem.w': {shape: [9, 3, 1, 1], values: stemValues, halfWords: stemWeights},
    'stem.b': {shape: [9], values: biasValues, halfWords: stemBias},
    'head.w': {shape: [1, 9, 1, 1], values: projectionValues, halfWords: projection},
    'head.b': {shape: [1], values: Float32Array.of(0.25), halfWords: Uint16Array.of(0x3400)}
  };
  const operations = [
    ['conv', 'expanded', 'input', 'stem', 1, 0],
    ['conv', 'logit', 'expanded', 'head', 1, 0],
    ['sigmoid', 'output', 'logit']
  ];
  return {tensors, bytes: encodeTestWeights(operations, tensors)};
}

export function cancellingHalfWeights() {
  const operations = [
    ['conv', 'expanded', 'input', 'stem', 1, 0],
    ['conv', 'logit', 'expanded', 'head', 1, 0],
    ['sigmoid', 'output', 'logit']
  ];
  return encodeTestWeights(operations, {
    'stem.w': {
      shape: [2, 3, 1, 1],
      values: new Float32Array(6),
      halfWords: new Uint16Array(6)
    },
    'stem.b': {
      shape: [2],
      values: Float32Array.of(8192, 8192),
      halfWords: Uint16Array.of(0x7000, 0x7000)
    },
    'head.w': {
      shape: [1, 2, 1, 1],
      values: Float32Array.of(8192, -8192),
      halfWords: Uint16Array.of(0x7000, 0xf000)
    },
    'head.b': {shape: [1], values: Float32Array.of(-1), halfWords: Uint16Array.of(0xbc00)}
  });
}

export function skyBand<Format extends 'float32' | 'uint32'>(
  values: GraphDataView<Format>,
  validity?: GraphDataView<'uint32'>
) {
  return {
    id: 'image-band',
    format: values.format,
    storage: {kind: 'buffer' as const, values},
    validity
  };
}

export function rgba(red: number, green: number, blue: number, alpha = 255) {
  return (red | (green << 8) | (blue << 16) | (alpha << 24)) >>> 0;
}
