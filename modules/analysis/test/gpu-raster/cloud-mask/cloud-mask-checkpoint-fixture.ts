// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import type {CloudWeight} from '../../../src/raster-analysis/cloud-mask/cloud-mask-plan';

/**
 * Counts from the released Safetensors headers. Learned coefficients include weight, bias and
 * normalization scale/shift. The running-statistics and I64 counter entries count only as tensors.
 * Sources are the six V2–V4 files in the official OmniCloudMask model download table.
 */
export const CHECKPOINT_HEADERS = {
  2: {
    regnety_004: {convolutions: 103, tensors: 443, learnedCoefficients: 18039132},
    edgenext_small: {convolutions: 77, tensors: 238, learnedCoefficients: 9297440}
  },
  3: {
    regnety_004: {convolutions: 103, tensors: 443, learnedCoefficients: 18039132},
    edgenext_small: {convolutions: 77, tensors: 238, learnedCoefficients: 9297440}
  },
  4: {
    regnety_004: {convolutions: 96, tensors: 444, learnedCoefficients: 6732716},
    edgenext_small: {convolutions: 79, tensors: 272, learnedCoefficients: 7668428}
  }
} as const;

function getCheckpointTensors(weights: readonly CloudWeight[]) {
  const learned = new Map<string, readonly number[]>();
  const running = new Map<string, readonly number[]>();
  function affine(name: string, channels: number, batchNorm: boolean) {
    learned.set(`${name}.weight`, [channels]);
    learned.set(`${name}.bias`, [channels]);
    if (batchNorm) {
      running.set(`${name}.running_mean`, [channels]);
      running.set(`${name}.running_var`, [channels]);
      running.set(`${name}.num_batches_tracked`, []);
    }
  }
  for (const weight of weights) {
    if (weight.kind === 'convolution') {
      learned.set(`${weight.name}.weight`, weight.shape);
      const channels = weight.shape[0];
      if (weight.bias) learned.set(`${weight.name}.bias`, [channels]);
      if (weight.batchNorm) affine(weight.batchNorm, channels, true);
    } else if (weight.kind === 'affine') {
      affine(weight.name, weight.channels, weight.batchNorm);
    } else {
      learned.set(weight.name, weight.shape);
    }
  }
  return {learned, running};
}

export function countCheckpointTensors(weights: readonly CloudWeight[]) {
  const {learned, running} = getCheckpointTensors(weights);
  const learnedCoefficients = Array.from(learned.values()).reduce(
    (total, shape) => total + shape.reduce((product, dimension) => product * dimension, 1),
    0
  );
  return {tensors: learned.size + running.size, learnedCoefficients};
}

/** Makes a complete synthetic state dictionary with one independently specified BN channel. */
export function createBatchNormCheckpoint(weights: readonly CloudWeight[]) {
  const {learned, running} = getCheckpointTensors(weights);
  const descriptors: Record<
    string,
    {dtype: string; shape: readonly number[]; data_offsets: [number, number]}
  > = {};
  let payloadLength = 0;
  for (const [name, shape] of [...learned, ...running]) {
    const counter = name.endsWith('.num_batches_tracked');
    const byteLength =
      (counter ? 8 : 4) * shape.reduce((product, dimension) => product * dimension, 1);
    descriptors[name] = {
      dtype: counter ? 'I64' : 'F32',
      shape,
      data_offsets: [payloadLength, payloadLength + byteLength]
    };
    payloadLength += byteLength;
  }
  const header = new TextEncoder().encode(JSON.stringify(descriptors));
  const headerLength = Math.ceil(header.length / 8) * 8;
  const dataStart = 8 + headerLength;
  const bytes = new Uint8Array(dataStart + payloadLength);
  const data = new DataView(bytes.buffer);
  data.setBigUint64(0, BigInt(headerLength), true);
  bytes.fill(0x20, 8, dataStart);
  bytes.set(header, 8);
  function set(name: string, index: number, value: number) {
    data.setFloat32(dataStart + descriptors[name].data_offsets[0] + 4 * index, value, true);
  }
  set('encoder.model.stem.conv.weight', 4, 2);
  set('encoder.model.stem.bn.weight', 0, 3);
  set('encoder.model.stem.bn.bias', 0, 5);
  set('encoder.model.stem.bn.running_mean', 0, 4);
  set('encoder.model.stem.bn.running_var', 0, 4);
  return bytes;
}
