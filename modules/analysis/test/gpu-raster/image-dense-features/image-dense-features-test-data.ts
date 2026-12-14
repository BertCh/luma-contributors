// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import type {ImageDenseFeaturesWeightLayout} from '../../../src/raster-analysis/image-dense-features';

export const SYNTHETIC_WEIGHT_SHARD_BYTES = 4500;

export function band(
  values: GraphDataView<'float32'>,
  validity?: GraphDataView<'uint32'>
): GPURasterBufferBand<'float32'> {
  return {id: 'image-band', format: 'float32', storage: {kind: 'buffer', values}, validity};
}

export function imageSamples(
  width: number,
  height: number
): [Float32Array, Float32Array, Float32Array] {
  const channelSamples = (channel: number) =>
    Float32Array.from({length: width * height}, (_, index) => {
      const row = Math.floor(index / width);
      const column = index % width;
      return ((17 * column + 31 * row + 47 * channel + (channel + 1) * row * column) % 251) / 250;
    });
  return [channelSamples(0), channelSamples(1), channelSamples(2)];
}

export function randomWeightShards(layout: ImageDenseFeaturesWeightLayout): Float32Array[] {
  const shards = layout.bufferLengths.map(length => new Float32Array(length));
  for (const [name, {buffer, offset, shape}] of Object.entries(layout.tensors)) {
    const length = shape.reduce((product, axis) => product * axis, 1);
    const matrix = name.endsWith('.weight') && shape.length === 2;
    const gain =
      name.endsWith('.gamma') ||
      name.endsWith('norm.weight') ||
      (name.includes('.norm') && name.endsWith('.weight'));
    const inputWidth = shape[0];
    const outputWidth = shape[1];
    let state = 2166136261;
    for (const character of name) {
      state = Math.imul(state ^ character.charCodeAt(0), 16777619) >>> 0;
    }
    for (let sourceIndex = 0; sourceIndex < length; sourceIndex++) {
      state = (Math.imul(1664525, state) + 1013904223) >>> 0;
      const sample = (state >>> 8) / 8388608 - 1;
      const value = gain
        ? 0.8 + 0.35 * sample
        : sample * (matrix ? 0.9 / Math.sqrt(inputWidth) : 0.32);
      const index = matrix
        ? (sourceIndex % inputWidth) * outputWidth + Math.floor(sourceIndex / inputWidth)
        : sourceIndex;
      shards[buffer][offset + index] = value;
    }
  }
  return shards;
}

export function decodeFloat64(encoded: string): Float64Array {
  const bytes = Uint8Array.from(atob(encoded), value => value.charCodeAt(0));
  const view = new DataView(bytes.buffer);
  return Float64Array.from({length: bytes.length / 8}, (_, index) =>
    view.getFloat64(index * 8, true)
  );
}

export function decodeFloat32(bytes: ArrayBuffer): Float32Array {
  const view = new DataView(bytes);
  return Float32Array.from({length: bytes.byteLength / 4}, (_, index) =>
    view.getFloat32(index * 4, true)
  );
}
