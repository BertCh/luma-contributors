// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import type {
  MonocularDepthModel,
  MonocularDepthWeightLayout
} from '../../../src/raster-analysis/monocular-depth';
import {MONOCULAR_DEPTH_PATCH_SIZE} from '../../../src/raster-analysis/monocular-depth';
import synthetic from './fixtures/synthetic-expected.json';

export const SYNTHETIC_DEPTH_MODEL: MonocularDepthModel = {
  ...synthetic.model,
  reassemblyChannels: [4, 6, 8, 10]
};

export function band(
  values: GraphDataView<'float32'>,
  validity?: GraphDataView<'uint32'>
): GPURasterBufferBand<'float32'> {
  return {id: 'rgb-band', format: 'float32', storage: {kind: 'buffer', values}, validity};
}

export function depthImage(width: number, height: number, distinctLastPatch = false) {
  const channel = (band: number) =>
    Float32Array.from({length: width * height}, (_, pixel) => {
      const row = Math.floor(pixel / width);
      const column = pixel % width;
      if (
        distinctLastPatch &&
        row >= height - MONOCULAR_DEPTH_PATCH_SIZE &&
        column >= width - MONOCULAR_DEPTH_PATCH_SIZE
      ) {
        return band === 1 ? 0 : 1;
      }
      return (
        ((pixel * 13 + row * 29 + column * 7 + 53 * band + row * column * (band + 1)) % 251) / 250
      );
    });
  return [channel(0), channel(1), channel(2)] as const;
}

export function depthWeights(layout: MonocularDepthWeightLayout): Float32Array[] {
  const buffers = layout.bufferLengths.map(length => new Float32Array(length));
  for (const [name, {shape, buffer, offset}] of Object.entries(layout.tensors)) {
    if (/layer[1-4]_rn\.bias$/.test(name)) continue;
    let state = 2166136261;
    for (const character of name) state = Math.imul(16777619, state ^ character.charCodeAt(0));
    const count = shape.reduce((total, axis) => total * axis, 1);
    const fanIn =
      shape.length === 2 ? shape[0] : shape.slice(1).reduce((total, axis) => total * axis, 1);
    const matrix = name.endsWith('.weight') && shape.length > 1;
    const gain =
      name.includes('.norm') && name.endsWith('.weight')
        ? 1
        : name.endsWith('.gamma')
          ? 0.8
          : name.endsWith('.output_conv2.2.bias')
            ? 0.5
            : 0;
    const scale = matrix ? 1.35 / Math.sqrt(fanIn) : 0.2;
    for (let index = 0; index < count; index++) {
      state = Math.imul(1664525, state) + 1013904223;
      const signed = ((state >>> 8) / 2 ** 24) * 2 - 1;
      buffers[buffer][offset + index] = gain + signed * scale;
    }
  }
  return buffers;
}

export function decodeDepthFloats(encoded: string): Float32Array {
  const bytes = Uint8Array.from(atob(encoded), character => character.charCodeAt(0));
  return readDepthFloats(bytes.buffer);
}

export function readDepthFloats(buffer: ArrayBuffer): Float32Array {
  const view = new DataView(buffer);
  return Float32Array.from({length: buffer.byteLength / 4}, (_, index) =>
    view.getFloat32(index * 4, true)
  );
}
