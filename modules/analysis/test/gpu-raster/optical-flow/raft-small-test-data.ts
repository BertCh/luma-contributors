// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import type {RaftSmallWeightLayout} from '../../../src/raster-analysis/optical-flow';

// The sum of the maxima of the fine noise, weighted coarse noise and stripes.
const TRANSLATED_PATTERN_MAXIMUM = 255 + 3 * 255 + 127;

export function band(
  values: GraphDataView<'float32'>,
  validity?: GraphDataView<'uint32'>
): GPURasterBufferBand<'float32'> {
  return {id: 'input', format: 'float32', storage: {kind: 'buffer', values}, validity};
}

function mixUnsigned(value: number): number {
  let mixed = Math.imul(value ^ (value >>> 16), 0x7feb352d);
  mixed = Math.imul(mixed ^ (mixed >>> 15), 0x846ca68b);
  return (mixed ^ (mixed >>> 16)) >>> 0;
}

export function randomWeights(layout: RaftSmallWeightLayout): Float32Array {
  const result = new Float32Array(layout.elementCount);
  for (const {offset, shape} of Object.values(layout.tensors)) {
    const count = shape.reduce((product, dimension) => product * dimension, 1);
    const scale = shape.length === 4 ? 0.95 / Math.sqrt(count / shape[0]) : 0.04;
    for (let index = offset; index < offset + count; index++) {
      result[index] = ((mixUnsigned(index) & 65535) / 32768 - 1) * scale;
    }
  }
  return result;
}

export function syntheticImages(width: number, height: number) {
  const first = [0, 1, 2].map(channel =>
    Float32Array.from({length: width * height}, (_, index) => {
      const column = index % width;
      const row = Math.floor(index / width);
      return (
        (((13 + 3 * channel) * column +
          (9 + channel) * row +
          column * row * (channel + 1) +
          31 * channel) %
          257) /
        256
      );
    })
  );
  const second = Float32Array.from({length: width * height}, (_, index) => {
    const column = index % width;
    const row = Math.floor(index / width);
    return ((11 * column + 5 * row * row + column * row + 53) % 257) / 256;
  });
  return {first, second};
}

export function translatedImage(
  width: number,
  height: number,
  horizontal: number,
  vertical: number
) {
  return [0, 1, 2].map(channel =>
    Float32Array.from({length: width * height}, (_, index) => {
      const column = (index % width) - horizontal;
      const row = Math.floor(index / width) - vertical;
      const fine = mixUnsigned(column * 719 + row * 93251 + channel * 15439) & 255;
      const coarse =
        mixUnsigned(Math.floor(column / 6) * 631 + Math.floor(row / 6) * 56807 + channel * 1327) &
        255;
      const stripes = (11 * column + 7 * row + 33 * channel) & 127;
      return (2 * (fine + 3 * coarse + stripes)) / TRANSLATED_PATTERN_MAXIMUM - 1;
    })
  );
}
