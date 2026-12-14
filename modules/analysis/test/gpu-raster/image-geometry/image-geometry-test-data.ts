// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import type {ImageGeometryModel} from '../../../src/raster-analysis/image-geometry';
import synthetic from './synthetic-expected.json';

export const SYNTHETIC_GEOMETRY_MODEL: ImageGeometryModel = {
  ...synthetic.model,
  featureBlocks: [0, 1],
  decoderWidths: [6, 5, 4, 3, 4]
};

export const SYNTHETIC_SHARD_BYTES = 24_576;

export function band(
  values: GraphDataView<'float32'>,
  validity?: GraphDataView<'uint32'>
): GPURasterBufferBand<'float32'> {
  return {id: values.buffer.id, format: 'float32', storage: {kind: 'buffer', values}, validity};
}

export function decodeFloats(encoded: string): Float32Array {
  const bytes = Uint8Array.from(atob(encoded), character => character.charCodeAt(0));
  return readFloats(bytes.buffer);
}

export function readFloats(buffer: ArrayBuffer): Float32Array {
  const source = new DataView(buffer);
  return Float32Array.from({length: source.byteLength / 4}, (_, index) =>
    source.getFloat32(index * 4, true)
  );
}

export function createImage(width: number, height: number) {
  const shape = {length: width * height};
  const red = Float32Array.from(
    shape,
    (_, index) => ((17 * (index % width) + 7 * Math.floor(index / width) + 5) % 79) / 78
  );
  const green = Float32Array.from(
    shape,
    (_, index) => ((9 * (index % width) + 19 * Math.floor(index / width) + 2) % 79) / 78
  );
  const blue = Float32Array.from(
    shape,
    (_, index) => ((3 * (index % width) + 29 * Math.floor(index / width) + 37) % 79) / 78
  );
  return [red, green, blue] as const;
}
