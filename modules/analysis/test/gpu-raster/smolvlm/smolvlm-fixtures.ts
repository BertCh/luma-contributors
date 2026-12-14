// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {
  getSmolVLMWeightShapes,
  type SmolVLMModel
} from '../../../src/raster-analysis/smolvlm/smolvlm-parameters';
import {
  GPUGraphDataView as GraphDataView,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import type {GPUSmolVLMContinuation} from '../../../src/raster-analysis/smolvlm/smolvlm-ports';

export const TINY_MODEL: SmolVLMModel = {
  imageSize: 8,
  patchSize: 2,
  scaleFactor: 2,
  visionWidth: 8,
  visionHeadCount: 2,
  visionLayerCount: 2,
  visionIntermediateWidth: 11,
  visionEpsilon: 1e-6,
  textWidth: 12,
  queryHeadCount: 4,
  keyValueHeadCount: 2,
  headWidth: 4,
  textLayerCount: 2,
  textIntermediateWidth: 17,
  textEpsilon: 1e-5,
  rotaryTheta: 100000,
  vocabularySize: 19,
  maximumPositionCount: 48,
  imageTokenId: 18,
  endTokenIds: [0]
};

export const TINY_PROMPT = Uint32Array.of(1, 18, 18, 18, 18, 3, 18, 18, 18, 18);
export const MAXIMUM_NEW_TOKENS = 4;

export function getPrefillAttentionRows<Parameters>(
  nodes: readonly GPUCommandNode<Parameters>[]
): GraphDataView<'float32'> {
  const writer = nodes.find(node => node.id.endsWith('-text-attention-rows'));
  const destination = writer?.resources?.find(
    resource => resource.usage === 'storage-read-write' && 'buffer' in resource
  );
  const view = destination && 'buffer' in destination ? destination.buffer : undefined;
  if (!(view instanceof GraphDataView) || view.format !== 'float32') {
    throw new Error('per-head prefill must expose its position-major float32 attention rows');
  }
  return view as GraphDataView<'float32'>;
}

export function createContinuationViews(
  model: SmolVLMModel,
  capacity: number,
  allocate: <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => GraphDataView<Format>
): GPUSmolVLMContinuation {
  const cacheWords = capacity * model.keyValueHeadCount * model.headWidth;
  const rotaryWords = (capacity * model.headWidth) / 2;
  return {
    capacity,
    layers: Array.from({length: model.textLayerCount}, (_, index) => ({
      key: allocate(`key-${index}`, 'float32', cacheWords),
      values: allocate(`values-${index}`, 'float32', cacheWords),
      count: allocate(`count-${index}`, 'uint32', 1)
    })),
    state: allocate('continuation-state', 'uint32', 3),
    position: allocate('continuation-position', 'uint32', 1),
    token: allocate('continuation-token', 'uint32', 1),
    cosine: allocate('continuation-cosine', 'float32', rotaryWords),
    sine: allocate('continuation-sine', 'float32', rotaryWords)
  };
}

/** Distinct prepared NCHW planes for model parity tests, with no image preprocessing dependency. */
export function referenceImage(seed: number): Float32Array {
  const side = TINY_MODEL.imageSize;
  return Float32Array.from({length: 3 * side ** 2}, (_, index) => {
    const channel = Math.floor(index / side ** 2);
    const row = Math.floor(index / side) % side;
    const column = index % side;
    return (
      (2 * ((73 * row + 31 * column + 53 * channel + seed * (13 + column * channel)) % 256)) / 255 -
      1
    );
  });
}

export function createTinyWeights(seed: number, model: SmolVLMModel = TINY_MODEL) {
  let state = seed;
  return new Map(
    Object.entries(getSmolVLMWeightShapes(model)).map(
      ([name, shape]) =>
        [
          name,
          Float32Array.from(
            {length: shape.reduce((size, dimension) => size * dimension, 1)},
            () => {
              state = (state * 16807) % 2147483647;
              const value = state / 2147483647 - 0.5;
              return name.includes('norm') && name.endsWith('.weight')
                ? 1 + value / 5
                : value * 0.8;
            }
          )
        ] as const
    )
  );
}

export function createIdentityTransformerWeights(model: SmolVLMModel = TINY_MODEL) {
  const weights = createTinyWeights(19, model);
  for (const [name, tensor] of weights) {
    tensor.fill(Number(name.includes('norm') && name.endsWith('.weight')));
  }
  return weights;
}

/** In-memory safetensors fixture bytes, assembled for the upload adapter tests. */
export function makeWeightFixture(
  weights: ReadonlyMap<string, Float32Array>,
  model: SmolVLMModel = TINY_MODEL
): Uint8Array {
  const shapes = getSmolVLMWeightShapes(model);
  let byteLength = 0;
  const tensors = [...weights].map(([name, data]) => {
    const start = byteLength;
    byteLength += data.byteLength;
    return [name, {dtype: 'F32', shape: shapes[name], data_offsets: [start, byteLength]}] as const;
  });
  const header = new TextEncoder().encode(JSON.stringify(Object.fromEntries(tensors)));
  const bytes = new Uint8Array(8 + header.length + byteLength);
  bytes.set(header, 8);
  const words = new DataView(bytes.buffer);
  words.setBigUint64(0, BigInt(header.length), true);
  let offset = 8 + header.length;
  for (const tensor of weights.values()) {
    for (const value of tensor) {
      words.setFloat32(offset, value, true);
      offset += 4;
    }
  }
  return bytes;
}
