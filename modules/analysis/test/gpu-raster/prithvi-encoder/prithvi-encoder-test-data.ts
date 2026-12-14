// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUSpatialContext} from '../../../src/analysis-core/contracts/spatial-context';
import type {PrithviRasterFrame} from '../../../src/raster-analysis/prithvi-encoder/gpu-raster-prithvi-encoder';
import {
  ATTENTION_HEADS,
  CLASS_TOKEN_CHANNELS,
  PATCH_BIAS,
  PATCH_TERMS,
  REFERENCE_BLOCKS,
  REFERENCE_LOCATION_SCALE,
  REFERENCE_TIME_SCALE,
  referenceNormGain,
  referenceNormShift
} from './prithvi-encoder-reference';

// Forces multiple shards without splitting a tensor. The patch projection alone is 1.125 MiB.
export const TEST_WEIGHT_SHARD_BYTES = 2 * 1024 * 1024;
export const TEST_GRID = {
  width: 48,
  height: 32,
  affine: [30, 2, 100, 4, -30, 400],
  pixelInterpretation: 'area',
  coordinateReferenceSystem: {authority: 'EPSG:32618'}
} as const satisfies GPURasterMetadata;
export const TEST_LOCATION_CONTEXT = {
  coordinateSpace: 'longitude-latitude',
  metric: 'none',
  datum: 'EPSG:4326'
} as const satisfies GPUSpatialContext;
export const TEST_TIME = Float32Array.of(2020, 35, 2021, 193);
export const TEST_LOCATION = Float32Array.of(22.5, -116.75);

export function testBand(
  values: GraphDataView<'float32'>,
  validity?: GraphDataView<'uint32'>
): GPURasterBufferBand<'float32'> {
  return {id: values.buffer.id, format: 'float32', storage: {kind: 'buffer', values}, validity};
}

export function testFrame(bands: readonly GPURasterBufferBand<'float32'>[]): PrithviRasterFrame {
  const [blue, green, red, narrowNir, swir1, swir2] = bands;
  return {blue, green, red, narrowNir, swir1, swir2};
}

/** Constructs checkpoint-native [out,in] matrices from semantic sparse test terms. */
export function makePrithviTestCheckpoint(
  withBlockProjections = true
): Record<string, Float32Array> {
  const checkpoint: Record<string, Float32Array> = {};
  const addLinear = (name: string, outputWidth: number, inputWidth: number) => {
    checkpoint[`${name}.weight`] = new Float32Array(outputWidth * inputWidth);
    checkpoint[`${name}.bias`] = new Float32Array(outputWidth);
  };
  const addNorm = (name: string, normIndex: number) => {
    checkpoint[`${name}.weight`] = Float32Array.from({length: 192}, (_, channel) =>
      referenceNormGain(channel, normIndex)
    );
    checkpoint[`${name}.bias`] = Float32Array.from({length: 192}, (_, channel) =>
      referenceNormShift(channel, normIndex)
    );
  };
  checkpoint['encoder.cls_token'] = new Float32Array(192);
  checkpoint['encoder.temporal_embed_enc.scale'] = Float32Array.of(REFERENCE_TIME_SCALE);
  checkpoint['encoder.location_embed_enc.scale'] = Float32Array.of(REFERENCE_LOCATION_SCALE);
  addLinear('encoder.patch_embed.proj', 192, 6 * 16 * 16);
  addNorm('encoder.norm', 24);
  for (const {channel, value} of CLASS_TOKEN_CHANNELS)
    checkpoint['encoder.cls_token'][channel] = value;
  checkpoint['encoder.patch_embed.proj.bias'][PATCH_BIAS.channel] = PATCH_BIAS.value;
  for (const {band, row, column, channel, weight} of PATCH_TERMS) {
    checkpoint['encoder.patch_embed.proj.weight'][((channel * 6 + band) * 16 + row) * 16 + column] =
      weight;
  }
  for (const block of REFERENCE_BLOCKS) {
    const prefix = `encoder.blocks.${block.index}`;
    addNorm(`${prefix}.norm1`, 2 * block.index);
    addNorm(`${prefix}.norm2`, 2 * block.index + 1);
    addLinear(`${prefix}.attn.qkv`, 576, 192);
    addLinear(`${prefix}.attn.proj`, 192, 192);
    addLinear(`${prefix}.mlp.fc1`, 768, 192);
    addLinear(`${prefix}.mlp.fc2`, 192, 768);
    if (!withBlockProjections) continue;
    const queryKeyValue = checkpoint[`${prefix}.attn.qkv.weight`];
    for (const head of ATTENTION_HEADS) {
      const headBase = head.head * 64;
      const query = headBase + head.queryChannel;
      const key = 192 + query;
      const value = 384 + headBase + head.valueChannel;
      queryKeyValue[query * 192 + head.queryInput] = block.attentionScale;
      queryKeyValue[key * 192 + head.keyInput] = 0.5;
      queryKeyValue[value * 192 + head.valueInput] = 1;
      checkpoint[`${prefix}.attn.qkv.bias`][query] = block.queryBias;
      checkpoint[`${prefix}.attn.proj.weight`][
        head.projectedChannel * 192 + headBase + head.valueChannel
      ] = head.projectionWeight * block.projectionScale;
    }
    checkpoint[`${prefix}.mlp.fc1.weight`][block.expandedChannel * 192 + block.expandedInput] =
      0.1875;
    checkpoint[`${prefix}.mlp.fc1.bias`][block.expandedChannel] = block.expansionBias;
    checkpoint[`${prefix}.mlp.fc2.weight`][block.contractedChannel * 768 + block.expandedChannel] =
      0.5;
  }
  return checkpoint;
}
