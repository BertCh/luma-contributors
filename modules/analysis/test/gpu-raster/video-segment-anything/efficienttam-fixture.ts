// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import type {EfficientTAMConfiguration} from '../../../src/raster-analysis/video-segment-anything/efficienttam-parameters';
import {getEfficientTAMCheckpointLayout} from '../../../src/raster-analysis/video-segment-anything/efficienttam-weights';
import upstreamFixture from './efficienttam-upstream-fixture.json';

export const FIXTURE_CONFIGURATION: EfficientTAMConfiguration = {
  imageSize: 32,
  encoderChannels: 4,
  encoderHeads: 1,
  encoderDepth: 2,
  windowSize: 3,
  windowLayers: [0],
  embeddingChannels: 8,
  decoderHeads: 1,
  decoderDepth: 1,
  memoryChannels: 4,
  memoryDepth: 1
};

export const FIXTURE_GRID = {width: 32, height: 32};

export function createUpstreamFixtureCheckpoint() {
  return Object.fromEntries(
    Object.entries(upstreamFixture.tensorShapes).map(([name, shape]) => {
      const length = shape.reduce((product, dimension) => product * dimension, 1);
      if (name === 'sam_mask_decoder.iou_prediction_head.layers.2.bias')
        return [name, {shape, values: Float32Array.of(-2, -1, 3, 0)}];
      if (name === 'sam_mask_decoder.pred_obj_score_head.layers.2.bias')
        return [name, {shape, values: Float32Array.of(2)}];
      let center = 0;
      let scale =
        1.5 / Math.sqrt(shape.slice(1).reduce((product, dimension) => product * dimension, 1));
      if (name.endsWith('.weight') && shape.length === 1) {
        center = 1;
        scale = 0.125;
      } else if (name.endsWith('.gamma')) {
        center = 0.03;
        scale = 0.02;
      } else if (name.startsWith('obj_ptr_proj') && name.endsWith('.bias')) {
        center = 0.5;
        scale = 0.15;
      } else if (name.endsWith('.bias')) {
        scale = 0.2;
      } else if (name.endsWith('positional_encoding_gaussian_matrix')) {
        scale = 1.5;
      }
      let seed = 2166136261;
      for (const character of name) seed = Math.imul(seed ^ character.charCodeAt(0), 16777619);
      const values = Float32Array.from({length}, () => {
        seed ^= seed << 13;
        seed ^= seed >>> 17;
        seed ^= seed << 5;
        return center + scale * ((2 * (seed & 65535)) / 65535 - 1);
      });
      return [name, {shape, values}];
    })
  );
}

export function createUpstreamFixtureImageChannel(channel: number) {
  return Float32Array.from({length: FIXTURE_GRID.width * FIXTURE_GRID.height}, (_, index) => {
    const column = index % FIXTURE_GRID.width;
    const row = Math.floor(index / FIXTURE_GRID.width);
    return ((column * 17 + row * 13 + channel * 19 + row * column * 3) % 113) / 112;
  });
}

export function band(values: GraphDataView<'float32'>): GPURasterBufferBand<'float32'> {
  return {id: 'channel', format: 'float32', storage: {kind: 'buffer', values}};
}

export function createFixtureCheckpoint() {
  const {weights} = getEfficientTAMCheckpointLayout(FIXTURE_CONFIGURATION);
  const checkpoint = Object.fromEntries(
    Array.from(weights, ([name, {shape, length}]) => [
      name,
      {shape, values: new Float32Array(length)}
    ])
  );
  const set = (name: string, entries: readonly (readonly [number, number])[]) => {
    for (const [index, value] of entries) checkpoint[name].values[index] = value;
  };
  const ones = (name: string) => checkpoint[name].values.fill(1);
  const neck = 'image_encoder.neck.convs.0';
  const decoder = 'sam_mask_decoder';
  const transformer = `${decoder}.transformer`;
  const layer = `${transformer}.layers.0`;
  const memory = 'memory_attention.layers.0.cross_attn_image';
  const downsampler = 'memory_encoder.mask_downsampler.encoder';

  // Read the first red pixel of each patch into two opposite channels.
  set('image_encoder.trunk.patch_embed.proj.weight', [
    [0, 1],
    [3 * 16 ** 2, -1]
  ]);
  // A class position must never be used as a spatial token.
  set('image_encoder.trunk.pos_embed', [[0, 99]]);
  set(`${neck}.conv_1x1.weight`, [
    [0, 1],
    [5, 1]
  ]);
  set(`${neck}.conv_3x3.weight`, [
    [4, 1],
    [8 * 9 + 9 + 4, 1]
  ]);
  ones(`${neck}.norm_0.weight`);
  ones(`${neck}.norm_1.weight`);

  set('no_mem_embed', [
    [0, 0.125],
    [1, -0.125]
  ]);
  set('maskmem_tpos_enc', [
    [0, 0.75],
    [4, -0.25],
    [6 * 4, -0.5]
  ]);
  set(`${memory}.q_proj.bias`, [[0, 1.5]]);
  set(`${memory}.k_proj.bias`, [[0, 0.25]]);
  set(`${memory}.k_proj.weight`, [[0, 1]]);
  set(`${memory}.v_proj.weight`, [[0, 1]]);
  set(`${memory}.out_proj.weight`, [
    [0, 1],
    [8, -1]
  ]);
  ones('memory_attention.norm.weight');

  const prompt = 'sam_prompt_encoder.point_embeddings';
  set(`${prompt}.0.weight`, [[0, -2]]);
  set(`${prompt}.1.weight`, [[0, 2]]);
  set(`${layer}.self_attn.v_proj.weight`, [[0, 1]]);
  set(`${layer}.self_attn.out_proj.weight`, [[0, 1]]);
  for (let norm = 1; norm <= 4; norm++) ones(`${layer}.norm${norm}.weight`);
  ones(`${transformer}.norm_final_attn.weight`);
  set(`${decoder}.pred_obj_score_head.layers.0.weight`, [[0, 1]]);
  set(`${decoder}.pred_obj_score_head.layers.1.weight`, [[0, 1]]);
  set(`${decoder}.pred_obj_score_head.layers.2.weight`, [[0, 1]]);
  set(`${decoder}.pred_obj_score_head.layers.2.bias`, [[0, 1]]);
  set(`${decoder}.iou_prediction_head.layers.2.bias`, [
    [0, -1],
    [1, -2],
    [2, 1]
  ]);
  for (let token = 0; token < 4; token++)
    set(`${decoder}.output_hypernetworks_mlps.${token}.layers.2.bias`, [[0, token + 1]]);
  set('obj_ptr_proj.layers.2.bias', [
    [0, 0.5],
    [4, -0.25]
  ]);
  set('no_obj_ptr', [
    [0, -2],
    [4, 2]
  ]);

  // First transposed convolution component stores four children per output channel.
  set(`${decoder}.output_upscaling.0.weight`, [
    [0, 0.001],
    [1, 0.001],
    [2, 0.001],
    [3, 0.001],
    [12, 0.001],
    [13, 0.001],
    [14, 0.001],
    [15, 0.001]
  ]);
  ones(`${decoder}.output_upscaling.1.weight`);
  set(`${decoder}.output_upscaling.3.weight`, [
    [0, 1],
    [1, 2],
    [2, 3],
    [3, 4]
  ]);

  // Pick the center tap of each stride-2 mask convolution. All channel vectors but
  // the first channel remain zero, so the oracle can evaluate the norms analytically.
  for (let layer = 0; layer < 4; layer++) {
    set(`${downsampler}.${layer * 3}.weight`, [[4, 1]]);
    ones(`${downsampler}.${layer * 3 + 1}.weight`);
  }
  set(`${downsampler}.12.weight`, [[0, 0.25]]);
  set('memory_encoder.pix_feat_proj.weight', [[0, 1]]);
  set('memory_encoder.out_proj.weight', [[0, 1]]);
  return checkpoint;
}

export function createFixtureRed(patchSignals: readonly [number, number, number, number]) {
  return Float32Array.from({length: FIXTURE_GRID.width * FIXTURE_GRID.height}, (_, index) => {
    const patch =
      Math.floor(index / FIXTURE_GRID.width / 16) * 2 +
      Math.floor((index % FIXTURE_GRID.width) / 16);
    return 0.485 + 0.229 * patchSignals[patch];
  });
}
