// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  attendMobileSAM,
  normalizeMobileSAM,
  projectMobileSAM
} from '../segment-anything/mobile-sam-kernels';
import type {MobileSAMProgram, MobileSAMTensor} from '../segment-anything/mobile-sam-program';

type TwoWayTransformerModel = {
  channels: number;
  heads: number;
  depth: number;
  feedForwardChannels: number;
  feedForwardLayers: readonly [string, string];
};

const TRANSFORMER_LAYER_NORM_EPSILON = 1e-5;

/** Shared two-way transformer. Callers supply position encoding and checkpoint-specific MLP names. */
export function planSAMTwoWayTransformer(
  program: MobileSAMProgram,
  prefix: string,
  model: TwoWayTransformerModel,
  tokens: MobileSAMTensor,
  image: MobileSAMTensor,
  addImagePosition: (name: string, source: MobileSAMTensor) => MobileSAMTensor,
  inspectProjections?: (name: string, query: MobileSAMTensor, key: MobileSAMTensor) => void
) {
  const {channels, heads, depth, feedForwardChannels, feedForwardLayers} = model;
  const tokenCount = tokens.length / channels;
  let queries = tokens;
  let keys = image;

  const attention = (
    name: string,
    query: MobileSAMTensor,
    key: MobileSAMTensor,
    values: MobileSAMTensor,
    downsample: boolean
  ) => {
    const queryCount = query.length / channels;
    const keyCount = key.length / channels;
    const projectedWidth = downsample ? channels / 2 : channels;
    const projectedQuery = projectMobileSAM(
      program,
      `${name}.q_proj`,
      query,
      queryCount,
      channels,
      projectedWidth
    );
    const projectedKey = projectMobileSAM(
      program,
      `${name}.k_proj`,
      key,
      keyCount,
      channels,
      projectedWidth
    );
    const projectedValue = projectMobileSAM(
      program,
      `${name}.v_proj`,
      values,
      keyCount,
      channels,
      projectedWidth
    );
    inspectProjections?.(name, projectedQuery, projectedKey);
    const response = attendMobileSAM(
      program,
      name,
      projectedQuery,
      projectedKey,
      projectedValue,
      queryCount,
      keyCount,
      projectedWidth,
      heads
    );
    return projectMobileSAM(
      program,
      `${name}.out_proj`,
      response,
      queryCount,
      projectedWidth,
      channels
    );
  };
  const normalize = (name: string, response: MobileSAMTensor, residual?: MobileSAMTensor) =>
    normalizeMobileSAM(program, name, response, channels, TRANSFORMER_LAYER_NORM_EPSILON, residual);

  for (let layer = 0; layer < depth; layer++) {
    const name = `${prefix}.layers.${layer}`;
    const self = layer === 0 ? queries : program.add(`${name}-self-position`, queries, tokens);
    queries = normalize(
      `${name}.norm1`,
      attention(`${name}.self_attn`, self, self, queries, false),
      layer === 0 ? undefined : queries
    );
    const positionedImage = addImagePosition(`${name}-image-position`, keys);
    const positionedQuery = program.add(`${name}-query-position`, queries, tokens);
    queries = normalize(
      `${name}.norm2`,
      attention(`${name}.cross_attn_token_to_image`, positionedQuery, positionedImage, keys, true),
      queries
    );
    const hidden = projectMobileSAM(
      program,
      `${name}.${feedForwardLayers[0]}`,
      queries,
      tokenCount,
      channels,
      feedForwardChannels,
      'relu'
    );
    const response = projectMobileSAM(
      program,
      `${name}.${feedForwardLayers[1]}`,
      hidden,
      tokenCount,
      feedForwardChannels,
      channels
    );
    queries = normalize(`${name}.norm3`, response, queries);
    const updatedQuery = program.add(`${name}-updated-query-position`, queries, tokens);
    keys = normalize(
      `${name}.norm4`,
      attention(`${name}.cross_attn_image_to_token`, positionedImage, updatedQuery, queries, true),
      keys
    );
  }
  const finalQuery = program.add(`${prefix}-final-query-position`, queries, tokens);
  const finalKey = addImagePosition(`${prefix}-final-image-position`, keys);
  queries = normalize(
    `${prefix}.norm_final_attn`,
    attention(`${prefix}.final_attn_token_to_image`, finalQuery, finalKey, keys, true),
    queries
  );
  return {queries, keys};
}

export function predictSAMToken(
  program: MobileSAMProgram,
  name: string,
  queries: MobileSAMTensor,
  token: number,
  channels: number,
  outputWidth: number
) {
  const source = program.allocate(`${name}-token`, channels, 'float32');
  program.kernel(
    source.name,
    {queries},
    {source},
    channels,
    /* wgsl */ `
    source[sourceOffset + index] = queries[queriesOffset + ${token * channels}u + index];
  `
  );
  const first = projectMobileSAM(
    program,
    `${name}.layers.0`,
    source,
    1,
    channels,
    channels,
    'relu'
  );
  const second = projectMobileSAM(
    program,
    `${name}.layers.1`,
    first,
    1,
    channels,
    channels,
    'relu'
  );
  return projectMobileSAM(program, `${name}.layers.2`, second, 1, channels, outputWidth);
}
