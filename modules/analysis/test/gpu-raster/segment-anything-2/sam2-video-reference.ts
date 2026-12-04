// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {TEST_MODEL} from './sam2-fixture';
import {geluReference, resizeLogits} from './sam2-reference';

export const VIDEO_TEST_MODEL = {...TEST_MODEL, decoderDepth: 1};
export const VIDEO_TEST_MEMORY_CHANNELS = 4;
export const VIDEO_TEST_CAPACITY = 3;
export const VIDEO_TEST_MEMORY_DEPTH = 2;
export const VIDEO_TEST_WIDTH = 16;
export const VIDEO_TEST_SLOT_LENGTH = 32;
const POINTER_BIAS = [0.25, -0.5, 0, 0, 0.75, 0.5, 0, 0, -0.25, 0.5, 0, 0, 1, -0.75, 0, 0];
const TOKEN_QUERIES = [2, 0, -2, 0];
const SELF_SCALES = [0.65, -0.8];
const CROSS_SCALES = [
  [1, 0.5],
  [0.4, -0.25]
];
const MLP_SCALES = [0.8, -0.55];
const NO_MEMORY = Math.fround(0.4);

export const VIDEO_TEST_ROWS = [
  [
    [1, 0.25],
    [0.5, -0.2],
    [-0.5, 0.5],
    [2, 0.25]
  ],
  [
    [-0.25, 0.5],
    [0.3, 1],
    [0.7, -0.3],
    [1.5, 0.75]
  ],
  [
    [1.4, -0.5],
    [-0.3, 0.8],
    [0.2, 1.5],
    [-0.1, 0.25]
  ]
] as const;

export function videoTestEmbedding(rows: readonly (readonly number[])[]) {
  return Float32Array.from(
    rows.flatMap(row => Array.from({length: VIDEO_TEST_WIDTH}, (_, channel) => row[channel] ?? 0))
  );
}

export function getVideoTestWeights(prompt: boolean): Record<string, readonly number[]> {
  const decoder = 'mask_decoder';
  const pointerQueries = `${decoder}.transformer.final_attn_token_to_image`;
  const coefficients: Record<string, readonly number[]> = {
    [`${decoder}.transformer.layers.0.norm4.weight`]: [1],
    [`${decoder}.mask_tokens.weight`]: TOKEN_QUERIES.flatMap(value => [
      value,
      ...Array(15).fill(0)
    ]),
    [`${pointerQueries}.q_proj.weight`]: [1],
    [`${pointerQueries}.k_proj.weight`]: [1],
    [`${pointerQueries}.v_proj.weight`]: [1],
    [`${pointerQueries}.out_proj.weight`]: [1],
    [`${pointerQueries}.out_proj.bias`]: [0, 2],
    [`${decoder}.transformer.norm_final_attn.weight`]: [1],
    [`${decoder}.transformer.norm_final_attn.bias`]: [4],
    [`${decoder}.output_upscaling.0.weight`]: [1, 1, 1, 1],
    [`${decoder}.output_upscaling.0.bias`]: [0, 1],
    [`${decoder}.output_upscaling.1.weight`]: [1],
    [`${decoder}.output_upscaling.3.weight`]: [1, 1, 1, 1],
    [`${decoder}.iou_prediction_head.layers.2.bias`]: [-1, 0, 2, 1],
    [`${decoder}.pred_obj_score_head.layers.2.bias`]: [2],
    [`${decoder}.output_hypernetworks_mlps.2.layers.2.bias`]: [1],
    'obj_ptr_proj.layers.0.weight': [1],
    'obj_ptr_proj.layers.1.weight': [1],
    'obj_ptr_proj.layers.2.weight': [1],
    'obj_ptr_proj.layers.2.bias': POINTER_BIAS,
    no_obj_ptr: [4],
    no_obj_embed_spatial: [2, 3],
    'memory_encoder.mask_downsampler.encoder.12.weight': [...Array(256).fill(0), 1],
    'memory_encoder.pix_feat_proj.weight': [1],
    // Copy image channel zero and encoded mask channel one into memory.
    'memory_encoder.out_proj.weight': [1, ...Array(16).fill(0), 1]
  };
  // Set row 0 / input 0 at the center of each 3×3 kernel. Only channel zero has a gain.
  for (let layer = 0; layer < 4; layer++) {
    const prefix = 'memory_encoder.mask_downsampler.encoder';
    coefficients[`${prefix}.${layer * 3}.weight`] = [0, 0, 0, 0, 1];
    coefficients[`${prefix}.${layer * 3 + 1}.weight`] = [1];
  }
  if (prompt) {
    coefficients['no_mem_embed'] = [NO_MEMORY];
  } else {
    const leadingPair = [1, 0, 0, 0, 0, 1];
    for (let layer = 0; layer < VIDEO_TEST_MEMORY_DEPTH; layer++) {
      const name = `memory_attention.layers.${layer}`;
      const cross = `${name}.cross_attn_image`;
      coefficients[`${name}.norm1.weight`] = [1];
      coefficients[`${name}.self_attn.v_proj.weight`] = [1];
      coefficients[`${name}.self_attn.out_proj.weight`] = [SELF_SCALES[layer]];
      coefficients[`${name}.norm2.weight`] = [1];
      coefficients[`${cross}.q_proj.weight`] = [1];
      coefficients[`${cross}.q_proj.bias`] = [0, 0.25];
      coefficients[`${cross}.k_proj.weight`] = leadingPair;
      coefficients[`${cross}.v_proj.weight`] = leadingPair;
      coefficients[`${cross}.out_proj.weight`] = CROSS_SCALES[layer];
      coefficients[`${name}.norm3.weight`] = [0, 1];
      coefficients[`${name}.linear1.weight`] = [0, 1];
      coefficients[`${name}.linear2.weight`] = [MLP_SCALES[layer]];
    }
    coefficients['memory_attention.norm.weight'] = Array(16).fill(1);
    coefficients['obj_ptr_tpos_proj.weight'] = [1];
    coefficients['maskmem_tpos_enc'] = [-0.4, ...Array(23).fill(0), 0.6];
  }
  return coefficients;
}

// Independently evaluate the nonzero coefficients of the synthetic checkpoint. This
// uses dense softmax over the live rows and a two-dimensional rotation matrix.
function normalize(row: readonly number[], epsilon: number) {
  const mean = row.reduce((total, value) => total + value, 0) / row.length;
  const variance = row.reduce((total, value) => total + (value - mean) ** 2, 0) / row.length;
  return row.map(value => (value - mean) / Math.sqrt(variance + epsilon));
}

function spatialPosition(pixel: number, width: number) {
  return Array.from({length: width}, (_, channel) => {
    const coordinate = channel < width / 2 ? Math.floor(pixel / 2) + 1 : (pixel % 2) + 1;
    const frequency = channel % (width / 2);
    const phase =
      (2 * Math.PI * coordinate) / (2 + 1e-6) / 10000 ** (Math.floor(frequency / 2) / (width / 4));
    return frequency % 2 ? Math.cos(phase) : Math.sin(phase);
  });
}

function rotate([first, second]: readonly number[], angle: number) {
  return [
    Math.cos(angle) * first - Math.sin(angle) * second,
    Math.sin(angle) * first + Math.cos(angle) * second
  ];
}

type ReferenceMemory = {spatial: number[][]; pointer: readonly number[]};

type ReferenceOptions = {
  totalVideoFrames?: number;
  clicked?: boolean;
  pointerToken?: number;
  objectScore?: number;
  memoryDepth?: number;
  skipSelfAttention?: boolean;
  skipFeedForward?: boolean;
};

export function pointerAgeSineReference(age: number, totalVideoFrames: number) {
  const pointerHorizon = totalVideoFrames === 0 ? 16 : Math.min(totalVideoFrames, 16);
  return Math.sin(age / Math.max(pointerHorizon - 1, 1));
}

function weightedMean(weights: number[], values: number[]) {
  return (
    values.reduce((total, value, index) => total + value * weights[index], 0) /
    weights.reduce((total, weight) => total + weight, 0)
  );
}

function condition(
  vision: number[][],
  history: readonly ReferenceMemory[],
  options: ReferenceOptions
) {
  const keys = history
    .flatMap(({spatial}, slot) =>
      spatial.map(([first, second], pixel) => {
        const position = spatialPosition(pixel, 4);
        const temporal = slot === 0 ? 0.6 : -0.4;
        return {
          key: rotate([first + position[0] + temporal, second + position[1]], pixel % 2),
          value: [first, second]
        };
      })
    )
    .concat(
      history.flatMap(({pointer}, slot) => {
        const age = history.length - slot;
        return Array.from({length: 4}, (_, token) => {
          const [first, second] = pointer.slice(token * 4, token * 4 + 2);
          return {
            key: [first + pointerAgeSineReference(age, options.totalVideoFrames ?? 0), second],
            value: [first, second]
          };
        });
      })
    );
  let current = vision.map((row, pixel) => {
    const position = spatialPosition(pixel, 16);
    return row.map((value, channel) => value + 0.1 * position[channel]);
  });
  for (let layer = 0; layer < (options.memoryDepth ?? VIDEO_TEST_MEMORY_DEPTH); layer++) {
    // Zero Q and K make self-attention the arithmetic mean of normalized first channels.
    const self =
      current.reduce((total, row) => total + normalize(row, 1e-5)[0], 0) / current.length;
    const [firstScale, secondScale] = CROSS_SCALES[layer];
    current = current.map((row, pixel) => {
      const result = [...row];
      if (!options.skipSelfAttention) result[0] += self * SELF_SCALES[layer];
      const query = rotate([normalize(result, 1e-5)[0], 0.25], pixel % 2);
      const weights = keys.map(({key}) => Math.exp((query[0] * key[0] + query[1] * key[1]) / 4));
      result[0] += weightedMean(
        weights,
        keys.map(({value}) => firstScale * value[0] + secondScale * value[1])
      );
      if (!options.skipFeedForward)
        result[0] += Math.max(normalize(result, 1e-5)[1], 0) * MLP_SCALES[layer];
      return result;
    });
  }
  return current.map(row => normalize(row, 1e-5));
}

function firstChannel(value: number, width: number, epsilon: number) {
  return normalize([value, ...Array(width - 1).fill(0)], epsilon)[0];
}

export function videoFrameReference(
  embedding: Float32Array,
  history: readonly ReferenceMemory[],
  grid: {width: number; height: number},
  options: ReferenceOptions = {}
) {
  const {objectScore = 2, pointerToken = 2, clicked = false} = options;
  const vision = Array.from({length: 4}, (_, pixel) => [
    ...embedding.slice(pixel * 16, (pixel + 1) * 16)
  ]);
  const conditioned = history.length
    ? condition(vision, history, options)
    : vision.map(row => [row[0] + NO_MEMORY, ...row.slice(1)]);
  const keys = conditioned.map(row => normalize(row, 1e-5)[0]);
  const coarseLogits = keys.map(value =>
    objectScore <= 0 ? -1024 : geluReference(geluReference(normalize([value, 1, 0, 0], 1e-6)[0]))
  );
  const lowLogits = Array.from({length: 64}, (_, index) => {
    const column = index % 8;
    const row = Math.floor(index / 8);
    return coarseLogits[Math.floor(row / 4) * 2 + Math.floor(column / 4)];
  });
  const canvas = resizeLogits(lowLogits, 8, {width: 32, height: 32});
  const spatial = vision.map((row, pixel) => {
    const canvasIndex = Math.floor(pixel / 2) * 16 * 32 + (pixel % 2) * 16;
    const logit = canvas[canvasIndex];
    let mask = clicked ? (logit > 0 ? 10 : -10) : 20 / (1 + Math.exp(-logit)) - 10;
    for (const channels of [4, 16, 64, 256]) {
      mask = geluReference(firstChannel(mask, channels, 1e-6));
    }
    return objectScore > 0 ? [row[0], mask, 0, 0] : [row[0] + 2, mask + 3, 0, 0];
  });
  // The last two-way decoder attention sees one active channel in its four-wide head.
  const response = weightedMean(
    keys.map(key => Math.exp((TOKEN_QUERIES[pointerToken] * key) / 2)),
    keys
  );
  const firstPointer =
    4 + normalize([response, 2, ...Array(14).fill(0)], 1e-5)[0] + POINTER_BIAS[0];
  const pointer =
    objectScore > 0 ? [firstPointer, ...POINTER_BIAS.slice(1)] : [4, ...Array(15).fill(0)];
  return {
    lowLogits,
    gridLogits: resizeLogits(lowLogits, 8, grid),
    iou: 1 / (1 + Math.exp(-2)),
    objectScore,
    memory: {spatial, pointer},
    packed: [...spatial.flat(), ...pointer]
  };
}
