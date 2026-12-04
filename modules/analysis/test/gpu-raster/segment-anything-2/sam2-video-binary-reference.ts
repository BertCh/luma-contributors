// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {geluReference, normalizeFirstChannel, resizeLogits} from './sam2-reference';
import {getVideoTestWeights, VIDEO_TEST_WIDTH} from './sam2-video-reference';

export const BINARY_TEST_SIDE = 32;
export const BINARY_TEST_GRID = {width: 8, height: 8};
export const BINARY_DECODER_OBJECT_SCORE = 'mask_decoder.pred_obj_score_head.layers.2.bias';

export function createBinaryTestMask(kind: 'empty' | 'full' | 'isolated' | 'asymmetric') {
  const mask = new Uint32Array(BINARY_TEST_SIDE ** 2);
  if (kind === 'full') mask.fill(1);
  if (kind === 'isolated') mask[BINARY_TEST_SIDE + 1] = 1;
  if (kind === 'asymmetric') {
    for (const [column, row] of [
      [1, 3],
      [2, 1],
      [16, 0],
      [18, 1],
      [26, 19]
    ]) {
      mask[row * BINARY_TEST_SIDE + column] = 1;
    }
    // The lower-right patch survives the native filter. The hole keeps the learned tap
    // pattern [1, 1; 0, 0], which changes under a row/column transpose.
    for (let row = 12; row <= 20; row++) {
      mask.fill(1, row * BINARY_TEST_SIDE + 12, row * BINARY_TEST_SIDE + 21);
    }
    mask[17 * BINARY_TEST_SIDE + 18] = 0;
  }
  return mask;
}

export function getBinaryTestWeights(
  stage: 'initialize' | 'track'
): Record<string, readonly number[]> {
  const weights = getVideoTestWeights(stage === 'initialize');
  if (stage === 'initialize') {
    delete weights['no_mem_embed'];
    // Map tap (column 2, row 1) of each 4 × 4 block to the signed range.
    weights['mask_downsample.weight'] = [0, 0, 0, 0, 0, 0, 2];
    weights['mask_downsample.bias'] = [-1];
  }
  return {
    ...weights,
    'sam_prompt_encoder.mask_downscaling.0.weight': [1],
    'sam_prompt_encoder.mask_downscaling.1.weight': [1],
    'sam_prompt_encoder.mask_downscaling.3.weight': [1],
    'sam_prompt_encoder.mask_downscaling.4.weight': [1],
    'sam_prompt_encoder.mask_downscaling.6.weight': [1],
    // Token zero produces uniform attention. The ordinary winner, token two, still has query -2.
    'mask_decoder.mask_tokens.weight': [...Array<number>(32).fill(0), -2]
  };
}

export function binaryMaskFrameReference(
  mask: Uint32Array,
  embedding: Float32Array,
  decoderObjectScore = 2
) {
  const present = mask.some(value => value === 1);
  const canvas = Array.from(mask, value => (value ? 10 : -10));
  const nativeSide = BINARY_TEST_SIDE / 4;
  // Convolve every row and then every column with a widened triangle centered between pixels.
  const downsample = (values: number[], destination: number) => {
    const center = 4 * destination + 1.5;
    let mass = 0;
    let result = 0;
    for (const [index, value] of values.entries()) {
      const weight = Math.max(0, 4 - Math.abs(index - center));
      mass += weight;
      result += weight * value;
    }
    return result / mass;
  };
  const horizontal = Array.from({length: BINARY_TEST_SIDE}, (_, row) =>
    Array.from({length: nativeSide}, (_, column) =>
      downsample(canvas.slice(row * BINARY_TEST_SIDE, (row + 1) * BINARY_TEST_SIDE), column)
    )
  );
  const lowLogits = Array.from({length: nativeSide ** 2}, (_, index) => {
    const column = horizontal.map(row => row[index % nativeSide]);
    return downsample(column, Math.floor(index / nativeSide));
  });
  const modelGrid = {width: BINARY_TEST_SIDE, height: BINARY_TEST_SIDE};
  const reconstructedLogits = resizeLogits(lowLogits, nativeSide, modelGrid);
  const memoryCanvas = reconstructedLogits.map(logit => (logit > 0 ? 10 : -10));

  const origins = [0, 16, 16 * BINARY_TEST_SIDE, 16 * BINARY_TEST_SIDE + 16];
  const spatial = origins.map((origin, pixel) => {
    // The four memory convolutions read their center taps at stride two each.
    let maskChannel = memoryCanvas[origin];
    for (const channels of [4, 16, 64, 256]) {
      maskChannel = geluReference(normalizeFirstChannel(maskChannel, channels, 1e-6));
    }
    const imageChannel = embedding[pixel * VIDEO_TEST_WIDTH];
    return present ? [imageChannel, maskChannel, 0, 0] : [imageChannel + 2, maskChannel + 3, 0, 0];
  });

  // Both prompt convolutions take the first tap. The final attention averages the first
  // image-key channel because the first mask token's query is zero in this fixture.
  const keys = origins.map((origin, pixel) => {
    const input = 2 * mask[origin + BINARY_TEST_SIDE + 2] - 1;
    const first = geluReference(normalizeFirstChannel(input, 2, 1e-6));
    const dense = geluReference(normalizeFirstChannel(first, 8, 1e-6));
    const row = [...embedding.slice(pixel * VIDEO_TEST_WIDTH, (pixel + 1) * VIDEO_TEST_WIDTH)];
    row[0] += dense;
    return normalizeFirst(row);
  });
  const response = keys.reduce((total, value) => total + value, 0) / keys.length;
  const pointer =
    present && decoderObjectScore > 0
      ? [
          4.25 + normalizeFirst([response, 2, ...Array<number>(14).fill(0)]),
          -0.5,
          0,
          0,
          0.75,
          0.5,
          0,
          0,
          -0.25,
          0.5,
          0,
          0,
          1,
          -0.75,
          0,
          0
        ]
      : [4, ...Array<number>(15).fill(0)];
  return {
    lowLogits,
    gridLogits: resizeLogits(lowLogits, nativeSide, BINARY_TEST_GRID),
    objectScore: present ? 10 : -10,
    iou: 1,
    reconstructedLogits,
    memoryCanvas,
    memory: {spatial, pointer},
    packed: [...spatial.flat(), ...pointer]
  };
}

function normalizeFirst(row: readonly number[]) {
  const mean = row.reduce((total, value) => total + value, 0) / row.length;
  const variance = row.reduce((total, value) => total + (value - mean) ** 2, 0) / row.length;
  return (row[0] - mean) / Math.sqrt(variance + 1e-5);
}
