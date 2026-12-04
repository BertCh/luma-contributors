// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {RASTER_FINITE_WGSL} from '../remote-sensing/raster-kernel-utils';
import {normalizeMobileSAM} from '../segment-anything/mobile-sam-kernels';
import {mobileSAMPort, type MobileSAMTensor} from '../segment-anything/mobile-sam-program';
import {applySAM2Gelu, convolveSAM2Image, findSAM2InvalidWords} from './sam2-kernels';
import {
  SAM2_EMBEDDING_STRIDE,
  SAM2_MASK_COUNT,
  type SAM2Grid,
  type SAM2ModelShape
} from './sam2-parameters';
import type {SAM2Program} from './sam2-program';

export const SAM2_OBJECT_TOKEN = 0;
export const SAM2_IOU_TOKEN = 1;
export const SAM2_FIRST_MASK_TOKEN = 2;
const FIRST_PROMPT_TOKEN = SAM2_FIRST_MASK_TOKEN + SAM2_MASK_COUNT;

export type SAM2PromptShape = {
  pointCount: number;
  hasBox: boolean;
  hasMask: boolean;
};

function registerMaskPromptWeights(program: SAM2Program, channels: number, hidden: number) {
  const prefix = 'sam_prompt_encoder.mask_downscaling';
  // Register all five trained affine layers on both routes so weights can be reused when
  // successive submissions add or remove a dense mask.
  program.weight(`${prefix}.0.weight`, [hidden / 4, 1, 2, 2], 'transpose');
  program.weight(`${prefix}.0.bias`, [hidden / 4]);
  program.weight(`${prefix}.1.weight`, [hidden / 4]);
  program.weight(`${prefix}.1.bias`, [hidden / 4]);
  program.weight(`${prefix}.3.weight`, [hidden, hidden / 4, 2, 2], 'transpose');
  program.weight(`${prefix}.3.bias`, [hidden]);
  program.weight(`${prefix}.4.weight`, [hidden]);
  program.weight(`${prefix}.4.bias`, [hidden]);
  program.weight(`${prefix}.6.weight`, [channels, hidden, 1, 1], 'transpose');
  program.weight(`${prefix}.6.bias`, [channels]);
  return prefix;
}

function planMaskPrompt(
  program: SAM2Program,
  model: SAM2ModelShape,
  side: number,
  prefix: string,
  maskInput?: MobileSAMTensor
) {
  const maskSide = side * 4;
  const data = maskInput ?? mobileSAMPort('maskPrompt', maskSide ** 2, 'float32');
  const invalid = findSAM2InvalidWords(program, 'mask-prompt', data);
  const first = convolveSAM2Image(
    program,
    `${prefix}.0`,
    {data, side: maskSide, channels: 1},
    model.maskInputChannels / 4,
    2,
    2
  );
  const firstNorm = normalizeMobileSAM(program, `${prefix}.1`, first.data, first.channels, 1e-6);
  applySAM2Gelu(program, `${prefix}.2`, firstNorm);
  const second = convolveSAM2Image(
    program,
    `${prefix}.3`,
    {...first, data: firstNorm},
    model.maskInputChannels,
    2,
    2
  );
  const secondNorm = normalizeMobileSAM(program, `${prefix}.4`, second.data, second.channels, 1e-6);
  applySAM2Gelu(program, `${prefix}.5`, secondNorm);
  const third = convolveSAM2Image(
    program,
    `${prefix}.6`,
    {...second, data: secondNorm},
    model.channels,
    1
  );
  return {dense: third.data, invalid};
}

export function planSAM2Prompts(
  program: SAM2Program,
  model: SAM2ModelShape,
  grid: SAM2Grid,
  options: SAM2PromptShape,
  videoImage?: MobileSAMTensor,
  maskInput?: MobileSAMTensor
) {
  const {pointCount, hasBox, hasMask} = options;
  const {channels, imageSize} = model;
  const side = imageSize / SAM2_EMBEDDING_STRIDE;
  const image = videoImage ?? mobileSAMPort('features.embedding', side ** 2 * channels, 'float32');
  const pointTokens = pointCount + (hasBox ? 2 : 0);
  // Meta's image predictor prepends box corners as point labels 2 and 3. Passing points
  // with boxes=None to PromptEncoder then appends one not-a-point token. Propagation
  // supplies an absent point and the extra padding token that the predictor appends to it.
  const sparseTokenCount = pointTokens ? pointTokens + 1 : videoImage ? 2 : 0;
  const tokenCount = FIRST_PROMPT_TOKEN + sparseTokenCount;
  const positionalPrefix = 'sam_prompt_encoder';
  const gaussian = program.weight(
    `${positionalPrefix}.pe_layer.positional_encoding_gaussian_matrix`,
    [2, channels / 2]
  );
  const pointWeights = Array.from({length: 4}, (_, label) =>
    program.weight(`${positionalPrefix}.point_embeddings.${label}.weight`, [1, channels])
  );
  const absent = program.weight(`${positionalPrefix}.not_a_point_embed.weight`, [1, channels]);
  const emptyMask = program.weight(`${positionalPrefix}.no_mask_embed.weight`, [1, channels]);
  const maskPrefix = registerMaskPromptWeights(program, channels, model.maskInputChannels);
  const positional = program.weightTensor(gaussian);
  const dense =
    hasMask || maskInput ? planMaskPrompt(program, model, side, maskPrefix, maskInput) : undefined;
  const objectToken = program.weight('mask_decoder.obj_score_token.weight', [1, channels]);
  const iouToken = program.weight('mask_decoder.iou_token.weight', [1, channels]);
  const maskTokens = program.weight('mask_decoder.mask_tokens.weight', [SAM2_MASK_COUNT, channels]);
  const outputTokens = program.weightTensor(maskTokens);
  const points = mobileSAMPort('points.coordinates', 2 * pointCount, 'float32');
  const labels = mobileSAMPort('points.labels', pointCount, 'uint32');
  const box = mobileSAMPort('box', 4, 'float32');
  const inputComplete = mobileSAMPort('features.status.complete', 1, 'uint32');
  const inputs = {...(pointCount > 0 && {points, labels}), ...(hasBox && {box})};
  const invalidRows = program.allocate(
    'invalid-sparse-prompt-rows',
    Math.max(1, pointCount),
    'uint32'
  );
  program.kernel(
    invalidRows.name,
    {...inputs, inputComplete},
    {invalidRows},
    invalidRows.length,
    /* wgsl */ `
      var valid = true;
      ${
        pointCount
          ? `
        let point = vec2f(points[pointsOffset + index * 2u], points[pointsOffset + index * 2u + 1u]);
        valid = finite(point.x) && finite(point.y) && all(point >= vec2f(0.0)) &&
          all(point < vec2f(${grid.width}.0, ${grid.height}.0)) && labels[labelsOffset + index] <= 1u;
      `
          : ''
      }
      if (index == 0u) {
        valid = valid && inputComplete[inputCompleteOffset] == 1u;
        ${
          hasBox
            ? `
          let left = box[boxOffset];
          let top = box[boxOffset + 1u];
          let right = box[boxOffset + 2u];
          let bottom = box[boxOffset + 3u];
          valid = valid && finite(left) && finite(top) && finite(right) && finite(bottom) &&
            left >= 0.0 && top >= 0.0 && right > left && bottom > top &&
            right <= ${grid.width}.0 && bottom <= ${grid.height}.0;
        `
            : ''
        }
      }
      invalidRows[invalidRowsOffset + index] = u32(!valid);
    `,
    {declarations: RASTER_FINITE_WGSL}
  );
  const invalid = program.reduce('invalid-sparse-prompts-or-features-status', invalidRows);
  const fourier = /* wgsl */ `
    fn fourierPosition(position: vec2f, channel: u32) -> f32 {
      let frequency = positionalOffset + ${gaussian.offset}u + channel % ${channels / 2}u;
      let phase = 6.283185307179586 * dot(2.0 * position - vec2f(1.0),
        vec2f(positional[frequency], positional[frequency + ${channels / 2}u]));
      return select(sin(phase), cos(phase), channel >= ${channels / 2}u);
    }
  `;
  const tokens = program.allocate('decoder-tokens', tokenCount * channels, 'float32');
  program.kernel(
    tokens.name,
    {positional, outputTokens, invalid, ...inputs},
    {tokens},
    tokens.length,
    /* wgsl */ `
    let channel = index % ${channels}u;
    let row = index / ${channels}u;
    var value = positional[positionalOffset + ${absent.offset}u + channel];
    if (row == ${SAM2_OBJECT_TOKEN}u) {
      value = outputTokens[outputTokensOffset + ${objectToken.offset}u + channel];
    } else if (row == ${SAM2_IOU_TOKEN}u) {
      value = outputTokens[outputTokensOffset + ${iouToken.offset}u + channel];
    } else if (row < ${FIRST_PROMPT_TOKEN}u) {
      value = outputTokens[outputTokensOffset + ${maskTokens.offset}u + (row - ${SAM2_FIRST_MASK_TOKEN}u) * ${channels}u + channel];
    } else if (invalid[invalidOffset] == 0u) {
      let prompt = row - ${FIRST_PROMPT_TOKEN}u;
      var coordinate = vec2f(0.0);
      var weight = ${absent.offset}u;
      ${
        hasBox
          ? `
        if (prompt < 2u) {
          let corner = boxOffset + prompt * 2u;
          coordinate = vec2f(box[corner], box[corner + 1u]);
          weight = select(${pointWeights[2].offset}u, ${pointWeights[3].offset}u, prompt == 1u);
        }
      `
          : ''
      }
      ${
        pointCount
          ? `
        if (${hasBox ? 'prompt >= 2u && ' : ''}prompt < ${pointTokens}u) {
          let pointIndex = prompt - ${hasBox ? 2 : 0}u;
          let first = pointsOffset + pointIndex * 2u;
          coordinate = vec2f(points[first], points[first + 1u]);
          weight = select(${pointWeights[0].offset}u, ${pointWeights[1].offset}u, labels[labelsOffset + pointIndex] == 1u);
        }
      `
          : ''
      }
      if (prompt < ${pointTokens}u) {
        let normalized = coordinate / vec2f(${grid.width}.0, ${grid.height}.0) + vec2f(0.5 / ${imageSize}.0);
        value = positional[positionalOffset + weight + channel] + fourierPosition(normalized, channel);
      }
    }
    tokens[tokensOffset + index] = value;
  `,
    {declarations: fourier}
  );

  const addPosition = (name: string, source: MobileSAMTensor) => {
    const destination = program.allocate(name, source.length, 'float32');
    program.kernel(
      name,
      {source, positional},
      {destination},
      destination.length,
      /* wgsl */ `
      let pixel = index / ${channels}u;
      let center = vec2f(f32(pixel % ${side}u), f32(pixel / ${side}u)) + vec2f(0.5);
      destination[destinationOffset + index] = source[sourceOffset + index] +
        fourierPosition(center / ${side}.0, index % ${channels}u);
    `,
      {declarations: fourier}
    );
    return destination;
  };

  const keys = program.allocate('decoder-initial-image', image.length, 'float32');
  program.kernel(
    keys.name,
    {image, ...(dense ? {dense: dense.dense} : {positional})},
    {keys},
    keys.length,
    /* wgsl */ `
    keys[keysOffset + index] = image[imageOffset + index] +
      ${
        dense
          ? 'dense[denseOffset + index]'
          : `positional[positionalOffset + ${emptyMask.offset}u + index % ${channels}u]`
      };
  `
  );
  return {tokens, keys, addPosition, invalid, invalidMask: dense?.invalid};
}
