// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {DEPTH_BICUBIC_WGSL} from '../monocular-depth/monocular-depth-kernels';
import {RASTER_FINITE_WGSL} from '../remote-sensing/raster-kernel-utils';
import {normalizeMobileSAM, projectMobileSAM} from '../segment-anything/mobile-sam-kernels';
import {mobileSAMPort} from '../segment-anything/mobile-sam-program';
import {convolveEfficientTAM, EFFICIENT_TAM_RESIZE_WGSL} from './efficienttam-kernels';
import {EFFICIENT_TAM_PATCH_SIZE, type EfficientTAMConfiguration} from './efficienttam-parameters';
import type {EfficientTAMProgram} from './efficienttam-program';

const IMAGE_CHANNEL_NAMES = ['red', 'green', 'blue'] as const;
// The checkpoint absolute position tensor has a leading class token and a 14 × 14 image grid.
const POSITION_SIDE = 14;

export function planEfficientTAMEncoder(
  program: EfficientTAMProgram,
  model: EfficientTAMConfiguration,
  grid: {width: number; height: number},
  masks: readonly boolean[]
) {
  const {width, height} = grid;
  const {imageSize, encoderChannels, encoderHeads, embeddingChannels} = model;
  const area = width * height;
  const inputs = Object.fromEntries(
    IMAGE_CHANNEL_NAMES.map(name => [name, mobileSAMPort(name, area, 'float32')])
  );
  const validity = Object.fromEntries(
    IMAGE_CHANNEL_NAMES.filter((_, channel) => masks[channel]).map(name => [
      `${name}Validity`,
      mobileSAMPort(`${name}Validity`, area, 'uint32')
    ])
  );
  const badPixels = program.allocate('invalid-image-pixels', area, 'uint32');
  program.kernel(
    badPixels.name,
    {...inputs, ...validity},
    {badPixels},
    area,
    /* wgsl */ `
    let valid = ${IMAGE_CHANNEL_NAMES.map(
      (name, channel) => `
      readRGB(${name}[${name}Offset + index])
      ${masks[channel] ? `&& ${name}Validity[${name}ValidityOffset + index] != 0u` : ''}`
    ).join(' && ')};
    badPixels[badPixelsOffset + index] = select(1u, 0u, valid);
  `,
    {
      declarations: `
    ${RASTER_FINITE_WGSL}
    fn readRGB(value: f32) -> bool { return finite(value) && value >= 0.0 && value <= 1.0; }
  `
    }
  );
  const invalid = program.reduce('invalid-image', badPixels);
  const normalized = program.allocate('normalized-rgb', imageSize ** 2 * 3, 'float32');
  program.kernel(
    normalized.name,
    {...inputs, invalid},
    {normalized},
    normalized.length,
    /* wgsl */ `
    normalized[normalizedOffset + index] = 0.0;
    if (invalid[invalidOffset] != 0u) { return; }
    let pixel = index / 3u;
    let channel = index % 3u;
    let size = vec2u(${width}u, ${height}u);
    let coordinate = resizeCoordinate(vec2u(pixel % ${imageSize}u, pixel / ${imageSize}u), size,
      vec2u(${imageSize}u));
    let corners = bilinearCornerIndices(coordinate, size);
    let values = vec4f(rgbAt(channel, corners.x), rgbAt(channel, corners.y),
      rgbAt(channel, corners.z), rgbAt(channel, corners.w));
    let mean = vec3f(0.485, 0.456, 0.406);
    let deviation = vec3f(0.229, 0.224, 0.225);
    normalized[normalizedOffset + index] =
      (interpolateBilinear(values, fract(coordinate)) - mean[channel]) / deviation[channel];
  `,
    {
      declarations: `
    ${EFFICIENT_TAM_RESIZE_WGSL}
    fn rgbAt(channel: u32, pixel: u32) -> f32 {
      if (channel == 0u) { return red[redOffset + pixel]; }
      if (channel == 1u) { return green[greenOffset + pixel]; }
      return blue[blueOffset + pixel];
    }
  `
    }
  );

  const trunk = 'image_encoder.trunk';
  const patches = convolveEfficientTAM(
    program,
    `${trunk}.patch_embed.proj`,
    {data: normalized, side: imageSize, channels: 3},
    encoderChannels,
    EFFICIENT_TAM_PATCH_SIZE,
    EFFICIENT_TAM_PATCH_SIZE
  );
  const {side} = patches;
  const rows = side ** 2;
  const position = program.weight(`${trunk}.pos_embed`, [
    1,
    1 + POSITION_SIDE ** 2,
    encoderChannels
  ]);
  program.kernel(
    'add-learned-image-position',
    {source: program.weightTensor(position)},
    {embedding: patches.data},
    patches.data.length,
    /* wgsl */ `
    let row = index / ${encoderChannels}u;
    let channel = index % ${encoderChannels}u;
    let pixel = vec2f(f32(row % ${side}u), f32(row / ${side}u));
    let coordinate = (pixel + vec2f(0.5)) * ${POSITION_SIDE}.0 / ${side}.0 - vec2f(0.5);
    embedding[embeddingOffset + index] += sampleBicubic(coordinate, vec2u(${POSITION_SIDE}u),
      ${encoderChannels}u, channel, sourceOffset + ${position.offset + encoderChannels}u);
  `,
    {declarations: DEPTH_BICUBIC_WGSL}
  );

  let embedding = patches.data;
  const headWidth = encoderChannels / encoderHeads;
  for (let layer = 0; layer < model.encoderDepth; layer++) {
    const name = `${trunk}.blocks.${layer}`;
    const windowSide = model.windowLayers.includes(layer) ? model.windowSize : side;
    const windowsPerSide = Math.ceil(side / windowSide);
    const windowCount = windowsPerSide ** 2;
    const windowRows = windowSide ** 2;
    const windowLength = windowCount * windowRows * encoderChannels;
    const normalizedInput = normalizeMobileSAM(
      program,
      `${name}.norm1`,
      embedding,
      encoderChannels,
      1e-6
    );
    const windowed = program.allocate(`${name}-window-input`, windowLength, 'float32');
    program.kernel(
      windowed.name,
      {source: normalizedInput},
      {windowed},
      windowLength,
      /* wgsl */ `
      let row = index / ${encoderChannels}u;
      let window = row / ${windowRows}u;
      let cell = row % ${windowRows}u;
      let column = window % ${windowsPerSide}u * ${windowSide}u + cell % ${windowSide}u;
      let line = window / ${windowsPerSide}u * ${windowSide}u + cell / ${windowSide}u;
      var result = 0.0;
      if (column < ${side}u && line < ${side}u) {
        result = source[sourceOffset + (line * ${side}u + column) * ${encoderChannels}u + index % ${encoderChannels}u];
      }
      windowed[windowedOffset + index] = result;
    `
    );
    const packed = projectMobileSAM(
      program,
      `${name}.attn.qkv`,
      windowed,
      windowCount * windowRows,
      encoderChannels,
      3 * encoderChannels
    );
    const query = program.allocate(`${name}-query`, windowLength, 'float32');
    const key = program.allocate(`${name}-key`, windowLength, 'float32');
    const value = program.allocate(`${name}-value`, windowLength, 'float32');
    program.kernel(
      `${name}-head-major`,
      {packed},
      {query, key, value},
      windowLength,
      /* wgsl */ `
      let headRow = index / ${headWidth}u;
      let window = headRow / ${windowRows * encoderHeads}u;
      let head = headRow / ${windowRows}u % ${encoderHeads}u;
      let row = window * ${windowRows}u + headRow % ${windowRows}u;
      let first = packedOffset + row * ${3 * encoderChannels}u + head * ${headWidth}u + index % ${headWidth}u;
      query[queryOffset + index] = packed[first];
      key[keyOffset + index] = packed[first + ${encoderChannels}u];
      value[valueOffset + index] = packed[first + ${2 * encoderChannels}u];
    `
    );
    // ViTDet pads with zero tokens before QKV projection; padding participates in attention.
    const attended = program.attend(
      `${name}-attention`,
      query,
      key,
      value,
      windowRows,
      windowRows,
      headWidth,
      windowCount,
      encoderHeads
    );
    const unwindowed = program.allocate(`${name}-image-order`, rows * encoderChannels, 'float32');
    program.kernel(
      unwindowed.name,
      {source: attended},
      {unwindowed},
      unwindowed.length,
      /* wgsl */ `
      let row = index / ${encoderChannels}u;
      let channel = index % ${encoderChannels}u;
      let column = row % ${side}u;
      let line = row / ${side}u;
      let window = line / ${windowSide}u * ${windowsPerSide}u + column / ${windowSide}u;
      let cell = line % ${windowSide}u * ${windowSide}u + column % ${windowSide}u;
      let head = channel / ${headWidth}u;
      let offset = ((window * ${encoderHeads}u + head) * ${windowRows}u + cell) * ${headWidth}u;
      unwindowed[unwindowedOffset + index] = source[sourceOffset + offset + channel % ${headWidth}u];
    `
    );
    const projected = projectMobileSAM(
      program,
      `${name}.attn.proj`,
      unwindowed,
      rows,
      encoderChannels,
      encoderChannels
    );
    const residual = program.add(`${name}-attention-residual`, embedding, projected);
    const beforeMLP = normalizeMobileSAM(program, `${name}.norm2`, residual, encoderChannels, 1e-6);
    const hidden = projectMobileSAM(
      program,
      `${name}.mlp.layers.0`,
      beforeMLP,
      rows,
      encoderChannels,
      4 * encoderChannels,
      'gelu'
    );
    const response = projectMobileSAM(
      program,
      `${name}.mlp.layers.1`,
      hidden,
      rows,
      4 * encoderChannels,
      encoderChannels
    );
    embedding = program.add(`${name}-mlp-residual`, residual, response);
  }

  const neck = 'image_encoder.neck.convs.0';
  const first = convolveEfficientTAM(
    program,
    `${neck}.conv_1x1`,
    {data: embedding, side, channels: encoderChannels},
    embeddingChannels,
    1,
    1,
    0,
    false
  );
  const norm = normalizeMobileSAM(program, `${neck}.norm_0`, first.data, embeddingChannels, 1e-6);
  const second = convolveEfficientTAM(
    program,
    `${neck}.conv_3x3`,
    {data: norm, side, channels: embeddingChannels},
    embeddingChannels,
    3,
    1,
    1,
    false
  );
  return {
    vision: normalizeMobileSAM(program, `${neck}.norm_1`, second.data, embeddingChannels, 1e-6),
    invalid
  };
}
