// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {RASTER_FINITE_WGSL} from '../remote-sensing/raster-kernel-utils';
import {
  attendMobileSAM,
  convolveMobileSAM,
  normalizeMobileSAM,
  projectMobileSAM,
  type MobileSAMImage
} from './mobile-sam-kernels';
import type {MobileSAMConfiguration, MobileSAMGrid} from './mobile-sam-parameters';
import {mobileSAMPort, MobileSAMProgram} from './mobile-sam-program';
import {planMobileSAMPreprocessing} from './mobile-sam-preprocessing';

export function planMobileSAMEncoder(
  model: MobileSAMConfiguration,
  grid: MobileSAMGrid,
  masks: readonly boolean[]
) {
  const program = new MobileSAMProgram();
  const {imageSize} = grid;
  const {preprocessed, invalid} = planMobileSAMPreprocessing(program, grid, masks);

  let image: MobileSAMImage = {data: preprocessed, side: imageSize, channels: 3};
  const firstChannels = model.stages[0].channels;
  image = convolveMobileSAM(program, 'image_encoder.patch_embed.seq.0', image, firstChannels / 2, {
    kernel: 3,
    stride: 2,
    direct: true,
    batchNorm: true,
    activation: 'gelu'
  });
  image = convolveMobileSAM(program, 'image_encoder.patch_embed.seq.2', image, firstChannels, {
    kernel: 3,
    stride: 2,
    direct: true,
    batchNorm: true
  });

  for (const [stageIndex, stage] of model.stages.entries()) {
    const prefix = `image_encoder.layers.${stageIndex}`;
    for (let layer = 0; layer < stage.depth; layer++) {
      const name = `${prefix}.blocks.${layer}`;
      if (stageIndex === 0) {
        const shortcut = image.data;
        image = convolveMobileSAM(program, `${name}.conv1`, image, stage.channels * 4, {
          kernel: 1,
          stride: 1,
          batchNorm: true,
          activation: 'gelu'
        });
        image = convolveMobileSAM(program, `${name}.conv2`, image, stage.channels * 4, {
          kernel: 3,
          stride: 1,
          depthwise: true,
          batchNorm: true,
          activation: 'gelu'
        });
        image = convolveMobileSAM(program, `${name}.conv3`, image, stage.channels, {
          kernel: 1,
          stride: 1,
          batchNorm: true,
          activation: 'gelu',
          residual: shortcut
        });
      } else {
        image = tinyViTBlock(program, name, image, stage.heads, stage.window);
      }
    }
    const next = model.stages[stageIndex + 1];
    if (next) {
      image = convolveMobileSAM(program, `${prefix}.downsample.conv1`, image, next.channels, {
        kernel: 1,
        stride: 1,
        batchNorm: true,
        activation: 'gelu'
      });
      image = convolveMobileSAM(program, `${prefix}.downsample.conv2`, image, next.channels, {
        kernel: 3,
        stride: stageIndex === 2 ? 1 : 2,
        batchNorm: true,
        depthwise: true,
        activation: 'gelu'
      });
      image = convolveMobileSAM(program, `${prefix}.downsample.conv3`, image, next.channels, {
        kernel: 1,
        stride: 1,
        batchNorm: true
      });
    }
  }
  const embeddingWidth = model.embeddingChannels;
  const project = convolveMobileSAM(program, 'image_encoder.neck.0', image, embeddingWidth, {
    kernel: 1,
    stride: 1
  });
  const normalized = normalizeMobileSAM(
    program,
    'image_encoder.neck.1',
    project.data,
    embeddingWidth,
    0.000001
  );
  const spatial = convolveMobileSAM(
    program,
    'image_encoder.neck.2',
    {...project, data: normalized},
    embeddingWidth,
    {kernel: 3, stride: 1}
  );
  const encoded = normalizeMobileSAM(
    program,
    'image_encoder.neck.3',
    spatial.data,
    embeddingWidth,
    0.000001
  );
  const embedding = mobileSAMPort('output.embedding', encoded.length, 'float32');
  const complete = mobileSAMPort('output.status.complete', 1, 'uint32');
  const invalidEncoding = program.allocate('invalid-encoder-values', encoded.length, 'uint32');
  program.kernel(
    'check-encoding',
    {encoded},
    {invalidEncoding},
    encoded.length,
    /* wgsl */ `
    invalidEncoding[invalidEncodingOffset + index] = select(1u, 0u, finite(encoded[encodedOffset + index]));
  `,
    {declarations: RASTER_FINITE_WGSL}
  );
  const badEncoding = program.reduce('invalid-encoding', invalidEncoding);
  program.kernel(
    'publish-encoding',
    {encoded, invalid, badEncoding},
    {embedding, complete},
    encoded.length,
    /* wgsl */ `
    let valid = invalid[invalidOffset] == 0u && badEncoding[badEncodingOffset] == 0u;
    embedding[embeddingOffset + index] = select(missing(), encoded[encodedOffset + index], valid);
    if (index == 0u) { complete[completeOffset] = u32(valid); }
  `,
    {declarations: RASTER_FINITE_WGSL}
  );
  return program;
}

export function tinyViTBlock(
  program: MobileSAMProgram,
  name: string,
  image: MobileSAMImage,
  heads: number,
  window: number
) {
  const {side, channels} = image;
  const windowsPerSide = Math.ceil(side / window);
  const windows = windowsPerSide ** 2;
  const rowsPerWindow = window ** 2;
  const rows = windows * rowsPerWindow;
  const windowed = program.allocate(`${name}-windows`, rows * channels, 'float32');
  program.kernel(
    windowed.name,
    {source: image.data},
    {destination: windowed},
    windowed.length,
    /* wgsl */ `
    let channel = index % ${channels}u;
    let row = index / ${channels}u;
    let windowIndex = row / ${rowsPerWindow}u;
    let localRow = row % ${rowsPerWindow}u;
    let column = windowIndex % ${windowsPerSide}u * ${window}u + localRow % ${window}u;
    let line = windowIndex / ${windowsPerSide}u * ${window}u + localRow / ${window}u;
    var value = 0.0;
    if (column < ${side}u && line < ${side}u) {
      value = source[sourceOffset + (line * ${side}u + column) * ${channels}u + channel];
    }
    destination[destinationOffset + index] = value;
  `
  );
  const normal = normalizeMobileSAM(program, `${name}.attn.norm`, windowed, channels);
  const projected = projectMobileSAM(
    program,
    `${name}.attn.qkv`,
    normal,
    rows,
    channels,
    channels * 3
  );
  const bias = program.weight(`${name}.attn.attention_biases`, [heads, rowsPerWindow]);
  const attention = attendMobileSAM(
    program,
    `${name}.attn`,
    projected,
    projected,
    projected,
    rowsPerWindow,
    rowsPerWindow,
    channels,
    heads,
    {side: window, count: windows, bias}
  );
  const output = projectMobileSAM(
    program,
    `${name}.attn.proj`,
    attention,
    rows,
    channels,
    channels
  );
  const cropped = program.allocate(`${name}-join-windows`, image.data.length, 'float32');
  program.kernel(
    cropped.name,
    {source: output, shortcut: image.data},
    {destination: cropped},
    cropped.length,
    /* wgsl */ `
    let channel = index % ${channels}u;
    let row = index / ${channels}u;
    let column = row % ${side}u;
    let line = row / ${side}u;
    let windowIndex = line / ${window}u * ${windowsPerSide}u + column / ${window}u;
    let localRow = line % ${window}u * ${window}u + column % ${window}u;
    let sourceRow = windowIndex * ${rowsPerWindow}u + localRow;
    destination[destinationOffset + index] = source[sourceOffset + sourceRow * ${channels}u + channel] + shortcut[shortcutOffset + index];
  `
  );
  const local = convolveMobileSAM(
    program,
    `${name}.local_conv`,
    {...image, data: cropped},
    channels,
    {kernel: 3, stride: 1, batchNorm: true, depthwise: true}
  );
  const feedForwardInput = normalizeMobileSAM(program, `${name}.mlp.norm`, local.data, channels);
  const hidden = projectMobileSAM(
    program,
    `${name}.mlp.fc1`,
    feedForwardInput,
    side ** 2,
    channels,
    channels * 4,
    'gelu'
  );
  const result = projectMobileSAM(
    program,
    `${name}.mlp.fc2`,
    hidden,
    side ** 2,
    channels * 4,
    channels
  );
  return {...image, data: program.add(`${name}-mlp-residual`, result, local.data)};
}
