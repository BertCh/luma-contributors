// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  normalizeMobileSAM,
  projectMobileSAM,
  type MobileSAMImage
} from '../segment-anything/mobile-sam-kernels';
import type {MobileSAMTensor} from '../segment-anything/mobile-sam-program';
import {attendSAM2Global, planSAM2WindowAttention, poolSAM2Shortcut} from './sam2-hiera-attention';
import {
  combineSAM2Completion,
  convolveSAM2Image,
  findSAM2InvalidWeights,
  findSAM2InvalidWords,
  publishSAM2Completion,
  publishSAM2Tensor
} from './sam2-kernels';
import {SAM2_PATCH_STRIDE, type SAM2Grid, type SAM2ModelShape} from './sam2-parameters';
import {planSAM2ImagePreparation} from './sam2-preprocessing';
import {SAM2Program} from './sam2-program';

function addSAM2PatchPosition(
  program: SAM2Program,
  image: MobileSAMImage,
  model: SAM2ModelShape
): void {
  const {channels, side, data} = image;
  const backgroundSide = model.positionSide;
  const tileSide = model.windowSizes[0];
  const background = program.weight('image_encoder.trunk.pos_embed', [
    1,
    channels,
    backgroundSide,
    backgroundSide
  ]);
  const tile = program.weight('image_encoder.trunk.pos_embed_window', [
    1,
    channels,
    tileSide,
    tileSide
  ]);
  // Bicubic interpolation with Keys coefficient -0.75, half-pixel centers, and
  // border replication; the learned window term repeats on the fine token grid.
  program.kernel(
    'add-hiera-patch-position',
    {weights: program.weightTensor(background)},
    {destination: data},
    data.length,
    /* wgsl */ `
    let channel = index % ${channels}u;
    let pixel = index / ${channels}u;
    let column = pixel % ${side}u;
    let row = pixel / ${side}u;
    let position = (vec2f(f32(column), f32(row)) + vec2f(0.5)) * ${backgroundSide}.0 / ${side}.0 - vec2f(0.5);
    let anchor = vec2i(floor(position));
    let base = weightsOffset + ${background.offset}u + channel * ${backgroundSide ** 2}u;
    var backgroundValue = 0.0;
    for (var vertical = -1; vertical <= 2; vertical++) {
      let sourceRow = anchor.y + vertical;
      let rowWeight = cubic(position.y - f32(sourceRow));
      for (var horizontal = -1; horizontal <= 2; horizontal++) {
        let sourceColumn = anchor.x + horizontal;
        let cell = u32(clamp(sourceRow, 0, ${backgroundSide - 1})) * ${backgroundSide}u +
          u32(clamp(sourceColumn, 0, ${backgroundSide - 1}));
        backgroundValue += rowWeight * cubic(position.x - f32(sourceColumn)) * weights[base + cell];
      }
    }
    let tileIndex = channel * ${tileSide ** 2}u + row % ${tileSide}u * ${tileSide}u + column % ${tileSide}u;
    destination[destinationOffset + index] += backgroundValue + weights[weightsOffset + ${tile.offset}u + tileIndex];
  `,
    {
      declarations: /* wgsl */ `
    fn cubic(distance: f32) -> f32 {
      let magnitude = abs(distance);
      if (magnitude <= 1.0) {
        return ((1.25 * magnitude - 2.25) * magnitude) * magnitude + 1.0;
      }
      if (magnitude < 2.0) {
        return ((-0.75 * magnitude + 3.75) * magnitude - 6.0) * magnitude + 3.0;
      }
      return 0.0;
    }
  `
    }
  );
}

function planSAM2HieraBlock(
  program: SAM2Program,
  image: MobileSAMImage,
  block: number,
  outputChannels: number,
  heads: number,
  windowSide: number,
  stride: number
): MobileSAMImage {
  // The shared SAM program groups these internal layer names separately. The packer maps
  // them back to image_encoder.trunk.blocks in the Meta checkpoint.
  const name = `image_encoder.layers.${block}`;
  const {side, channels, data} = image;
  const normalized = normalizeMobileSAM(program, `${name}.norm1`, data, channels, 1e-6);
  const shortcut =
    stride === 2
      ? poolSAM2Shortcut(
          program,
          `${name}-shortcut`,
          projectMobileSAM(
            program,
            `${name}.proj`,
            normalized,
            side ** 2,
            channels,
            outputChannels
          ),
          side,
          outputChannels
        )
      : data;
  const attended = windowSide
    ? planSAM2WindowAttention(
        program,
        name,
        {...image, data: normalized},
        outputChannels,
        heads,
        windowSide,
        stride
      )
    : attendSAM2Global(
        program,
        name,
        projectMobileSAM(
          program,
          `${name}.attn.qkv`,
          normalized,
          side ** 2,
          channels,
          3 * outputChannels
        ),
        side ** 2,
        outputChannels,
        heads
      );
  const outputSide = side / stride;
  const rows = outputSide ** 2;
  const response = projectMobileSAM(
    program,
    `${name}.attn.proj`,
    attended,
    rows,
    outputChannels,
    outputChannels
  );
  const residual = program.add(`${name}-attention-residual`, shortcut, response);
  const mlpInput = normalizeMobileSAM(program, `${name}.norm2`, residual, outputChannels, 1e-6);
  const hidden = projectMobileSAM(
    program,
    `${name}.mlp.layers.0`,
    mlpInput,
    rows,
    outputChannels,
    4 * outputChannels,
    'gelu'
  );
  const mlp = projectMobileSAM(
    program,
    `${name}.mlp.layers.1`,
    hidden,
    rows,
    4 * outputChannels,
    outputChannels
  );
  return {
    data: program.add(`${name}-mlp-residual`, residual, mlp),
    side: outputSide,
    channels: outputChannels
  };
}

export function planSAM2Encoder(
  model: SAM2ModelShape,
  grid: SAM2Grid,
  masks: readonly boolean[],
  embeddingMode: 'image' | 'video' = 'image'
) {
  const program = new SAM2Program();
  const {image, invalid} = planSAM2ImagePreparation(program, grid, model.imageSize, masks);
  let features = convolveSAM2Image(
    program,
    'image_encoder.trunk.patch_embed.proj',
    image,
    model.firstChannels,
    7,
    SAM2_PATCH_STRIDE,
    3
  );
  addSAM2PatchPosition(program, features, model);
  const stageOutputs: MobileSAMImage[] = [];
  let block = 0;
  for (const [stage, depth] of model.stageDepths.entries()) {
    for (let layer = 0; layer < depth; layer++, block++) {
      const transition = stage > 0 && layer === 0;
      const windowSide = model.globalBlocks.includes(block)
        ? 0
        : model.windowSizes[transition ? stage - 1 : stage];
      features = planSAM2HieraBlock(
        program,
        features,
        block,
        model.firstChannels * 2 ** stage,
        model.firstHeads * 2 ** stage,
        windowSide,
        transition ? 2 : 1
      );
    }
    stageOutputs.push(features);
  }

  const projectLevel = (level: number) =>
    convolveSAM2Image(
      program,
      `image_encoder.neck.convs.${3 - level}.conv`,
      stageOutputs[level],
      model.channels,
      1
    );
  const coarse = projectLevel(3);
  const lateral = projectLevel(2);
  const embedding = program.allocate('initial-image-embedding', lateral.data.length, 'float32');
  const noMemory = program.weight('no_mem_embed', [1, 1, model.channels]);
  program.kernel(
    embedding.name,
    {
      coarse: coarse.data,
      lateral: lateral.data,
      ...(embeddingMode === 'image' && {weights: program.weightTensor(noMemory)})
    },
    {embedding},
    embedding.length,
    /* wgsl */ `
      let pixel = index / ${model.channels}u;
      let channel = index % ${model.channels}u;
      let parent = pixel / ${lateral.side}u / 2u * ${coarse.side}u + pixel % ${lateral.side}u / 2u;
      embedding[embeddingOffset + index] = lateral[lateralOffset + index] +
        coarse[coarseOffset + parent * ${model.channels}u + channel]${
          embeddingMode === 'image'
            ? ` + weights[weightsOffset + ${noMemory.offset}u + channel]`
            : ''
        };
    `
  );
  // Levels zero and one use only their lateral features, then the decoder's trained 1x1 projections.
  const fine = convolveSAM2Image(
    program,
    'sam2_high_resolution.conv_s0',
    projectLevel(0),
    model.channels / 8,
    1
  );
  const middle = convolveSAM2Image(
    program,
    'sam2_high_resolution.conv_s1',
    projectLevel(1),
    model.channels / 4,
    1
  );
  const outputs = [
    ['output.embedding', embedding],
    ['output.highResolutionFeatures[0]', fine.data],
    ['output.highResolutionFeatures[1]', middle.data]
  ] as const;
  const invalidFeatures = outputs.map(([, source]) =>
    findSAM2InvalidWords(program, `${source.name}-finite`, source)
  );
  const complete = planSAM2EncodeCompletion(program, invalid, invalidFeatures);
  for (const [name, source] of outputs) {
    publishSAM2Tensor(program, name, source, complete);
  }
  publishSAM2Completion(program, complete);
  return program;
}

export function planSAM2EncodeCompletion(
  program: SAM2Program,
  invalidImage: MobileSAMTensor<'uint32'>,
  invalidFeatures: readonly MobileSAMTensor<'uint32'>[]
) {
  return combineSAM2Completion(program, 'encode-complete', [
    ...[invalidImage, ...invalidFeatures].map(value => ({value, expected: 0 as const})),
    ...program.attentionCompletes.map(value => ({value, expected: 1 as const})),
    ...findSAM2InvalidWeights(program)
  ]);
}
