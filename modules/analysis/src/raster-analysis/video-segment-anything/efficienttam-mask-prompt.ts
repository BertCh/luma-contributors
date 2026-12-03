// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {normalizeMobileSAM} from '../segment-anything/mobile-sam-kernels';
import {
  mobileSAMPort,
  type MobileSAMProgram,
  type MobileSAMTensor
} from '../segment-anything/mobile-sam-program';
import {activateEfficientTAMGelu, convolveEfficientTAM} from './efficienttam-kernels';
import type {EfficientTAMConfiguration} from './efficienttam-parameters';

export function planEfficientTAMMaskPrompt(
  program: MobileSAMProgram,
  model: EfficientTAMConfiguration
) {
  const {imageSize, embeddingChannels} = model;
  const area = imageSize ** 2;
  const maskPrompt = mobileSAMPort('maskPrompt', area, 'uint32');
  const mask = program.allocate('binary-mask-prompt', area, 'float32');
  const highLogits = program.allocate('mask-prompt-high-logits', area, 'float32');
  const flags = program.allocate('invalid-mask-prompt-pixels', area, 'uint32');
  const foregroundRows = program.allocate('foreground-mask-prompt-pixels', area, 'uint32');
  program.kernel(
    'read-mask-prompt',
    {maskPrompt},
    {mask, highLogits, flags, foregroundRows},
    area,
    /* wgsl */ `
    let value = maskPrompt[maskPromptOffset + index];
    let foreground = value == 1u;
    mask[maskOffset + index] = select(0.0, 1.0, foreground);
    highLogits[highLogitsOffset + index] = select(-10.0, 10.0, foreground);
    flags[flagsOffset + index] = u32(value > 1u);
    foregroundRows[foregroundRowsOffset + index] = u32(foreground);
  `
  );
  const invalid = program.reduce('invalid-mask-prompt', flags);
  const appearance = program.reduce('mask-prompt-appearance', foregroundRows);
  const objectScore = program.allocate('mask-prompt-object-score', 1, 'float32');
  const selectedScore = program.allocate('mask-prompt-iou', 1, 'float32');
  program.kernel(
    'mask-prompt-scores',
    {appearance},
    {objectScore, selectedScore},
    1,
    /* wgsl */ `
    objectScore[objectScoreOffset] = select(-10.0, 10.0, appearance[appearanceOffset] != 0u);
    selectedScore[selectedScoreOffset] = 1.0;
  `
  );

  const logitsSide = imageSize / 4;
  const lowLogits = program.allocate('mask-prompt-low-logits', logitsSide ** 2, 'float32');
  // Half-pixel bilinear downsampling with an antialias filter widened by the reduction factor.
  // The center is 4 * index + 1.5 in source-index units; edge taps are omitted and renormalized.
  program.kernel(
    lowLogits.name,
    {highLogits},
    {lowLogits},
    lowLogits.length,
    /* wgsl */ `
    let center = vec2i(i32(index % ${logitsSide}u), i32(index / ${logitsSide}u)) * 4;
    var total = 0.0;
    var weightSum = 0.0;
    for (var tapRow = -2; tapRow <= 5; tapRow++) {
      let row = center.y + tapRow;
      if (row < 0 || row >= ${imageSize}) { continue; }
      let rowWeight = 1.0 - abs(f32(tapRow) - 1.5) / 4.0;
      for (var tapColumn = -2; tapColumn <= 5; tapColumn++) {
        let column = center.x + tapColumn;
        if (column < 0 || column >= ${imageSize}) { continue; }
        let weight = rowWeight * (1.0 - abs(f32(tapColumn) - 1.5) / 4.0);
        total += weight * highLogits[highLogitsOffset + u32(row * ${imageSize} + column)];
        weightSum += weight;
      }
    }
    lowLogits[lowLogitsOffset + index] = total / weightSum;
  `
  );

  const downsampled = convolveEfficientTAM(
    program,
    'mask_downsample',
    {data: mask, side: imageSize, channels: 1},
    1,
    4,
    4
  );
  const prefix = 'sam_prompt_encoder.mask_downscaling';
  const first = convolveEfficientTAM(program, `${prefix}.0`, downsampled, 4, 2, 2);
  const firstNorm = normalizeMobileSAM(program, `${prefix}.1`, first.data, first.channels, 1e-6);
  activateEfficientTAMGelu(program, `${prefix}.2-gelu`, firstNorm);
  const second = convolveEfficientTAM(
    program,
    `${prefix}.3`,
    {...first, data: firstNorm},
    16,
    2,
    2
  );
  const secondNorm = normalizeMobileSAM(program, `${prefix}.4`, second.data, second.channels, 1e-6);
  activateEfficientTAMGelu(program, `${prefix}.5-gelu`, secondNorm);
  const {data: dense} = convolveEfficientTAM(
    program,
    `${prefix}.6`,
    {...second, data: secondNorm},
    embeddingChannels,
    1
  );
  return {dense, invalid, objectScore, selectedScore, lowLogits, highLogits};
}

export function replaceEmptyPromptPointer(
  program: MobileSAMProgram,
  objectScore: MobileSAMTensor,
  pointer: MobileSAMTensor,
  width: number
) {
  const noObject = program.weight('no_obj_ptr', [1, width]);
  program.kernel(
    'empty-mask-prompt-pointer',
    {objectScore, weights: program.weightTensor(noObject)},
    {pointer},
    width,
    /* wgsl */ `
    if (objectScore[objectScoreOffset] <= 0.0) {
      pointer[pointerOffset + index] = weights[weightsOffset + ${noObject.offset}u + index];
    }
  `
  );
}
