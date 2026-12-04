// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {RASTER_FINITE_WGSL} from '../remote-sensing/raster-kernel-utils';
import {mobileSAMPort} from '../segment-anything/mobile-sam-program';
import {planEfficientTAMDecoder} from './efficienttam-decoder';
import {planEfficientTAMEncoder} from './efficienttam-encoder';
import {EFFICIENT_TAM_RESIZE_WGSL} from './efficienttam-kernels';
import {
  planEfficientTAMMemoryAttention,
  planEfficientTAMMemoryCommit,
  planEfficientTAMMemoryEncoder
} from './efficienttam-memory';
import type {EfficientTAMConfiguration} from './efficienttam-parameters';
import {EfficientTAMProgram} from './efficienttam-program';

type FrameShape = {
  initialize: boolean;
  reverse?: boolean;
  imageValidity: readonly boolean[];
  pointCount: number;
  hasBox: boolean;
  hasMask: boolean;
};

export function planEfficientTAMFrame(
  model: EfficientTAMConfiguration,
  grid: {width: number; height: number},
  shape: FrameShape
) {
  const program = new EfficientTAMProgram();
  const {initialize, reverse = false, imageValidity, pointCount, hasBox, hasMask} = shape;
  const {vision, invalid: invalidImage} = planEfficientTAMEncoder(
    program,
    model,
    grid,
    imageValidity
  );
  const memory = hasMask
    ? undefined
    : planEfficientTAMMemoryAttention(program, model, vision, initialize, reverse);
  const conditioned = memory?.conditioned ?? vision;
  const {
    lowLogits,
    highLogits,
    selectedScore,
    objectScore,
    pointer,
    invalid: invalidPrompt,
    invalidHead
  } = planEfficientTAMDecoder(program, model, grid, conditioned, pointCount, hasBox, hasMask);
  const {width, height} = grid;
  const gridLogits = program.allocate('resampled-grid-logits', width * height, 'float32');
  const sourceSide = highLogits ? model.imageSize : model.imageSize / 4;
  program.kernel(
    'resample-grid-mask',
    {source: highLogits ?? lowLogits},
    {gridLogits},
    gridLogits.length,
    /* wgsl */ `
    let pixel = vec2u(index % ${width}u, index / ${width}u);
    let coordinate = resizeCoordinate(pixel, vec2u(${sourceSide}u), vec2u(${width}u, ${height}u));
    let corners = bilinearCornerIndices(coordinate, vec2u(${sourceSide}u));
    let values = vec4f(source[sourceOffset + corners.x], source[sourceOffset + corners.y],
      source[sourceOffset + corners.z], source[sourceOffset + corners.w]);
    gridLogits[gridLogitsOffset + index] = interpolateBilinear(values, fract(coordinate));
  `,
    {declarations: EFFICIENT_TAM_RESIZE_WGSL}
  );
  // Mask propagation uses the raw current image features. The conditioned features only
  // influence the decoder and, through its mask and pointer, the new memory.
  const candidate = planEfficientTAMMemoryEncoder(program, model, vision, lowLogits, highLogits);
  const finiteInputs = {
    lowLogits,
    gridLogits,
    pointer,
    candidate,
    vision,
    ...(memory && {conditioned})
  };
  const finiteLength = Math.max(...Object.values(finiteInputs).map(tensor => tensor.length));
  const flags = program.allocate('invalid-frame-values', finiteLength, 'uint32');
  program.kernel(
    flags.name,
    finiteInputs,
    {flags},
    finiteLength,
    /* wgsl */ `
    var valid = true;
    ${Object.entries(finiteInputs)
      .map(
        ([name, tensor]) => `
      if (index < ${tensor.length}u) {
        valid = valid && finite(${name}[${name}Offset + index]);
      }`
      )
      .join('\n')}
    flags[flagsOffset + index] = select(1u, 0u, valid);
  `,
    {declarations: RASTER_FINITE_WGSL}
  );
  const invalidOutput = program.reduce('invalid-frame-numerics', flags);
  const complete = mobileSAMPort('output.status.complete', 1, 'uint32');
  const invalidAttention = program.invalidAttention;
  program.kernel(
    'frame-completeness',
    {
      invalidImage,
      invalidPrompt,
      invalidHead,
      invalidOutput,
      invalidAttention,
      ...(memory?.invalid && {invalidMemory: memory.invalid})
    },
    {complete},
    1,
    /* wgsl */ `
    var valid = (invalidImage[invalidImageOffset] | invalidPrompt[invalidPromptOffset] |
      invalidHead[invalidHeadOffset] | invalidOutput[invalidOutputOffset] |
      invalidAttention[invalidAttentionOffset]) == 0u;
    ${memory?.invalid ? 'valid = valid && invalidMemory[invalidMemoryOffset] == 0u;' : ''}
    complete[completeOffset] = u32(valid);
  `
  );
  planEfficientTAMMemoryCommit(program, model, initialize, reverse, candidate, pointer, complete);

  const lowResolutionLogits = mobileSAMPort(
    'output.lowResolutionLogits',
    lowLogits.length,
    'float32'
  );
  program.kernel(
    'publish-low-resolution-mask',
    {lowLogits, complete},
    {lowResolutionLogits},
    lowLogits.length,
    /* wgsl */ `
    lowResolutionLogits[lowResolutionLogitsOffset + index] =
      select(missing(), lowLogits[lowLogitsOffset + index], complete[completeOffset] != 0u);
  `,
    {declarations: RASTER_FINITE_WGSL}
  );
  const iou = mobileSAMPort('output.iou', 1, 'float32');
  const objectScoreLogit = mobileSAMPort('output.objectScoreLogit', 1, 'float32');
  program.kernel(
    'publish-video-scores',
    {selectedScore, objectScore, complete},
    {iou, objectScoreLogit},
    1,
    /* wgsl */ `
    let valid = complete[completeOffset] != 0u;
    iou[iouOffset] = select(missing(), selectedScore[selectedScoreOffset], valid);
    objectScoreLogit[objectScoreLogitOffset] = select(missing(), objectScore[objectScoreOffset], valid);
  `,
    {declarations: RASTER_FINITE_WGSL}
  );
  const maskLogits = mobileSAMPort('output.maskLogits', gridLogits.length, 'float32');
  program.kernel(
    'publish-grid-mask',
    {gridLogits, complete},
    {maskLogits},
    maskLogits.length,
    /* wgsl */ `
    maskLogits[maskLogitsOffset + index] =
      select(missing(), gridLogits[gridLogitsOffset + index], complete[completeOffset] != 0u);
  `,
    {declarations: RASTER_FINITE_WGSL}
  );
  return program;
}
