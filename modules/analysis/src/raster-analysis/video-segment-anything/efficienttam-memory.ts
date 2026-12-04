// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {normalizeMobileSAM, projectMobileSAM} from '../segment-anything/mobile-sam-kernels';
import {
  mobileSAMPort,
  type MobileSAMProgram,
  type MobileSAMTensor
} from '../segment-anything/mobile-sam-program';
import {
  activateEfficientTAMGelu,
  checkEfficientTAMFinite,
  convolveEfficientTAM,
  EFFICIENT_TAM_RESIZE_WGSL,
  EFFICIENT_TAM_SIGMOID_WGSL
} from './efficienttam-kernels';
import {
  EFFICIENT_TAM_PATCH_SIZE,
  EFFICIENT_TAM_POINTER_HISTORY,
  EFFICIENT_TAM_SPATIAL_HISTORY,
  getEfficientTAMMemoryLayout,
  getEfficientTAMMemoryStateLength,
  type EfficientTAMConfiguration
} from './efficienttam-parameters';
import type {EfficientTAMProgram} from './efficienttam-program';

const SPATIAL_FRAME_COUNT = 1 + EFFICIENT_TAM_SPATIAL_HISTORY;
const POINTER_FRAME_COUNT = 1 + EFFICIENT_TAM_POINTER_HISTORY;
// A single cursor repeats after both the six-slot and fifteen-slot rings repeat.
const HISTORY_CURSOR_PERIOD = 30;
const REVERSE_MEMORY_STATE_MARKER = 2;

function getEfficientTAMMemoryStateSource(reverse: boolean) {
  return /* wgsl */ `
fn hasLiveMemory() -> bool {
  let count = bankState[bankStateOffset + 1u];
  let cursor = bankState[bankStateOffset + 2u];
  return bankState[bankStateOffset] == ${reverse ? REVERSE_MEMORY_STATE_MARKER : 1}u && count <= ${EFFICIENT_TAM_POINTER_HISTORY}u &&
    cursor < ${HISTORY_CURSOR_PERIOD}u && (count == ${EFFICIENT_TAM_POINTER_HISTORY}u || cursor == count);
}
`;
}

function getEfficientTAMMemoryPorts(model: EfficientTAMConfiguration, reverse: boolean) {
  const {memoryLength} = getEfficientTAMMemoryLayout(model);
  return {
    bank: mobileSAMPort('memory', memoryLength, 'float32'),
    bankState: mobileSAMPort('memoryState', getEfficientTAMMemoryStateLength(reverse), 'uint32'),
    frameIndex: mobileSAMPort('frameIndex', 1, 'uint32')
  };
}

function getSinePosition(side: number, width: number) {
  return /* wgsl */ `
    fn sinePosition(row: u32, channel: u32) -> f32 {
      let axisPosition = select(row / ${side}u, row % ${side}u, channel >= ${width / 2}u);
      let frequency = channel % ${width / 2}u;
      let phase = f32(axisPosition + 1u) * 6.283185307179586 /
        (${side}.000001 * pow(10000.0, f32(frequency / 2u) * ${4 / width}));
      return select(sin(phase), cos(phase), frequency % 2u == 1u);
    }
  `;
}

function rotateEfficientTAM(
  program: MobileSAMProgram,
  name: string,
  source: MobileSAMTensor,
  side: number,
  width: number,
  spatialRows: number
) {
  const destination = program.allocate(name, source.length, 'float32');
  program.kernel(
    name,
    {source},
    {destination},
    source.length,
    /* wgsl */ `
    let row = index / ${width}u;
    if (row >= ${spatialRows}u) {
      destination[destinationOffset + index] = source[sourceOffset + index];
      return;
    }
    let pixel = row % ${side ** 2}u;
    let channel = index % ${width}u;
    let pair = channel / 2u;
    let axis = select(pixel % ${side}u, pixel / ${side}u, pair >= ${width / 4}u);
    let phase = f32(axis) / pow(10000.0, f32(pair % ${width / 4}u) * ${4 / width});
    let first = sourceOffset + row * ${width}u + pair * 2u;
    let real = source[first];
    let imaginary = source[first + 1u];
    destination[destinationOffset + index] = select(
      real * cos(phase) - imaginary * sin(phase),
      imaginary * cos(phase) + real * sin(phase),
      channel % 2u == 1u
    );
  `
  );
  return destination;
}

export function planEfficientTAMMemoryAttention(
  program: EfficientTAMProgram,
  model: EfficientTAMConfiguration,
  vision: MobileSAMTensor,
  initialize: boolean,
  reverse: boolean
) {
  const width = model.embeddingChannels;
  const memoryWidth = model.memoryChannels;
  const side = model.imageSize / EFFICIENT_TAM_PATCH_SIZE;
  const rows = side ** 2;
  const conditioned = program.allocate('conditioned-vision-input', vision.length, 'float32');
  if (initialize) {
    const noMemory = program.weight('no_mem_embed', [1, 1, width]);
    program.kernel(
      conditioned.name,
      {vision, weights: program.weightTensor(noMemory)},
      {conditioned},
      vision.length,
      /* wgsl */ `
      conditioned[conditionedOffset + index] = vision[visionOffset + index] +
        weights[weightsOffset + ${noMemory.offset}u + index % ${width}u];
    `
    );
    return {conditioned, invalid: undefined};
  }

  const {bank, bankState, frameIndex} = getEfficientTAMMemoryPorts(model, reverse);
  const {pointerStart} = getEfficientTAMMemoryLayout(model);
  const pointerRows = width / memoryWidth;
  const spatialRows = SPATIAL_FRAME_COUNT * rows;
  const keys = spatialRows + POINTER_FRAME_COUNT * pointerRows;
  const validity = program.allocate('invalid-memory-state', 1, 'uint32');
  const attentionMask = program.allocate('memory-attention-mask', keys, 'float32');
  program.kernel(
    'mask-unused-history',
    {bankState, ...(reverse && {frameIndex})},
    {validity, attentionMask},
    keys,
    /* wgsl */ `
    let count = bankState[bankStateOffset + 1u];
    ${
      reverse
        ? /* wgsl */ `
    let currentFrame = frameIndex[frameIndexOffset];
    let previousFrame = bankState[bankStateOffset + 3u];
    let cursor = bankState[bankStateOffset + 2u];
    // After saturation, a cursor below the pointer capacity implies at least one full turn.
    let saturatedMinimum = select(cursor, cursor + ${HISTORY_CURSOR_PERIOD}u, cursor < ${EFFICIENT_TAM_POINTER_HISTORY}u);
    let minimumSteps = select(count, saturatedMinimum, count == ${EFFICIENT_TAM_POINTER_HISTORY}u);
    // At least this many higher uint32 indices must be available through the anchor.
    let valid = hasLiveMemory() && minimumSteps <= 0xffffffffu - previousFrame &&
      previousFrame > currentFrame && previousFrame - currentFrame == 1u;
    `
        : 'let valid = hasLiveMemory();'
    }
    if (index == 0u) { validity[validityOffset] = select(1u, 0u, valid); }
    var age = index / ${rows}u;
    if (index >= ${spatialRows}u) { age = (index - ${spatialRows}u) / ${pointerRows}u; }
    // Select the IEEE bits at run time. A constant bitcast to infinity is invalid WGSL.
    let maskBits = select(0xff800000u, 0u, valid && age <= count);
    attentionMask[attentionMaskOffset + index] = bitcast<f32>(maskBits);
  `,
    {declarations: getEfficientTAMMemoryStateSource(reverse)}
  );

  // Ring age counts accepted steps. With consecutive indices it equals stored minus current in
  // reverse, and current minus stored in forward. In either direction the anchor uses its own
  // spatial embedding, followed by nearest-first recent spatial memories and object pointers.
  // Ti-512 uses no temporal embedding on pointers.
  const temporal = program.weight('maskmem_tpos_enc', [SPATIAL_FRAME_COUNT, 1, 1, memoryWidth]);
  const memoryKeys = program.allocate('positioned-memory-tokens', keys * memoryWidth, 'float32');
  const memoryValues = program.allocate('memory-tokens', keys * memoryWidth, 'float32');
  program.kernel(
    'gather-live-history',
    {bank, bankState, attentionMask, weights: program.weightTensor(temporal)},
    {memoryKeys, memoryValues},
    memoryKeys.length,
    /* wgsl */ `
    let token = index / ${memoryWidth}u;
    let channel = index % ${memoryWidth}u;
    var value = 0.0;
    var position = 0.0;
    if (bitcast<u32>(attentionMask[attentionMaskOffset + token]) == 0u) {
      let cursor = bankState[bankStateOffset + 2u];
      if (token < ${spatialRows}u) {
        let age = token / ${rows}u;
        let pixel = token % ${rows}u;
        var slot = 0u;
        var temporalRow = ${EFFICIENT_TAM_SPATIAL_HISTORY}u;
        if (age > 0u) {
          slot = 1u + (cursor + ${HISTORY_CURSOR_PERIOD}u - age) % ${EFFICIENT_TAM_SPATIAL_HISTORY}u;
          temporalRow = age - 1u;
        }
        value = bank[bankOffset + (slot * ${rows}u + pixel) * ${memoryWidth}u + channel];
        position = sinePosition(pixel, channel) +
          weights[weightsOffset + ${temporal.offset}u + temporalRow * ${memoryWidth}u + channel];
      } else {
        let row = token - ${spatialRows}u;
        let age = row / ${pointerRows}u;
        var slot = 0u;
        if (age > 0u) {
          slot = 1u + (cursor + ${HISTORY_CURSOR_PERIOD}u - age) % ${EFFICIENT_TAM_POINTER_HISTORY}u;
        }
        value = bank[bankOffset + ${pointerStart}u + slot * ${width}u +
          (row % ${pointerRows}u) * ${memoryWidth}u + channel];
      }
    }
    memoryKeys[memoryKeysOffset + index] = value + position;
    memoryValues[memoryValuesOffset + index] = value;
  `,
    {declarations: getSinePosition(side, memoryWidth)}
  );
  const invalidValues = checkEfficientTAMFinite(program, 'positioned-history', memoryKeys);

  program.kernel(
    conditioned.name,
    {vision},
    {conditioned},
    vision.length,
    /* wgsl */ `
    conditioned[conditionedOffset + index] = vision[visionOffset + index] +
      0.1 * sinePosition(index / ${width}u, index % ${width}u);
  `,
    {declarations: getSinePosition(side, width)}
  );

  const attention = (
    name: string,
    source: MobileSAMTensor,
    keySource: MobileSAMTensor,
    valueSource: MobileSAMTensor,
    cross: boolean
  ) => {
    const keyRows = cross ? keys : rows;
    const keyWidth = cross ? memoryWidth : width;
    const query = projectMobileSAM(program, `${name}.q_proj`, source, rows, width, width);
    const key = projectMobileSAM(program, `${name}.k_proj`, keySource, keyRows, keyWidth, width);
    const value = projectMobileSAM(
      program,
      `${name}.v_proj`,
      valueSource,
      keyRows,
      keyWidth,
      width
    );
    const rotatedQuery = rotateEfficientTAM(
      program,
      `${name}-query-rope`,
      query,
      side,
      width,
      rows
    );
    const rotatedKey = rotateEfficientTAM(
      program,
      `${name}-key-rope`,
      key,
      side,
      width,
      cross ? spatialRows : rows
    );
    const attended = program.attend(
      `${name}-attention`,
      rotatedQuery,
      rotatedKey,
      value,
      rows,
      keyRows,
      width,
      1,
      1,
      cross ? attentionMask : undefined
    );
    return projectMobileSAM(program, `${name}.out_proj`, attended, rows, width, width);
  };

  let features = conditioned;
  for (let layer = 0; layer < model.memoryDepth; layer++) {
    const name = `memory_attention.layers.${layer}`;
    const beforeSelf = normalizeMobileSAM(program, `${name}.norm1`, features, width);
    const afterSelf = program.add(
      `${name}-self-residual`,
      features,
      attention(`${name}.self_attn`, beforeSelf, beforeSelf, beforeSelf, false)
    );
    const beforeCross = normalizeMobileSAM(program, `${name}.norm2`, afterSelf, width);
    const afterCross = program.add(
      `${name}-cross-residual`,
      afterSelf,
      attention(`${name}.cross_attn_image`, beforeCross, memoryKeys, memoryValues, true)
    );
    const beforeMLP = normalizeMobileSAM(program, `${name}.norm3`, afterCross, width);
    const hidden = projectMobileSAM(
      program,
      `${name}.linear1`,
      beforeMLP,
      rows,
      width,
      width * 8,
      'relu'
    );
    const response = projectMobileSAM(program, `${name}.linear2`, hidden, rows, width * 8, width);
    features = program.add(`${name}-mlp-residual`, afterCross, response);
  }
  const invalid = program.allocate('invalid-memory', 1, 'uint32');
  program.kernel(
    invalid.name,
    {validity, invalidValues},
    {invalid},
    1,
    /* wgsl */ `
    invalid[invalidOffset] = validity[validityOffset] | invalidValues[invalidValuesOffset];
  `
  );
  return {
    conditioned: normalizeMobileSAM(program, 'memory_attention.norm', features, width),
    invalid
  };
}

export function planEfficientTAMMemoryEncoder(
  program: MobileSAMProgram,
  model: EfficientTAMConfiguration,
  vision: MobileSAMTensor,
  lowLogits: MobileSAMTensor,
  highLogits?: MobileSAMTensor
) {
  const {imageSize, embeddingChannels: width, memoryChannels} = model;
  const side = imageSize / EFFICIENT_TAM_PATCH_SIZE;
  const canvas = program.allocate('memory-mask-canvas', imageSize ** 2, 'float32');
  const lowSide = imageSize / 4;
  program.kernel(
    canvas.name,
    highLogits ? {highLogits} : {lowLogits},
    {canvas},
    canvas.length,
    /* wgsl */ `
    ${
      highLogits
        ? 'let logit = highLogits[highLogitsOffset + index];'
        : `
    let pixel = vec2u(index % ${imageSize}u, index / ${imageSize}u);
    let coordinate = resizeCoordinate(pixel, vec2u(${lowSide}u), vec2u(${imageSize}u));
    let corners = bilinearCornerIndices(coordinate, vec2u(${lowSide}u));
    let values = vec4f(lowLogits[lowLogitsOffset + corners.x], lowLogits[lowLogitsOffset + corners.y],
      lowLogits[lowLogitsOffset + corners.z], lowLogits[lowLogitsOffset + corners.w]);
    let logit = interpolateBilinear(values, fract(coordinate));
    `
    }
    canvas[canvasOffset + index] = 20.0 * efficientTAMSigmoid(logit) - 10.0;
  `,
    {declarations: EFFICIENT_TAM_RESIZE_WGSL + EFFICIENT_TAM_SIGMOID_WGSL}
  );

  let mask = {data: canvas, side: imageSize, channels: 1};
  for (let layer = 0; layer < 4; layer++) {
    const prefix = 'memory_encoder.mask_downsampler.encoder';
    const projected = convolveEfficientTAM(
      program,
      `${prefix}.${layer * 3}`,
      mask,
      mask.channels * 4,
      3,
      2,
      1
    );
    const data = normalizeMobileSAM(
      program,
      `${prefix}.${layer * 3 + 1}`,
      projected.data,
      projected.channels,
      1e-6
    );
    activateEfficientTAMGelu(program, `${prefix}.${layer * 3 + 2}-gelu`, data);
    mask = {...projected, data};
  }
  const maskFeatures = convolveEfficientTAM(
    program,
    'memory_encoder.mask_downsampler.encoder.12',
    mask,
    width,
    1
  );
  const imageFeatures = convolveEfficientTAM(
    program,
    'memory_encoder.pix_feat_proj',
    {data: vision, side, channels: width},
    width,
    1
  );
  let features = program.add('add-mask-to-vision', imageFeatures.data, maskFeatures.data);

  for (let layer = 0; layer < 2; layer++) {
    const name = `memory_encoder.fuser.layers.${layer}`;
    const weight = program.weight(`${name}.dwconv.weight`, [width, 1, 7, 7]);
    const bias = program.weight(`${name}.dwconv.bias`, [width]);
    const depthwise = program.allocate(`${name}-spatial`, features.length, 'float32');
    program.kernel(
      depthwise.name,
      {source: features, weights: program.weightTensor(weight)},
      {depthwise},
      depthwise.length,
      /* wgsl */ `
      let channel = index % ${width}u;
      let pixel = index / ${width}u;
      let column = i32(pixel % ${side}u);
      let row = i32(pixel / ${side}u);
      var total = weights[weightsOffset + ${bias.offset}u + channel];
      for (var tapRow = 0; tapRow < 7; tapRow++) {
        let sourceRow = row + tapRow - 3;
        if (sourceRow < 0 || sourceRow >= ${side}) { continue; }
        for (var tapColumn = 0; tapColumn < 7; tapColumn++) {
          let sourceColumn = column + tapColumn - 3;
          if (sourceColumn < 0 || sourceColumn >= ${side}) { continue; }
          let sourceIndex = (u32(sourceRow) * ${side}u + u32(sourceColumn)) * ${width}u + channel;
          let weightIndex = channel * 49u + u32(tapRow * 7 + tapColumn);
          total += source[sourceOffset + sourceIndex] * weights[weightsOffset + ${weight.offset}u + weightIndex];
        }
      }
      depthwise[depthwiseOffset + index] = total;
    `
    );
    const norm = normalizeMobileSAM(program, `${name}.norm`, depthwise, width, 1e-6);
    const hidden = projectMobileSAM(
      program,
      `${name}.pwconv1`,
      norm,
      side ** 2,
      width,
      4 * width,
      'gelu'
    );
    const output = projectMobileSAM(
      program,
      `${name}.pwconv2`,
      hidden,
      side ** 2,
      4 * width,
      width
    );
    const gain = program.weight(`${name}.gamma`, [width]);
    program.kernel(
      `${name}-layer-scale`,
      {weights: program.weightTensor(gain)},
      {output},
      output.length,
      /* wgsl */ `
      output[outputOffset + index] *= weights[weightsOffset + ${gain.offset}u + index % ${width}u];
    `
    );
    features = program.add(`${name}-residual`, features, output);
  }

  return convolveEfficientTAM(
    program,
    'memory_encoder.out_proj',
    {data: features, side, channels: width},
    memoryChannels,
    1
  ).data;
}

export function planEfficientTAMMemoryCommit(
  program: MobileSAMProgram,
  model: EfficientTAMConfiguration,
  initialize: boolean,
  reverse: boolean,
  candidate: MobileSAMTensor,
  pointer: MobileSAMTensor,
  complete: MobileSAMTensor<'uint32'>
) {
  const {bank, bankState, frameIndex} = getEfficientTAMMemoryPorts(model, reverse);
  const {spatialFrameLength, pointerStart} = getEfficientTAMMemoryLayout(model);
  const width = model.embeddingChannels;
  program.kernel(
    'commit-memory',
    {candidate, pointer, complete, ...(!initialize && {bankState})},
    {bank},
    candidate.length + pointer.length,
    /* wgsl */ `
    if (complete[completeOffset] == 0u) { return; }
    ${
      initialize
        ? 'let spatialSlot = 0u; let pointerSlot = 0u;'
        : `
      let cursor = bankState[bankStateOffset + 2u];
      let spatialSlot = 1u + cursor % ${EFFICIENT_TAM_SPATIAL_HISTORY}u;
      let pointerSlot = 1u + cursor % ${EFFICIENT_TAM_POINTER_HISTORY}u;
    `
    }
    if (index < ${spatialFrameLength}u) {
      bank[bankOffset + spatialSlot * ${spatialFrameLength}u + index] = candidate[candidateOffset + index];
    } else {
      let channel = index - ${spatialFrameLength}u;
      bank[bankOffset + ${pointerStart}u + pointerSlot * ${width}u + channel] = pointer[pointerOffset + channel];
    }
  `
  );
  program.kernel(
    'advance-memory-state',
    {complete, ...(reverse && {frameIndex})},
    {bankState},
    1,
    /* wgsl */ `
    if (complete[completeOffset] == 0u) { return; }
    ${
      initialize
        ? `
      bankState[bankStateOffset] = ${reverse ? REVERSE_MEMORY_STATE_MARKER : 1}u;
      bankState[bankStateOffset + 1u] = 0u;
      bankState[bankStateOffset + 2u] = 0u;
    `
        : `
      bankState[bankStateOffset + 1u] = min(${EFFICIENT_TAM_POINTER_HISTORY}u, bankState[bankStateOffset + 1u] + 1u);
      bankState[bankStateOffset + 2u] = (bankState[bankStateOffset + 2u] + 1u) % ${HISTORY_CURSOR_PERIOD}u;
    `
    }
    ${reverse ? 'bankState[bankStateOffset + 3u] = frameIndex[frameIndexOffset];' : ''}
  `
  );
}
