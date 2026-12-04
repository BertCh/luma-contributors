// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {normalizeMobileSAM, projectMobileSAM} from '../segment-anything/mobile-sam-kernels';
import {type MobileSAMTensor} from '../segment-anything/mobile-sam-program';
import {getSAMVideoSpatialPosition, rotateSAMVideoSpatialRows} from './sam-video-position';
import {findSAM2InvalidWords, type SAM2CompletionCheck} from './sam2-kernels';
import type {SAM2Program} from './sam2-program';
import {
  SAM2_VIDEO_MAXIMUM_MEMORY_CAPACITY,
  SAM2_VIDEO_MAXIMUM_POINTER_FRAMES
} from './sam2-video-parameters';

// At width 256 and the largest supported bank, these sizes keep the leading attention
// summary below 128 MiB even with the seven-key tile on minimum workgroup storage.
const SELF_QUERY_CHUNK_ROWS = 96;
const CROSS_QUERY_CHUNK_ROWS = 24;

type MemoryShape = {
  side: number;
  width: number;
  memoryChannels: number;
  memoryDepth: number;
  memoryCapacity: number;
};

export function planSAM2MemoryAttention(
  program: SAM2Program,
  shape: MemoryShape,
  vision: MobileSAMTensor,
  memory: MobileSAMTensor,
  /** Prospective count of committed frames, or zero if this submission is inadmissible. */
  admission: MobileSAMTensor<'uint32'>,
  parameters: MobileSAMTensor<'uint32'>,
  checks: SAM2CompletionCheck[]
) {
  const {side, width, memoryChannels, memoryDepth, memoryCapacity} = shape;
  const rows = side ** 2;
  const slots = Math.max(1, memoryCapacity - 1);
  const pointerRows = width / memoryChannels;
  const spatialRows = slots * rows;
  const keyCount = spatialRows + slots * pointerRows;
  const spatialLength = rows * memoryChannels;
  const slotLength = spatialLength + width;

  const pointerTime = program.allocate('pointer-time-sine', slots * width, 'float32');
  program.kernel(
    pointerTime.name,
    {admission, parameters},
    {pointerTime},
    pointerTime.length,
    /* wgsl */ `
    let live = max(1u, admission[admissionOffset]) - 1u;
    let slot = index / ${width}u;
    let channel = index % ${width}u;
    let age = live - min(live, slot);
    let frameCount = parameters[parametersOffset + 2u];
    let horizon = select(min(frameCount, ${SAM2_VIDEO_MAXIMUM_POINTER_FRAMES}u),
      ${SAM2_VIDEO_MAXIMUM_POINTER_FRAMES}u, frameCount == 0u);
    // One-frame clips have no past pointers. Keep their unused age calculation finite.
    let divisor = max(horizon - 1u, 1u);
    let frequency = channel % ${width / 2}u / 2u;
    let phase = f32(age) / (f32(divisor) * pow(10000.0, f32(frequency) * ${4 / width}));
    pointerTime[pointerTimeOffset + index] = select(sin(phase), cos(phase), channel >= ${width / 2}u);
  `
  );
  const pointerPosition = projectMobileSAM(
    program,
    'obj_ptr_tpos_proj',
    pointerTime,
    slots,
    width,
    memoryChannels
  );

  const temporal = program.weight('maskmem_tpos_enc', [
    SAM2_VIDEO_MAXIMUM_MEMORY_CAPACITY,
    1,
    1,
    memoryChannels
  ]);
  const keys = program.allocate('video-positioned-memory', keyCount * memoryChannels, 'float32');
  const values = program.allocate('video-memory-values', keys.length, 'float32');
  const attentionMask = program.allocate('video-memory-attention-mask', keyCount, 'float32');
  program.kernel(
    'gather-video-memory',
    {memory, admission, pointerPosition, weights: program.weightTensor(temporal)},
    {keys, values, attentionMask},
    keys.length,
    /* wgsl */ `
      let keyRow = index / ${memoryChannels}u;
      let channel = index % ${memoryChannels}u;
      let isSpatial = keyRow < ${spatialRows}u;
      let pointerRow = keyRow - min(keyRow, ${spatialRows}u);
      let slot = select(pointerRow / ${pointerRows}u, keyRow / ${rows}u, isSpatial);
      let live = max(1u, admission[admissionOffset]) - 1u;
      var value = 0.0;
      var position = 0.0;
      if (slot < live) {
        let base = memoryOffset + slot * ${slotLength}u;
        if (isSpatial) {
          let pixel = keyRow % ${rows}u;
          let temporalRow = select(live - slot - 1u, ${SAM2_VIDEO_MAXIMUM_MEMORY_CAPACITY - 1}u, slot == 0u);
          value = memory[base + pixel * ${memoryChannels}u + channel];
          position = sinePosition(pixel, channel) +
            weights[weightsOffset + ${temporal.offset}u + temporalRow * ${memoryChannels}u + channel];
        } else {
          value = memory[base + ${spatialLength}u + pointerRow % ${pointerRows}u * ${memoryChannels}u + channel];
          position = pointerPosition[pointerPositionOffset + slot * ${memoryChannels}u + channel];
        }
      }
      if (channel == 0u) {
        let maskBits = select(0xff800000u, 0u, slot < live);
        attentionMask[attentionMaskOffset + keyRow] = bitcast<f32>(maskBits);
      }
      keys[keysOffset + index] = value + position;
      values[valuesOffset + index] = value;
    `,
    {declarations: getSAMVideoSpatialPosition(side, memoryChannels)}
  );
  checks.push({value: findSAM2InvalidWords(program, 'video-positioned-bank', keys), expected: 0});

  const positioned = program.allocate('video-positioned-current', vision.length, 'float32');
  program.kernel(
    positioned.name,
    {vision},
    {positioned},
    vision.length,
    /* wgsl */ `
    positioned[positionedOffset + index] =
      vision[visionOffset + index] + 0.1 * sinePosition(index / ${width}u, index % ${width}u);
  `,
    {declarations: getSAMVideoSpatialPosition(side, width)}
  );

  const attend = (
    name: string,
    current: MobileSAMTensor,
    keySource: MobileSAMTensor,
    valueSource: MobileSAMTensor,
    cross: boolean
  ) => {
    const keyRows = cross ? keyCount : rows;
    const keyWidth = cross ? memoryChannels : width;
    const query = projectMobileSAM(program, `${name}.q_proj`, current, rows, width, width);
    const key = projectMobileSAM(program, `${name}.k_proj`, keySource, keyRows, keyWidth, width);
    const value = projectMobileSAM(
      program,
      `${name}.v_proj`,
      valueSource,
      keyRows,
      keyWidth,
      width
    );
    const rotatedQuery = rotateSAMVideoSpatialRows(
      program,
      `${name}-rotate-query`,
      query,
      side,
      width,
      rows
    );
    const rotatedKey = rotateSAMVideoSpatialRows(
      program,
      `${name}-rotate-key`,
      key,
      side,
      width,
      cross ? spatialRows : rows
    );
    const response = program.attention(
      `${name}-attention`,
      {windowCount: 1, headCount: 1, queryCount: rows, keyCount: keyRows, headWidth: width},
      rotatedQuery,
      rotatedKey,
      value,
      {
        queryChunkRows: cross ? CROSS_QUERY_CHUNK_ROWS : SELF_QUERY_CHUNK_ROWS,
        mask: cross ? attentionMask : undefined
      }
    );
    return projectMobileSAM(program, `${name}.out_proj`, response, rows, width, width);
  };

  let current = positioned;
  for (let layer = 0; layer < memoryDepth; layer++) {
    const name = `memory_attention.layers.${layer}`;
    const beforeSelf = normalizeMobileSAM(program, `${name}.norm1`, current, width);
    const afterSelf = program.add(
      `${name}-self-residual`,
      current,
      attend(`${name}.self_attn`, beforeSelf, beforeSelf, beforeSelf, false)
    );
    const beforeCross = normalizeMobileSAM(program, `${name}.norm2`, afterSelf, width);
    const afterCross = program.add(
      `${name}-cross-residual`,
      afterSelf,
      attend(`${name}.cross_attn_image`, beforeCross, keys, values, true)
    );
    const beforeMLP = normalizeMobileSAM(program, `${name}.norm3`, afterCross, width);
    const hidden = projectMobileSAM(
      program,
      `${name}.linear1`,
      beforeMLP,
      rows,
      width,
      8 * width,
      'relu'
    );
    const response = projectMobileSAM(program, `${name}.linear2`, hidden, rows, 8 * width, width);
    current = program.add(`${name}-mlp-residual`, afterCross, response);
  }
  return normalizeMobileSAM(program, 'memory_attention.norm', current, width);
}
