// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {planSAM2Decoder} from './sam2-decoder';
import {planSAM2Encoder} from './sam2-encoder';
import {SAM2_HIERA_TINY, SAM2_ID} from './sam2-parameters';
import type {SAM2Program} from './sam2-program';

export type SAM2CheckpointTensors = Readonly<
  Record<string, {shape: readonly number[]; values: Float32Array}>
>;

function getCheckpointName(name: string) {
  if (name.startsWith('image_encoder.layers.')) {
    return name.replace('image_encoder.layers.', 'image_encoder.trunk.blocks.');
  }
  if (name.startsWith('mask_decoder.')) {
    return name.replace('mask_decoder.', 'sam_mask_decoder.');
  }
  if (name.startsWith('sam2_high_resolution.')) {
    return name.replace('sam2_high_resolution.', 'sam_mask_decoder.');
  }
  return name;
}

/** Enumerates exactly the Float32 storage groups and Meta state-dictionary tensors for a stage. */
export function getSAM2WeightLayout(stage: 'encode' | 'decode') {
  validateRequirement(
    SAM2_ID,
    stage === 'encode' || stage === 'decode',
    "stage must be 'encode' or 'decode'"
  );
  const grid = {width: SAM2_HIERA_TINY.imageSize, height: SAM2_HIERA_TINY.imageSize};
  const program =
    stage === 'encode'
      ? planSAM2Encoder(SAM2_HIERA_TINY, grid, [false, false, false])
      : planSAM2Decoder(SAM2_HIERA_TINY, grid, {
          pointCount: 1,
          hasBox: false,
          hasMask: true,
          multimask: true,
          dynamicMultimask: true
        });
  return getSAM2ProgramWeightLayout(program);
}

export function getSAM2ProgramWeightLayout(program: SAM2Program) {
  return {
    groupLengths: Object.fromEntries(
      [...program.weightGroups].map(([name, group]) => [name, group.length])
    ),
    tensors: [...program.weights.values()].map(weight => ({
      name: getCheckpointName(weight.name),
      shape: weight.shape,
      group: weight.group,
      offset: weight.offset,
      length: weight.length,
      transpose: weight.packing === 'transpose'
    }))
  };
}

/** Converts materialized Meta-named Float32 tensors into packed SAM 2.1 Hiera-Tiny weight groups. */
export function prepareSAM2Weights(
  checkpoint: SAM2CheckpointTensors,
  stage?: 'encode' | 'decode'
): Readonly<Record<string, Float32Array>> {
  validateRequirement(SAM2_ID, Boolean(checkpoint), 'checkpoint must supply named Float32 tensors');
  const stages = stage === undefined ? (['encode', 'decode'] as const) : [stage];
  return packSAM2Layouts(SAM2_ID, checkpoint, stages.map(getSAM2WeightLayout));
}

export function packSAM2Layouts(
  id: string,
  checkpoint: SAM2CheckpointTensors,
  layouts: readonly ReturnType<typeof getSAM2ProgramWeightLayout>[]
): Readonly<Record<string, Float32Array>> {
  const packed: Record<string, Float32Array> = {};
  for (const {groupLengths, tensors} of layouts) {
    for (const [name, length] of Object.entries(groupLengths))
      packed[name] = new Float32Array(length);
    for (const {name, shape, group, offset, length, transpose} of tensors) {
      const source = checkpoint[name];
      validateRequirement(
        id,
        Array.isArray(source?.shape) &&
          source.shape.length === shape.length &&
          shape.every((size, axis) => source.shape[axis] === size),
        `checkpoint ${name}.shape must equal [${shape.join(', ')}]`
      );
      validateRequirement(
        id,
        source.values instanceof Float32Array && source.values.length === length,
        `checkpoint ${name}.values must be Float32Array with ${length} elements`
      );
      validateRequirement(
        id,
        source.values.every(Number.isFinite),
        `checkpoint ${name}.values must be finite`
      );
      const destination = packed[group].subarray(offset, offset + length);
      if (transpose) {
        const rowCount = shape[0];
        const columns = length / rowCount;
        for (let row = 0; row < rowCount; row++) {
          for (let column = 0; column < columns; column++) {
            destination[column * rowCount + row] = source.values[row * columns + column];
          }
        }
      } else {
        destination.set(source.values);
      }
    }
  }
  return packed;
}
