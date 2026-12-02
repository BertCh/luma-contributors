// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {captureConstructionFields} from '../kernels/construction-snapshot';
import {validateCapacity, validateRequirement} from '../kernels/gpu-contributor-utils';
import {
  neuralBinding,
  neuralElementCount,
  NEURAL_MAXIMUM_WORD_COUNT,
  type NeuralFloatView
} from './neural-kernel';

/** Shared [positionCount, rotaryWidth / 2] cosine and sine tables. */
export type GPUNeuralRotaryTable = {
  rotaryWidth: number;
  positionCount: number;
  cosine: NeuralFloatView;
  sine: NeuralFloatView;
  pairing?: 'split-half' | 'interleaved';
};

export function getNeuralRotaryShader(
  id: string,
  table: GPUNeuralRotaryTable,
  width: number,
  sequences: Readonly<Partial<Record<'input' | 'query' | 'key', number>>>
) {
  validateRequirement(id, Boolean(table), 'rotary must supply cosine and sine tables');
  const {
    rotaryWidth,
    positionCount,
    cosine,
    sine,
    pairing = 'split-half'
  } = captureConstructionFields(table, [
    'rotaryWidth',
    'positionCount',
    'cosine',
    'sine',
    'pairing'
  ]);
  validateCapacity(id, 'rotary.rotaryWidth', rotaryWidth, 2, width);
  validateRequirement(id, rotaryWidth % 2 === 0, 'rotary.rotaryWidth must be even');
  validateCapacity(id, 'rotary.positionCount', positionCount, 1, NEURAL_MAXIMUM_WORD_COUNT);
  validateRequirement(
    id,
    pairing === 'split-half' || pairing === 'interleaved',
    'rotary.pairing must be split-half or interleaved'
  );
  for (const [name, length] of Object.entries(sequences)) {
    validateRequirement(
      id,
      length <= positionCount,
      `${name} sequence length must be at most rotary.positionCount (${positionCount})`
    );
  }
  const pairCount = rotaryWidth / 2;
  const tableLength = neuralElementCount(
    id,
    'rotary table element count',
    positionCount,
    pairCount
  );
  const bindings = [
    neuralBinding(id, 'rotary.cosine', cosine, 'float32', tableLength),
    neuralBinding(id, 'rotary.sine', sine, 'float32', tableLength)
  ];
  const pairWGSL =
    pairing === 'interleaved'
      ? `let first = channel % 2u == 0u;
       let partner = channel ^ 1u;
       let pair = channel / 2u;`
      : `let first = channel < ${pairCount}u;
       let pair = channel % ${pairCount}u;
       let partner = select(pair, pair + ${pairCount}u, first);`;
  return {
    bindings,
    positionCount,
    declarations: Object.keys(sequences)
      .map(
        bufferName => `
fn rotate_${bufferName}(base: u32, channel: u32, position: u32) -> f32 {
  let value = ${bufferName}[${bufferName}Offset + base + channel];
  if (channel >= ${rotaryWidth}u) { return value; }
  ${pairWGSL}
  let coefficient = position * ${pairCount}u + pair;
  let partnerValue = ${bufferName}[${bufferName}Offset + base + partner];
  return value * cosine[cosineOffset + coefficient] +
    select(partnerValue, -partnerValue, first) * sine[sineOffset + coefficient];
}`
      )
      .join('\n')
  };
}
