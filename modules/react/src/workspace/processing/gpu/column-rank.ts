// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ResidentToolOutput} from '../../resident-result';
import {getColumn} from '../statistics-input';
import type {ToolRun} from '../types';
import {
  type ColumnStage,
  checkColumnField,
  publishColumn,
  readColumnObservation,
  runPublishedColumn,
  submitColumnStages
} from './column-graph';
import {columnLink} from './column-link';
import {addStandardization} from './column-standardize';
import {addRank} from './gv-6-rank-stage';
import {readFloat32Buffer} from './pack';

export const RANK_CONTRIBUTORS = [
  'GPUPartitionWindows',
  'GPUGather',
  'GPURasterArithmetic'
] as const;
const rankSource = RANK_CONTRIBUTORS.join(' + ');

// Monotone binary64 keys. Negative values reverse their bits and signed zeros share a key.
export function packRankInput(input: ToolRun, requireVariation = false) {
  const {rows, values} = input;
  const observations = getColumn(input, values['field']);
  const bits = new DataView(new ArrayBuffer(8));
  const upper = new Uint32Array(rows.length);
  const lower = new Uint32Array(rows.length);
  let first: number | undefined;
  let varies = false;
  for (const [index, row] of rows.entries()) {
    const value = readColumnObservation(observations, row);
    if (!Number.isFinite(value)) {
      upper[index] = 0xffffffff;
      continue;
    }
    first ??= value;
    varies ||= value !== first;
    bits.setFloat64(0, value === 0 ? 0 : value);
    upper[index] = bits.getUint32(0) ^ (value < 0 ? 0xffffffff : 0x80000000);
    lower[index] = bits.getUint32(4) ^ (value < 0 ? 0xffffffff : 0);
  }
  if (first === undefined)
    throw new Error('No defined results. Choose a field with finite observations.');
  // Rank preserves ties. A downstream z-score is defined exactly when at
  // least two finite input keys differ, so no rank readback is necessary.
  if (requireVariation && !varies) throw new Error('Choose a field with different values.');
  return {upper, lower, varies};
}

export function createRankStage(requireVariation = false): ColumnStage {
  return (context, input, output) =>
    addRank(context, output, packRankInput(input, requireVariation), input.signal);
}

export function runRank(input: ToolRun) {
  const link = input[columnLink];
  return link
    ? runLinkedRank(input, link)
    : runPublishedColumn(input, 'rank', createRankStage(), rankSource);
}

async function runLinkedRank(input: ToolRun, link: NonNullable<ToolRun[typeof columnLink]>) {
  checkColumnField(input, 'rank');
  const result = await submitColumnStages(
    input,
    () => {
      const packed = packRankInput(input);
      const rankStage: ColumnStage = (context, input, output) =>
        addRank(context, output, packed, input.signal);
      return packed.varies ? [rankStage, addStandardization] : [rankStage];
    },
    {publishToHost: true}
  );
  try {
    const [ranks, standardized] = await Promise.all(
      result.outputs.map(buffer => readFloat32Buffer(buffer, input.signal, input.rows.length))
    );
    if (!ranks.some(Number.isFinite))
      throw new Error('No defined results. Check missing values and variation.');
    const dataset = publishColumn(input, 'rank', ranks, undefined, rankSource);
    link.standardized = standardized;
    input.progress?.(1, 'WebGPU analysis complete');
    return dataset;
  } finally {
    result.destroy();
  }
}

export async function runResidentRank(input: ToolRun): Promise<ResidentToolOutput> {
  const field = checkColumnField(input, 'rank');
  const result = await submitColumnStages(input, [createRankStage()]);
  return {
    field,
    buffer: result.outputs[0],
    scale: {domain: [1, Math.max(2, input.rows.length)], colors: ['#ccece6', '#005824']},
    publish: values => publishColumn(input, 'rank', values, undefined, rankSource),
    destroy: result.destroy
  };
}
