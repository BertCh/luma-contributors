// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {ResidentToolOutput} from '../../resident-result';
import {getResultField} from '../../operations';
import type {Buffer} from '@luma.gl/core/api';
import type {ToolRun} from '../types';
import {publishColumn, submitColumnStages} from './column-graph';
import {createRankStage} from './column-rank';
import {addStandardization} from './column-standardize';

/**
 * Build rank, population z-score or rank followed by z-score in one submission.
 * Outputs are independent float32 storage buffers in selected-row order with NaN
 * for missing values. The caller owns them until destroy() and owns the device.
 */
export async function runResidentColumns(
  input: ToolRun,
  stages: readonly ('rank' | 'standardize')[]
): Promise<{outputs: Buffer[]; destroy(): void}> {
  input.signal.throwIfAborted();
  if (stages.length === 1 && stages[0] === 'rank')
    return submitColumnStages(input, [createRankStage()]);
  if (stages.length === 1 && stages[0] === 'standardize')
    return submitColumnStages(input, [addStandardization]);
  if (stages.length === 2 && stages[0] === 'rank' && stages[1] === 'standardize')
    return submitColumnStages(input, [createRankStage(true), addStandardization]);
  throw new Error('Choose rank, standardize, or rank followed by standardize.');
}

type ColumnOperation = 'rank' | 'standardize';

export async function residentColumn(
  input: ToolRun,
  type: ColumnOperation
): Promise<ResidentToolOutput> {
  const field = getResultField({type, field: String(input.values['field'])});
  const result = await runResidentColumns(input, [type]);
  return {
    field,
    buffer: result.outputs[0],
    scale:
      type === 'rank'
        ? {domain: [1, Math.max(2, input.rows.length)], colors: ['#ccece6', '#005824']}
        : {domain: [-3, 3], colors: ['#2166ac', '#b2182b']},
    publish: values => publishColumn(input, type, values),
    destroy: result.destroy
  };
}

export function publishLinkedScores(input: ToolRun, values: Float32Array) {
  if (values.length !== input.rows.length) throw new Error('The rank input changed.');
  return {
    ...publishColumn(input, 'standardize', values),
    summary: [{label: 'Input', value: 'GPU rank buffer'}]
  };
}
