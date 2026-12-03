// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateCapacity} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPURankMarkov, type GPURankMarkovProps} from './gpu-rank-markov';
import {getRankMarkovStateCount, validateRankMarkovOptions} from './rank-markov-routes';

/** Shared graph-value properties. All properties are compile-time; vector contents are per-frame. */
export type RankMarkovOperationProps = {
  id?: string;
  values: string;
  rowCount: number;
  periodCount: number;
  mask?: string;
  mode?: GPURankMarkovProps['mode'];
  tieOrder?: GPURankMarkovProps['tieOrder'];
  missingPanel?: GPURankMarkovProps['missingPanel'];
  rankingMethod?: 'auto' | 'pairwise' | 'sorted';
  output: {
    ranks: string;
    counts: string;
    probabilities?: string;
    rowTotals?: string;
    ignored?: string;
    mobility?: string;
    steadyStates?: string;
    stateSparsity?: string;
    status?: {converged: string};
  };
};

/** Captures selected options and output names before validation or deferred execution. @internal */
export function captureRankMarkovOperationProps(inputProps: RankMarkovOperationProps) {
  const {output: inputOutput, ...props} = captureConstructionFields(inputProps, [
    'id',
    'values',
    'rowCount',
    'periodCount',
    'mask',
    'mode',
    'tieOrder',
    'missingPanel',
    'rankingMethod',
    'output'
  ]);
  const output = captureConstructionFields(inputOutput, [
    'ranks',
    'counts',
    'probabilities',
    'rowTotals',
    'ignored',
    'mobility',
    'steadyStates',
    'stateSparsity',
    'status'
  ]);
  return {...props, output};
}

/**
 * Vector operation form of GPURankMarkov.
 * Homogeneity is unavailable: the contributor has one unconditional chain.
 */
export class GPURankMarkovOperation extends GPUContributorOperation {
  constructor(inputProps: RankMarkovOperationProps) {
    const {output: capturedOutput, ...props} = captureRankMarkovOperationProps(inputProps);
    const {status, ...outputFields} = capturedOutput;
    const id = props.id ?? 'rank-markov';
    validateRankMarkovOptions(id, props);
    // This form also declares ports for the CPU twin, which has a larger period-count limit.
    validateCapacity(id, 'rowCount (ranks length)', props.rowCount, 1);
    validateCapacity(id, 'periodCount', props.periodCount, 2);
    const stateCount = getRankMarkovStateCount(props.rowCount, props.tieOrder);
    const output = {
      ...outputFields,
      status: status
        ? captureWritableStatusFields(id, status, ['converged'], 'output.status', 'resource-names')
        : undefined
    };
    const ports = {
      ranks: {
        value: output.ranks,
        format: 'uint32' as const,
        length: props.rowCount * props.periodCount
      },
      counts: {value: output.counts, format: 'uint32' as const, length: stateCount ** 2},
      ...(output.probabilities !== undefined
        ? {
            probabilities: {
              value: output.probabilities,
              format: 'float32' as const,
              length: stateCount ** 2
            }
          }
        : {}),
      ...(output.rowTotals !== undefined
        ? {rowTotals: {value: output.rowTotals, format: 'uint32' as const, length: stateCount}}
        : {}),
      ...(output.ignored !== undefined
        ? {ignored: {value: output.ignored, format: 'uint32' as const, length: 1}}
        : {}),
      ...(output.mobility !== undefined
        ? {
            mobility: {
              value: output.mobility,
              format: 'float32' as const,
              length: props.periodCount - 1
            }
          }
        : {}),
      ...(output.steadyStates !== undefined
        ? {
            steadyStates: {
              value: output.steadyStates,
              format: 'float32' as const,
              length: stateCount
            }
          }
        : {}),
      ...(output.stateSparsity !== undefined
        ? {stateSparsity: {value: output.stateSparsity, format: 'uint32' as const, length: 2}}
        : {}),
      ...(output.status !== undefined
        ? {converged: {value: output.status.converged, format: 'uint32' as const, length: 1}}
        : {})
    };
    super({
      id,
      inputs: {values: props.values, ...(props.mask !== undefined ? {mask: props.mask} : {})},
      outputs: ports,
      createContributor: getView =>
        new GPURankMarkov({
          id: props.id,
          values: getView('values', 'float32'),
          periodCount: props.periodCount,
          mask: props.mask === undefined ? undefined : getView('mask', 'uint32'),
          mode: props.mode,
          tieOrder: props.tieOrder,
          missingPanel: props.missingPanel,
          rankingMethod: props.rankingMethod,
          output: {
            ranks: getView<'uint32'>('ranks'),
            counts: getView<'uint32'>('counts'),
            probabilities:
              output.probabilities === undefined ? undefined : getView<'float32'>('probabilities'),
            rowTotals: output.rowTotals === undefined ? undefined : getView<'uint32'>('rowTotals'),
            ignored: output.ignored === undefined ? undefined : getView<'uint32'>('ignored'),
            mobility: output.mobility === undefined ? undefined : getView<'float32'>('mobility'),
            steadyStates:
              output.steadyStates === undefined ? undefined : getView<'float32'>('steadyStates'),
            stateSparsity:
              output.stateSparsity === undefined ? undefined : getView<'uint32'>('stateSparsity'),
            status:
              output.status === undefined ? undefined : {converged: getView<'uint32'>('converged')}
          }
        })
    });
  }
}
