// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateCapacity} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {getEnsembleScoresOperationPorts} from './ensemble-scores-operation-ports';
import type {
  EnsembleScore,
  EnsembleScoresEstimatorOptions,
  EnsembleScoresOutputSelection
} from './ensemble-scores-options';
import {GPUEnsembleScores} from './gpu-ensemble-scores';

/** Shared graph-value props. Counts, estimator and variogramOrder are captured at construction. */
export type EnsembleScoresOperationProps<
  Output extends EnsembleScoresOutputSelection = EnsembleScoresOutputSelection
> = EnsembleScoresEstimatorOptions & {
  id?: string;
  ensemble: string;
  observations: string;
  memberCount: number;
  dimension: number;
  variogramOrder?: number;
  variogramPairs?: string;
  variogramWeights?: string;
  output: Output;
};

/** Props for the GPU operation, retaining the shared props name for compatibility. */
export type GPUEnsembleScoresOperationProps<
  Output extends EnsembleScoresOutputSelection = EnsembleScoresOutputSelection
> = EnsembleScoresOperationProps<Output>;

/** Descriptors preserve the selected keys and literal graph destinations. */
type EnsembleScoreOutputDescriptor<Value> = {
  value: Exclude<Value, undefined> & string;
  format: 'float32';
  length: number;
};

type DeclaredEnsembleScoreOutputKeys<Output> = keyof {
  [Key in keyof Output as string extends Key
    ? never
    : number extends Key
      ? never
      : symbol extends Key
        ? never
        : Key]: unknown;
};

export type EnsembleScoresOperationOutputs<Output extends EnsembleScoresOutputSelection> =
  Output extends unknown
    ? {
        [Port in keyof Output &
          EnsembleScore as Port extends DeclaredEnsembleScoreOutputKeys<Output>
          ? undefined extends Output[Port]
            ? never
            : Port
          : never]: EnsembleScoreOutputDescriptor<Output[Port]>;
      } & {
        [Port in keyof Output & EnsembleScore as Output[Port] extends undefined
          ? never
          : Port extends DeclaredEnsembleScoreOutputKeys<Output>
            ? undefined extends Output[Port]
              ? Port
              : never
            : Port]?: EnsembleScoreOutputDescriptor<Output[Port]>;
      }
    : never;

/** Vector operation form. */
export class GPUEnsembleScoresOperation<
  const Output extends EnsembleScoresOutputSelection = EnsembleScoresOutputSelection
> extends GPUContributorOperation<EnsembleScoresOperationOutputs<Output>> {
  constructor(inputProps: EnsembleScoresOperationProps<Output>) {
    const {props, inputs, outputs} = getEnsembleScoresOperationPorts(inputProps);
    const id = props.id ?? 'ensemble-scores';
    validateCapacity(id, 'memberCount', props.memberCount, props.estimator === 'fair' ? 2 : 1);
    validateCapacity(id, 'dimension', props.dimension, 1);
    super({
      id,
      inputs,
      // The plan derives these keys and destinations from the same validated output selection.
      outputs: outputs as EnsembleScoresOperationOutputs<Output>,
      createContributor: getView =>
        new GPUEnsembleScores({
          id: props.id,
          memberCount: props.memberCount,
          dimension: props.dimension,
          estimator: props.estimator,
          variogramOrder: props.variogramOrder,
          ensemble: getView('ensemble', 'float32'),
          observations: getView('observations', 'float32'),
          variogramPairs:
            props.variogramPairs !== undefined ? getView('variogramPairs', 'uint32x2') : undefined,
          variogramWeights:
            props.variogramWeights !== undefined
              ? getView('variogramWeights', 'float32')
              : undefined,
          output: Object.fromEntries(
            Object.keys(outputs).map(port => [port, getView(port, 'float32')])
          )
        })
    });
  }
}
