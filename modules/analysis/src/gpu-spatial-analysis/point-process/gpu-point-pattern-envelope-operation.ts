// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {GPUPointPatternEnvelope} from './gpu-point-pattern-envelope';
import {
  snapshotEnvelopeConstruction,
  resolveEnvelopeStatistic,
  validateEnvelopeRankTieBreaker,
  validateEnvelopeSignificanceLevel
} from './point-pattern-envelope-construction';

/** Shared graph-value properties. All properties are compile-time. */
export type PointPatternEnvelopeOperationProps = {
  id?: string;
  observed: string;
  simulations: string;
  reference?: string;
  integrationWeights?: string;
  curveRowCount: number;
  simulationCount?: number;
  rank?: number;
  statistic?: 'maximum-deviation' | 'integrated-squared-deviation' | 'extreme-rank';
  /** Optional lexicographic refinement of the extreme-rank test. */
  rankTieBreaker?: 'extreme-rank-length';
  significanceLevel?: number;
  nullModel: string;
  fittedParameters: 'none' | 'fixed-external' | 'refit-each-replicate';
  output: {
    lower: string;
    upper: string;
    statistics: string;
    status: string;
    pValueInterval?: string;
  };
};

/** Vector operation form. */
export class GPUPointPatternEnvelopeOperation extends GPUContributorOperation {
  constructor(props: PointPatternEnvelopeOperationProps) {
    props = snapshotEnvelopeConstruction(props);
    props = Object.freeze({
      ...props,
      statistic: resolveEnvelopeStatistic(props.id ?? 'point-pattern-envelope', props.statistic)
    });
    const id = props.id ?? 'point-pattern-envelope';
    validateEnvelopeRankTieBreaker(id, props.statistic, props.rankTieBreaker);
    validateEnvelopeSignificanceLevel(id, props.statistic, props.significanceLevel);
    validateRequirement(
      id,
      props.statistic === 'extreme-rank' || props.reference !== undefined,
      'reference is required for maximum-deviation and integrated-squared-deviation'
    );
    validateRequirement(
      id,
      props.statistic !== 'integrated-squared-deviation' || props.integrationWeights !== undefined,
      'integrationWeights is required for integrated-squared-deviation'
    );
    super({
      id: props.id ?? 'point-pattern-envelope',
      inputs: {
        observed: props.observed,
        simulations: props.simulations,
        ...(props.statistic === 'extreme-rank' ? {} : {reference: props.reference!}),
        ...(props.statistic === 'integrated-squared-deviation'
          ? {integrationWeights: props.integrationWeights!}
          : {})
      },
      outputs: {
        lower: {value: props.output.lower, format: 'float32', length: props.curveRowCount},
        upper: {value: props.output.upper, format: 'float32', length: props.curveRowCount},
        statistics: {value: props.output.statistics, format: 'float32', length: 4},
        status: {value: props.output.status, format: 'uint32', length: 1},
        ...(props.output.pValueInterval === undefined
          ? {}
          : {
              pValueInterval: {
                value: props.output.pValueInterval,
                format: 'float32' as const,
                length: 2
              }
            })
      },
      createContributor: getView =>
        new GPUPointPatternEnvelope({
          ...props,
          observed: getView('observed', 'float32'),
          simulations: getView('simulations', 'float32'),
          reference:
            props.statistic === 'extreme-rank' ? undefined : getView('reference', 'float32'),
          integrationWeights:
            props.statistic === 'integrated-squared-deviation'
              ? getView('integrationWeights', 'float32')
              : undefined,
          output: {
            lower: getView<'float32'>('lower'),
            upper: getView<'float32'>('upper'),
            statistics: getView<'float32'>('statistics'),
            status: getView<'uint32'>('status'),
            pValueInterval:
              props.output.pValueInterval === undefined
                ? undefined
                : getView<'float32'>('pValueInterval')
          }
        })
    });
  }
}
