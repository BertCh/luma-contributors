// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import type {PointPatternEnvelopeOperationProps} from './gpu-point-pattern-envelope-operation';

type EnvelopeConstructionProps = Omit<
  PointPatternEnvelopeOperationProps,
  'observed' | 'simulations' | 'reference' | 'integrationWeights' | 'curveRowCount' | 'output'
> & {
  observed: unknown;
  simulations: unknown;
  reference?: unknown;
  integrationWeights?: unknown;
  curveRowCount?: number;
  output: {
    lower: unknown;
    upper: unknown;
    statistics: unknown;
    status: unknown;
    pValueInterval?: unknown;
  };
};

/** Capture compile-time envelope settings and output presence for contributors and operations. @internal */
export function snapshotEnvelopeConstruction<Props extends EnvelopeConstructionProps>(
  props: Props
) {
  const keys = [
    'id',
    'observed',
    'simulations',
    'reference',
    'integrationWeights',
    'curveRowCount',
    'simulationCount',
    'rank',
    'statistic',
    'rankTieBreaker',
    'significanceLevel',
    'nullModel',
    'fittedParameters',
    'output'
  ] as const satisfies readonly (keyof EnvelopeConstructionProps)[];
  const captured = captureConstructionFields<Props, typeof keys>(props, keys);
  const output: Props['output'] = captured.output;
  const result = Object.freeze({
    ...captured,
    output: captureConstructionFields(output, [
      'lower',
      'upper',
      'statistics',
      'status',
      'pValueInterval'
    ])
  });
  return result as Readonly<
    Pick<Props, Exclude<Extract<keyof Props, (typeof keys)[number]>, 'output'>> &
      Pick<typeof result, 'output'>
  >;
}

/** Resolve an exact replicate-major curve count without discarding trailing ordinates. @internal */
export function resolveEnvelopeSimulationCount(
  id: string,
  observedRows: number,
  simulationRows: number,
  explicitCount?: number
): number {
  const inferred = simulationRows / observedRows;
  validateRequirement(
    id,
    observedRows > 0 && Number.isInteger(inferred) && inferred >= 2,
    `simulations.length ${simulationRows} must be an exact nonempty multiple (at least 2) of observed.length ${observedRows}`
  );
  validateRequirement(
    id,
    explicitCount === undefined || explicitCount === inferred,
    `simulationCount ${explicitCount} must equal simulations.length / observed.length (${inferred})`
  );
  return explicitCount ?? inferred;
}

/** Shared default and accepted statistic values for both backends and operation forms. @internal */
export function resolveEnvelopeStatistic(
  id: string,
  statistic:
    | 'maximum-deviation'
    | 'integrated-squared-deviation'
    | 'extreme-rank' = 'maximum-deviation'
) {
  validateRequirement(
    id,
    ['maximum-deviation', 'integrated-squared-deviation', 'extreme-rank'].includes(statistic),
    `statistic must be maximum-deviation, integrated-squared-deviation or extreme-rank; received ${statistic}`
  );
  return statistic;
}

/** Rank-length refinement is opt-in and only applies to the extreme-rank test. @internal */
export function validateEnvelopeRankTieBreaker(
  id: string,
  statistic: PointPatternEnvelopeOperationProps['statistic'],
  rankTieBreaker: PointPatternEnvelopeOperationProps['rankTieBreaker']
): void {
  if (rankTieBreaker === undefined) return;
  validateRequirement(
    id,
    rankTieBreaker === 'extreme-rank-length',
    "rankTieBreaker must be 'extreme-rank-length' when provided"
  );
  validateRequirement(
    id,
    statistic === 'extreme-rank',
    "rankTieBreaker needs statistic 'extreme-rank'"
  );
}

/** Validate the construction-time global rank level in every entry point. @internal */
export function validateEnvelopeSignificanceLevel(
  id: string,
  statistic: PointPatternEnvelopeOperationProps['statistic'],
  significanceLevel?: number
): void {
  if (statistic !== 'extreme-rank') return;
  const level = significanceLevel ?? 0.05;
  validateRequirement(id, level > 0 && level < 1, 'significanceLevel must lie in (0, 1)');
}
