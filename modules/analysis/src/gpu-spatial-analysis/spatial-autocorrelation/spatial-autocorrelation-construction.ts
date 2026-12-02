// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFieldSubset} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validatePermutationStatusKeys} from '../permutation-inference/permutation-cause-status';
import {
  getWeightsPortKeys,
  snapshotWeightsFields,
  snapshotWeightsPort
} from '../spatial-weights/weights-construction-snapshot';

type StatusValidation = {kind: 'analytic' | 'permutation'; id: string};

const ANALYTIC_STATUS_FIELDS = ['invalidCount', 'overflow', 'candidateOverflow'] as const;

/** @internal Capture the declared analytic/adapter metadata, preserving resident GPU contents. */
export function snapshotSpatialAutocorrelationProps<T extends object>(
  value: T,
  statusOptions?: {kind: StatusValidation['kind']; defaultId: string}
): T {
  const props = snapshotWeightsFields(value, [
    'id',
    'weights',
    'values',
    'secondValues',
    'events',
    'populations',
    'parameters',
    'mask',
    'output',
    'islands',
    'minimumNeighbors',
    'multipleTesting',
    'quadrantGating',
    'selfWeight',
    'operation',
    'additionalVariables',
    'quantileParameters',
    'maximumPermutations',
    'maximumNeighbors',
    'residualPower',
    'alternative',
    'mode',
    'statistics',
    'symmetryStrategy'
  ]) as T & {
    id?: string;
    weights?: object;
    output: object;
    additionalVariables?: readonly object[];
    statistics?: readonly unknown[];
  };
  return Object.freeze({
    ...props,
    ...(props.weights ? {weights: snapshotWeightsPort(props.weights)} : {}),
    output: snapshotOutput(
      props.output,
      statusOptions && {kind: statusOptions.kind, id: props.id ?? statusOptions.defaultId}
    ),
    ...(props.additionalVariables
      ? {
          additionalVariables: Object.freeze(
            props.additionalVariables.map(variable =>
              snapshotWeightsFields(variable, ['values', 'quantileParameters'])
            )
          )
        }
      : {}),
    ...(props.statistics ? {statistics: Object.freeze([...props.statistics])} : {})
  }) as T;
}

function snapshotOutput(
  value: object,
  statusValidation?: StatusValidation,
  isInference = false
): object {
  const output = snapshotWeightsFields(value, [
    'status',
    'zScores',
    'localI',
    'spatialLag',
    'quadrants',
    'pValues',
    'adjustedPValues',
    'neighborCounts',
    'globalStatistics',
    'globalCounts',
    'bins',
    'statistic',
    'standardizedRates',
    'statistics',
    'membership',
    'boundaries',
    'validCount',
    'classes',
    'invalidQuantile',
    'exceedances',
    'pseudoPValues',
    'observed',
    'significant',
    'islandCount',
    'analysisCount',
    'normalizedResiduals',
    'residualCount',
    'inference',
    'summary',
    'joinCounts',
    'counts'
  ]) as {status?: object; inference?: object};
  if (isInference && statusValidation?.kind === 'permutation' && output.status)
    validatePermutationStatusKeys(
      statusValidation.id,
      output.status,
      true,
      'output.inference.status'
    );
  return Object.freeze({
    ...output,
    // Descriptive LOSH's status is a row view; other contributors use a map of scalar views.
    ...(output.status && (statusValidation?.kind === 'analytic' || !('buffer' in output.status))
      ? {
          status:
            statusValidation?.kind === 'analytic'
              ? snapshotAnalyticStatus(statusValidation.id, output.status)
              : snapshotWeightsFields(output.status, [
                  'overflow',
                  'candidateOverflow',
                  'complete',
                  'invalidCount',
                  'weightsOverflow',
                  'neighborOverflow',
                  'invalidInput',
                  ...(isInference ? (['ineligibleCount'] as const) : ([] as const))
                ])
        }
      : {}),
    ...(output.inference
      ? {
          inference: snapshotOutput(
            output.inference,
            statusValidation?.kind === 'permutation' ? statusValidation : undefined,
            true
          )
        }
      : {})
  });
}

function snapshotAnalyticStatus(id: string, status: object): object {
  const writableFields: readonly PropertyKey[] = ANALYTIC_STATUS_FIELDS;
  const snapshot = snapshotWeightsFields(status, ANALYTIC_STATUS_FIELDS);
  const unsupportedFields = getWeightsPortKeys(status).filter(
    name => !writableFields.includes(name)
  );
  const unsupported = captureConstructionFieldSubset(
    status as Partial<Record<PropertyKey, unknown>>,
    unsupportedFields
  );
  for (const name of unsupportedFields) {
    validateRequirement(
      id,
      unsupported[name] === undefined,
      `output.status.${String(name)} has no writer`
    );
  }
  return snapshot;
}
