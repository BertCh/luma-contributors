// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {snapshotConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateOperationGraphNames,
  type GPUContributorOperationOutput
} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  captureEnsembleScoreOutputs,
  resolveEnsembleScoresEstimator,
  type EnsembleScore
} from './ensemble-scores-options';
import type {EnsembleScoresOperationProps} from './gpu-ensemble-scores-operation';

const OUTPUT_PORTS = [
  'crps',
  'energyScore',
  'variogramScore'
] as const satisfies readonly EnsembleScore[];

/** Construction-time props and selected graph ports shared by both forms. @internal */
export type EnsembleScoresOperationPorts = Readonly<{
  props: Readonly<EnsembleScoresOperationProps>;
  inputs: Readonly<Record<string, string>>;
  outputs: Readonly<Record<string, GPUContributorOperationOutput>>;
}>;

/** Capture and validate a single selection for both graph backends. @internal */
export function getEnsembleScoresOperationPorts(
  inputProps: EnsembleScoresOperationProps
): EnsembleScoresOperationPorts {
  const id = inputProps.id ?? 'ensemble-scores';
  const output = inputProps.output;
  const keys = Object.keys(output);
  for (const key of keys) {
    if (!OUTPUT_PORTS.some(port => port === key)) {
      validateRequirement(
        id,
        false,
        `output.${key} is not an output of this operation (known: ${OUTPUT_PORTS.join(', ')})`
      );
    }
  }
  const outputFields = [
    ...keys,
    ...OUTPUT_PORTS.filter(port => !keys.includes(port))
  ] as (typeof OUTPUT_PORTS)[number][];
  const snapshot = snapshotConstructionFields(inputProps, [
    'ensemble',
    'observations',
    'memberCount',
    'dimension',
    'estimator',
    'variogramOrder',
    'variogramPairs',
    'variogramWeights'
  ]);
  const estimatorOptions = {
    estimator: snapshot.estimator,
    ...('fair' in inputProps ? {fair: undefined} : {})
  };
  const props = Object.freeze({
    ...snapshot,
    id,
    estimator: resolveEnsembleScoresEstimator(id, estimatorOptions),
    output: snapshotConstructionFields(output, outputFields)
  });
  const selected = captureEnsembleScoreOutputs(id, props.output);
  const inputs = Object.freeze({
    ensemble: props.ensemble,
    observations: props.observations,
    ...(props.variogramPairs !== undefined ? {variogramPairs: props.variogramPairs} : {}),
    ...(props.variogramWeights !== undefined ? {variogramWeights: props.variogramWeights} : {})
  });
  const outputs = Object.freeze(
    Object.fromEntries(
      selected.map(([port, value]) => [
        port,
        Object.freeze({
          value,
          format: 'float32' as const,
          length: port === 'crps' ? props.dimension : 1
        })
      ])
    )
  );
  validateOperationGraphNames(id, inputs, Object.fromEntries(selected));
  validateRequirement(
    id,
    (props.output.variogramScore !== undefined) === (props.variogramPairs !== undefined),
    'output.variogramScore and variogramPairs must go together'
  );
  validateRequirement(
    id,
    props.variogramWeights === undefined || props.variogramPairs !== undefined,
    'variogramWeights requires variogramPairs'
  );
  return Object.freeze({props, inputs, outputs});
}
