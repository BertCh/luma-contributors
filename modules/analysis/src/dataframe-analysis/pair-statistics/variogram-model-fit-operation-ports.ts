// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureConstructionFields,
  captureConstructionFieldSubset
} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateOperationGraphNames,
  type GPUContributorOperationOutput
} from '../../analysis-core/operations/gpu-contributor-operation';
import type {VariogramModelFitOperationProps} from './gpu-variogram-model-fit-operation';
import {VARIOGRAM_MODEL_FIT_DEFAULT_MODELS} from './variogram-model-fit-operation-defaults';

const OUTPUT_PORTS = ['parameters', 'diagnostics', 'status'] as const;

/** Construction-time props and selected graph ports shared by both forms. @internal */
export type VariogramModelFitOperationPorts = Readonly<{
  props: Readonly<VariogramModelFitOperationProps>;
  inputs: Readonly<Record<string, string>>;
  outputs: Readonly<Record<string, GPUContributorOperationOutput>>;
}>;

/** Capture model order and validate logical names before declaring graph values. @internal */
export function getVariogramModelFitOperationPorts(
  inputProps: VariogramModelFitOperationProps
): VariogramModelFitOperationPorts {
  const id = inputProps.id ?? 'variogram-model-fit';
  const output = inputProps.output;
  const keys = Object.keys(output).map(key => {
    const port = OUTPUT_PORTS.find(candidate => candidate === key);
    if (port === undefined) {
      validateRequirement(
        id,
        false,
        `output.${key} is not an output of this operation (known: ${OUTPUT_PORTS.join(', ')})`
      );
    }
    return port;
  });
  const outputFields = [...keys, ...OUTPUT_PORTS.filter(port => !keys.includes(port))];
  const snapshot = captureConstructionFields(inputProps, [
    'distances',
    'semivariances',
    'pairCounts',
    'models',
    'weighting',
    'rangeSteps',
    'maximumIterations'
  ]);
  const props = Object.freeze({
    ...snapshot,
    id,
    models: Object.freeze([...(snapshot.models ?? VARIOGRAM_MODEL_FIT_DEFAULT_MODELS)]),
    // Every declared port is in outputFields, in caller order followed by any remaining ports.
    output: captureConstructionFieldSubset(output, outputFields) as Readonly<
      Pick<VariogramModelFitOperationProps['output'], (typeof OUTPUT_PORTS)[number]>
    >
  });
  const inputs = Object.freeze({
    distances: props.distances,
    semivariances: props.semivariances,
    pairCounts: props.pairCounts
  });
  const length = props.models.length;
  const outputs = Object.freeze({
    parameters: Object.freeze({value: props.output.parameters, format: 'float32x4', length}),
    diagnostics: Object.freeze({value: props.output.diagnostics, format: 'float32x4', length}),
    status: Object.freeze({value: props.output.status, format: 'uint32', length})
  } satisfies Record<string, GPUContributorOperationOutput>);
  validateOperationGraphNames(
    id,
    inputs,
    Object.fromEntries(
      Object.entries(outputs).map(([port, descriptor]) => [port, descriptor.value])
    )
  );
  return Object.freeze({props, inputs, outputs});
}
