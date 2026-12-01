// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {snapshotConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateOperationGraphNames,
  type GPUContributorOperationOutput
} from '../../analysis-core/operations/gpu-contributor-operation';
import type {ColumnQuantilesOperationProps} from './gpu-column-quantiles-operation';

const OUTPUT_PORTS = ['quantiles', 'validCount', 'outputMask', 'filterBounds'] as const;

/** Construction-time props and selected graph ports shared by both forms. @internal */
export type ColumnQuantilesOperationPorts = Readonly<{
  props: Readonly<ColumnQuantilesOperationProps>;
  inputs: Readonly<Record<string, string>>;
  outputs: Readonly<Record<string, GPUContributorOperationOutput>>;
}>;

/** Capture and validate logical names before either backend uses them. @internal */
export function getColumnQuantilesOperationPorts(
  inputProps: ColumnQuantilesOperationProps
): ColumnQuantilesOperationPorts {
  const id = inputProps.id ?? 'column-quantiles';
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
  const props = Object.freeze({
    ...snapshotConstructionFields(inputProps, [
      'values',
      'rowCount',
      'mask',
      'parameters',
      'rationalProbabilities',
      'quantileCount'
    ]),
    id,
    output: snapshotConstructionFields(output, outputFields)
  });
  const inputs = Object.freeze({
    values: props.values,
    parameters: props.parameters,
    ...(props.mask !== undefined ? {mask: props.mask} : {}),
    ...(props.rationalProbabilities !== undefined
      ? {rationalProbabilities: props.rationalProbabilities}
      : {})
  });
  const outputs: Record<string, GPUContributorOperationOutput> = {
    quantiles: Object.freeze({
      value: props.output.quantiles,
      format: 'float32',
      length: props.quantileCount
    }),
    validCount: Object.freeze({value: props.output.validCount, format: 'uint32', length: 1})
  };
  if (props.output.outputMask !== undefined) {
    outputs['outputMask'] = Object.freeze({
      value: props.output.outputMask,
      format: 'uint32',
      length: props.rowCount
    });
  }
  if (props.output.filterBounds !== undefined) {
    outputs['filterBounds'] = Object.freeze({
      value: props.output.filterBounds,
      format: 'float32',
      length: 2
    });
  }
  validateOperationGraphNames(
    id,
    inputs,
    Object.fromEntries(
      Object.entries(outputs).map(([port, descriptor]) => [port, descriptor.value])
    )
  );
  return Object.freeze({props, inputs, outputs: Object.freeze(outputs)});
}
