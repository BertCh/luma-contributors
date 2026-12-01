// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {snapshotConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateOperationGraphNames,
  type GPUContributorOperationOutput
} from '../../analysis-core/operations/gpu-contributor-operation';
import type {GPUInequalityOutput} from './gpu-inequality';
import type {InequalityOperationProps} from './gpu-inequality-operation';
import {validateInequalityOperationOutputNames} from './inequality-operation-output-names';
import {GPU_INEQUALITY_GLOBAL_SUMMARY_LENGTH} from './inequality-parameters';

const OUTPUT_PORTS = [
  'gini',
  'theilT',
  'theilL',
  'atkinson',
  'hoover',
  'palma',
  'mean',
  'counts',
  'lorenzKnots',
  'globalSummary'
] as const satisfies readonly (keyof GPUInequalityOutput)[];

/** Construction-time props and selected graph ports shared by both forms. @internal */
export type InequalityOperationPorts = Readonly<{
  props: Readonly<InequalityOperationProps>;
  inputs: Readonly<Record<string, string>>;
  outputs: Readonly<Record<string, GPUContributorOperationOutput>>;
}>;

/** Capture selected terminals in caller order and validate their graph names. @internal */
export function getInequalityOperationPorts(
  inputProps: InequalityOperationProps
): InequalityOperationPorts {
  const id = inputProps.id ?? 'inequality';
  const output = inputProps.output;
  const keys = Object.keys(output);
  for (const key of keys) {
    if (key === 'weightedGini') validateInequalityOperationOutputNames(id, output);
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
      'mode',
      'values',
      'zoneIds',
      'zoneCount',
      'weights',
      'mask',
      'parameters',
      'lorenzKnotCount'
    ]),
    id,
    output: snapshotConstructionFields(output, outputFields)
  });
  validateRequirement(
    id,
    props.mode === undefined || props.mode === 'parallel' || props.mode === 'reference',
    `mode must be parallel or reference; received ${String(props.mode)}`
  );
  const inputs = Object.freeze({
    values: props.values,
    zoneIds: props.zoneIds,
    parameters: props.parameters,
    ...(props.weights !== undefined ? {weights: props.weights} : {}),
    ...(props.mask !== undefined ? {mask: props.mask} : {})
  });
  const outputs: Record<string, GPUContributorOperationOutput> = {};
  const {zoneCount} = props;
  const lorenzKnotCount = props.lorenzKnotCount ?? 11;
  // Non-numeric operands are reported by the wrappers' named capacity validators.
  const lorenzLength =
    props.output.lorenzKnots !== undefined &&
    typeof zoneCount === 'number' &&
    typeof lorenzKnotCount === 'number'
      ? zoneCount * lorenzKnotCount
      : 0;
  for (const [port, value] of Object.entries(props.output)) {
    if (value === undefined) continue;
    const length =
      port === 'globalSummary'
        ? GPU_INEQUALITY_GLOBAL_SUMMARY_LENGTH
        : port === 'lorenzKnots'
          ? lorenzLength
          : zoneCount;
    outputs[port] = Object.freeze({
      value,
      format: port === 'counts' ? 'uint32' : 'float32',
      length
    });
  }
  validateRequirement(
    id,
    Object.keys(outputs).length > 0,
    'output must contain at least one defined output terminal; received no defined terminals'
  );
  validateOperationGraphNames(
    id,
    inputs,
    Object.fromEntries(
      Object.entries(outputs).map(([port, descriptor]) => [port, descriptor.value])
    )
  );
  return Object.freeze({props, inputs, outputs: Object.freeze(outputs)});
}

/** Check the shared operation limits once per form, independently of port selection. @internal */
export function validateInequalityOperationCapacity(
  id: string,
  props: Readonly<InequalityOperationProps>
): void {
  const knotCount = props.lorenzKnotCount ?? 11;
  validateCapacity(id, 'zoneCount', props.zoneCount, 1, 0xfffffffe);
  validateCapacity(id, 'lorenzKnotCount', knotCount, 2);
  validateCapacity(id, 'zoneCount x lorenzKnotCount', props.zoneCount * knotCount);
}
