// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureConstructionFields,
  captureConstructionFieldSubset,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateOperationGraphNames,
  type GPUContributorOperationOutput
} from '../../analysis-core/operations/gpu-contributor-operation';
import type {NetworkTimeRoutingOperationProps} from './gpu-network-time-routing-operation';
import {
  snapshotNetworkTimeRoutingSchedule,
  type NetworkTimeRoutingSchedule
} from './network-time-routing-parameters';
import {
  getNetworkOptimizationStatusOutputs,
  type NetworkOptimizationStatusValues
} from './network-optimization-status';

const KNOWN_OUTPUTS = [
  'arrivals',
  'elapsedTimes',
  'predecessorTransitions',
  'summary',
  'status',
  'unrepresentable'
] as const;
const KNOWN_STATUS_OUTPUTS = [
  'invalidCount',
  'iterationCount',
  'converged',
  'iterationLimitReached'
] as const satisfies readonly (keyof NetworkOptimizationStatusValues)[];

function snapshotRoutingStatus(
  id: string,
  status: NetworkOptimizationStatusValues
): Readonly<NetworkOptimizationStatusValues> {
  for (const key of Reflect.ownKeys(status)) {
    validateRequirement(
      id,
      KNOWN_STATUS_OUTPUTS.some(port => port === key),
      `output.status.${String(key)} must be a supported field (${KNOWN_STATUS_OUTPUTS.join(', ')})`
    );
  }
  return captureWritableStatusFields(
    id,
    status,
    KNOWN_STATUS_OUTPUTS,
    'output.status',
    'resource-names',
    'enumerable-first'
  );
}

/** Construction-time props and the selected graph ports. @internal */
export type NetworkTimeRoutingOperationPorts = ReturnType<
  typeof getNetworkTimeRoutingOperationPorts
>;

/** Capture and validate graph port names without applying either backend's limits. @internal */
export function getNetworkTimeRoutingOperationPorts(
  inputProps: NetworkTimeRoutingOperationProps & {schedule?: NetworkTimeRoutingSchedule}
) {
  const inputId = inputProps.id;
  const id = inputId ?? 'network-time-routing';
  const inputOutput = inputProps.output;
  const outputKeys = Object.keys(inputOutput);
  const enumerableOutputs: (typeof KNOWN_OUTPUTS)[number][] = [];
  const isKnownOutput = (key: string): key is (typeof KNOWN_OUTPUTS)[number] =>
    KNOWN_OUTPUTS.some(port => port === key);
  for (const key of outputKeys) {
    if (isKnownOutput(key)) {
      enumerableOutputs.push(key);
      continue;
    }
    validateRequirement(
      id,
      false,
      `output.${key} is not an output of this operation (known: ${KNOWN_OUTPUTS.join(', ')})`
    );
  }
  const settings = captureConstructionFields(inputProps, [
    'stateCount',
    'transitionCount',
    'stateVertices',
    'transitions',
    'costs',
    'endpoints',
    'departure',
    'costModel',
    'samplesPerTransition',
    'waitingPolicy',
    'maximumRelaxations',
    'schedule'
  ]);
  const capturedOutput = captureConstructionFieldSubset(inputOutput, [
    ...enumerableOutputs,
    ...KNOWN_OUTPUTS.filter(port => !outputKeys.includes(port))
  ]);
  // The two lists together attempt every known key, including required graph ports.
  const output = capturedOutput as typeof capturedOutput &
    Readonly<
      Pick<
        NetworkTimeRoutingOperationProps['output'],
        Extract<(typeof KNOWN_OUTPUTS)[number], 'arrivals' | 'predecessorTransitions' | 'summary'>
      >
    >;
  const props = Object.freeze({
    ...settings,
    id: inputId,
    schedule:
      settings.schedule === undefined
        ? undefined
        : snapshotNetworkTimeRoutingSchedule(id, settings.schedule),
    output: Object.freeze({
      ...output,
      ...(output.status === undefined
        ? {}
        : {status: snapshotRoutingStatus(id, output.status ?? {})})
    })
  });
  const inputs = Object.freeze({
    stateVertices: props.stateVertices,
    transitions: props.transitions,
    costs: props.costs,
    endpoints: props.endpoints,
    departure: props.departure
  });
  const {arrivals, elapsedTimes, predecessorTransitions, summary, unrepresentable, status} =
    props.output;
  const outputs: Record<string, GPUContributorOperationOutput> = {
    arrivals: {value: arrivals, format: 'float32', length: props.stateCount},
    ...(elapsedTimes === undefined
      ? {}
      : {
          elapsedTimes: {value: elapsedTimes, format: 'float32' as const, length: props.stateCount}
        }),
    predecessorTransitions: {
      value: predecessorTransitions,
      format: 'uint32',
      length: props.stateCount
    },
    summary: {value: summary, format: 'uint32', length: 4},
    ...(unrepresentable === undefined
      ? {}
      : {
          unrepresentable: {
            value: unrepresentable,
            format: 'uint32' as const,
            length: props.stateCount
          }
        }),
    ...getNetworkOptimizationStatusOutputs(id, status)
  };
  for (const output of Object.values(outputs)) Object.freeze(output);
  validateOperationGraphNames(
    id,
    inputs,
    Object.fromEntries(Object.entries(outputs).map(([port, output]) => [port, output.value]))
  );
  return Object.freeze({props, inputs, outputs: Object.freeze(outputs)});
}
