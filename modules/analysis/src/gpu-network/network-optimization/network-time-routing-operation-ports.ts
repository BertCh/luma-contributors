// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {snapshotConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateOperationGraphNames,
  type GPUContributorOperationOutput
} from '../../analysis-core/operations/gpu-contributor-operation';
import type {NetworkTimeRoutingOperationProps} from './gpu-network-time-routing-operation';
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
): NetworkOptimizationStatusValues {
  const enumerableKeys = Object.keys(status);
  for (const key of Reflect.ownKeys(status)) {
    validateRequirement(
      id,
      KNOWN_STATUS_OUTPUTS.some(port => port === key),
      `output.status.${String(key)} must be a supported field (${KNOWN_STATUS_OUTPUTS.join(', ')})`
    );
  }
  return snapshotConstructionFields(status, [
    ...(enumerableKeys as (keyof NetworkOptimizationStatusValues)[]),
    ...KNOWN_STATUS_OUTPUTS.filter(port => !enumerableKeys.includes(port))
  ]);
}

/** Construction-time props and the selected graph ports. @internal */
export type NetworkTimeRoutingOperationPorts = Readonly<{
  /** Construction-time copy of the caller's props for deferred execution. */
  props: Readonly<NetworkTimeRoutingOperationProps>;
  /** Logical input port to graph value name. */
  inputs: Readonly<Record<string, string>>;
  /** Selected output ports, including their graph value names, formats and lengths. */
  outputs: Readonly<Record<string, GPUContributorOperationOutput>>;
}>;

/** Capture and validate graph port names without applying either backend's limits. @internal */
export function getNetworkTimeRoutingOperationPorts(
  inputProps: NetworkTimeRoutingOperationProps
): NetworkTimeRoutingOperationPorts {
  const inputId = inputProps.id;
  const id = inputId ?? 'network-time-routing';
  const inputOutput = inputProps.output;
  const outputKeys = Object.keys(inputOutput);
  for (const key of outputKeys) {
    if (KNOWN_OUTPUTS.some(port => port === key)) continue;
    validateRequirement(
      id,
      false,
      `output.${key} is not an output of this operation (known: ${KNOWN_OUTPUTS.join(', ')})`
    );
  }
  const settings = snapshotConstructionFields(inputProps, [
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
    'maximumRelaxations'
  ]);
  const output = snapshotConstructionFields(inputOutput, [
    ...(outputKeys as (typeof KNOWN_OUTPUTS)[number][]),
    ...KNOWN_OUTPUTS.filter(port => !outputKeys.includes(port))
  ]);
  const props = Object.freeze({
    ...settings,
    id: inputId,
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
