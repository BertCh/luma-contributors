// luma.gl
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
import type {NetworkTravelTimePercentilesOperationProps} from './gpu-network-travel-time-percentiles-operation';
import {snapshotNetworkTimeRoutingSchedule} from '../network-optimization/network-time-routing-parameters';

const KNOWN_OUTPUTS = ['travelTimes', 'reachedCounts', 'status', 'unrepresentable'] as const;

/** Construction-time props and the selected graph ports. @internal */
export type NetworkTravelTimePercentilesOperationPorts = ReturnType<
  typeof getNetworkTravelTimePercentilesOperationPorts
>;

/** Capture and validate graph port names without applying either backend's limits. @internal */
export function getNetworkTravelTimePercentilesOperationPorts(
  inputProps: NetworkTravelTimePercentilesOperationProps
) {
  const inputId = inputProps.id;
  const id = inputId ?? 'network-travel-time-percentiles';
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
    'initialState',
    'window',
    'vertexCount',
    'departureCount',
    'percentiles',
    'costModel',
    'schedule',
    'maximumRelaxations',
    'samplesPerTransition',
    'waitingPolicy'
  ]);
  const props = Object.freeze({
    ...settings,
    id: inputId,
    schedule:
      settings.schedule === undefined
        ? undefined
        : snapshotNetworkTimeRoutingSchedule(id, settings.schedule),
    percentiles: Object.freeze(Array.from(settings.percentiles)),
    // The two lists together attempt every known key, including the required travelTimes port.
    output: captureConstructionFieldSubset(inputOutput, [
      ...enumerableOutputs,
      ...KNOWN_OUTPUTS.filter(port => !outputKeys.includes(port))
    ]) as Readonly<
      Partial<
        Pick<NetworkTravelTimePercentilesOperationProps['output'], (typeof KNOWN_OUTPUTS)[number]>
      > &
        Pick<
          NetworkTravelTimePercentilesOperationProps['output'],
          Extract<(typeof KNOWN_OUTPUTS)[number], 'travelTimes'>
        >
    >
  });
  const inputs = Object.freeze({
    stateVertices: props.stateVertices,
    transitions: props.transitions,
    costs: props.costs,
    initialState: props.initialState,
    window: props.window
  });
  const {travelTimes, unrepresentable, reachedCounts, status} = props.output;
  const length = props.vertexCount * props.percentiles.length;
  const outputs: Record<string, GPUContributorOperationOutput> = {
    travelTimes: Object.freeze({value: travelTimes, format: 'float32', length})
  };
  if (unrepresentable !== undefined)
    outputs['unrepresentable'] = Object.freeze({value: unrepresentable, format: 'uint32', length});
  if (reachedCounts !== undefined)
    outputs['reachedCounts'] = Object.freeze({
      value: reachedCounts,
      format: 'uint32',
      length: props.vertexCount
    });
  if (status !== undefined)
    outputs['status'] = Object.freeze({
      value: status,
      format: 'uint32',
      length: props.departureCount * 2
    });
  Object.freeze(outputs);
  validateOperationGraphNames(
    id,
    inputs,
    Object.fromEntries(Object.entries(outputs).map(([port, output]) => [port, output.value]))
  );
  return Object.freeze({props, inputs, outputs});
}
