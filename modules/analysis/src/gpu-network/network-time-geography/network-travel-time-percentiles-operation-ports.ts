// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {snapshotConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateOperationGraphNames,
  type GPUContributorOperationOutput
} from '../../analysis-core/operations/gpu-contributor-operation';
import type {NetworkTravelTimePercentilesOperationProps} from './gpu-network-travel-time-percentiles-operation';

const KNOWN_OUTPUTS = ['travelTimes', 'reachedCounts', 'status', 'unrepresentable'] as const;

/** Construction-time props and the selected graph ports. @internal */
export type NetworkTravelTimePercentilesOperationPorts = Readonly<{
  /** Construction-time copy of the caller's props for deferred execution. */
  props: Readonly<NetworkTravelTimePercentilesOperationProps>;
  /** Logical input port to graph value name. */
  inputs: Readonly<Record<string, string>>;
  /** Selected output ports, including their graph value names, formats and lengths. */
  outputs: Readonly<Record<string, GPUContributorOperationOutput>>;
}>;

/** Capture and validate graph port names without applying either backend's limits. @internal */
export function getNetworkTravelTimePercentilesOperationPorts(
  inputProps: NetworkTravelTimePercentilesOperationProps
): NetworkTravelTimePercentilesOperationPorts {
  const inputId = inputProps.id;
  const id = inputId ?? 'network-travel-time-percentiles';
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
    'initialState',
    'window',
    'vertexCount',
    'departureCount',
    'percentiles',
    'costModel',
    'maximumRelaxations',
    'samplesPerTransition',
    'waitingPolicy'
  ]);
  const props = Object.freeze({
    ...settings,
    id: inputId,
    percentiles: Object.freeze(Array.from(settings.percentiles)),
    output: snapshotConstructionFields(inputOutput, [
      ...(outputKeys as (typeof KNOWN_OUTPUTS)[number][]),
      ...KNOWN_OUTPUTS.filter(port => !outputKeys.includes(port))
    ])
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
