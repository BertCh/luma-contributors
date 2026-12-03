// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUContributorOperation,
  validateOperationGraphNames,
  type GPUContributorOperationOutput
} from '../../../analysis-core/operations/gpu-contributor-operation';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {GPUNetworkCirculation} from './gpu-network-circulation';
import {
  NETWORK_CIRCULATION_DEFAULT_ITERATIONS,
  NETWORK_CIRCULATION_ID,
  NETWORK_CIRCULATION_STATUS_FIELDS,
  validateNetworkCirculationShape,
  type GPUNetworkCirculationStatus
} from './network-circulation-parameters';

export type NetworkCirculationOperationProps = {
  id?: string;
  nodeCount: number;
  edgeCount: number;
  maximumIterations?: number;
  edges: string;
  capacities: string;
  costs: string;
  lowerBounds?: string;
  output: {
    flow: string;
    exactCost: string;
    validity: string;
    status: {complete: string} & Partial<Record<keyof GPUNetworkCirculationStatus, string>>;
  };
};

export function getNetworkCirculationOperationPorts(
  originalProps: NetworkCirculationOperationProps,
  gpu: boolean
) {
  const props = captureConstructionFields(originalProps, [
    'id',
    'nodeCount',
    'edgeCount',
    'maximumIterations',
    'edges',
    'capacities',
    'costs',
    'lowerBounds',
    'output'
  ]);
  const id = props.id ?? NETWORK_CIRCULATION_ID;
  validateRequirement(
    id,
    Boolean(props.output),
    'output must include flow, exactCost, validity and status'
  );
  const output = captureConstructionFields(props.output, [
    'flow',
    'exactCost',
    'validity',
    'status'
  ]);
  validateRequirement(id, Boolean(output.status), 'output.status must include complete');
  const status = captureWritableStatusFields(
    id,
    output.status,
    NETWORK_CIRCULATION_STATUS_FIELDS,
    'output.status',
    'resource-names'
  );
  validateRequirement(
    id,
    typeof status.complete === 'string' && status.complete.length > 0,
    'output.status.complete must be a non-empty graph value name'
  );
  const maximumIterations = props.maximumIterations ?? NETWORK_CIRCULATION_DEFAULT_ITERATIONS;
  validateNetworkCirculationShape(
    id,
    props.nodeCount,
    props.edgeCount,
    maximumIterations,
    'edgeCount',
    gpu
  );

  const inputs: Record<string, string> = {
    edges: props.edges,
    capacities: props.capacities,
    costs: props.costs
  };
  if (props.lowerBounds !== undefined) inputs['lowerBounds'] = props.lowerBounds;

  const outputs: Record<string, GPUContributorOperationOutput> = {
    flow: {value: output.flow, format: 'uint32', length: props.edgeCount},
    exactCost: {value: output.exactCost, format: 'uint32x2', length: 1},
    validity: {value: output.validity, format: 'uint32', length: 1}
  };
  for (const name of NETWORK_CIRCULATION_STATUS_FIELDS) {
    const value = status[name];
    if (value !== undefined) outputs[name] = {value, format: 'uint32', length: 1};
  }
  // The CPU twin also uses these descriptors, so validate before keying outputs by value name.
  if (!gpu) {
    validateOperationGraphNames(
      id,
      inputs,
      Object.fromEntries(
        Object.entries(outputs).map(([port, descriptor]) => [port, descriptor.value])
      )
    );
  }
  return {
    id,
    nodeCount: props.nodeCount,
    edgeCount: props.edgeCount,
    maximumIterations,
    inputs,
    outputs
  };
}

/** Graph operation for GPU-resident integral circulation. */
export class GPUNetworkCirculationOperation extends GPUContributorOperation {
  constructor(props: NetworkCirculationOperationProps) {
    const {id, nodeCount, maximumIterations, inputs, outputs} = getNetworkCirculationOperationPorts(
      props,
      true
    );
    super({
      id,
      inputs,
      outputs,
      emptyOutputPorts: ['flow'],
      createContributor: getView =>
        new GPUNetworkCirculation({
          id,
          nodeCount,
          maximumIterations,
          edges: getView('edges', 'uint32x2'),
          capacities: getView('capacities', 'uint32'),
          costs: getView('costs', 'sint32'),
          lowerBounds:
            inputs['lowerBounds'] === undefined ? undefined : getView('lowerBounds', 'uint32'),
          output: {
            flow: getView<'uint32'>('flow'),
            exactCost: getView<'uint32x2'>('exactCost'),
            validity: getView<'uint32'>('validity'),
            status: {
              complete: getView<'uint32'>('complete'),
              ...Object.fromEntries(
                NETWORK_CIRCULATION_STATUS_FIELDS.filter(
                  name => name !== 'complete' && outputs[name] !== undefined
                ).map(name => [name, getView<'uint32'>(name)])
              )
            }
          }
        })
    });
  }
}
