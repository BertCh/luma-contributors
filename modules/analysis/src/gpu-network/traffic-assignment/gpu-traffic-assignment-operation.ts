// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  GPUContributorOperation,
  validateOperationGraphNames,
  type GPUContributorOperationOutput
} from '../../analysis-core/operations/gpu-contributor-operation';
import {GPUTrafficAssignment} from './gpu-traffic-assignment';
import {
  TRAFFIC_ASSIGNMENT_ID,
  TRAFFIC_ASSIGNMENT_MAXIMUM_EDGE_COUNT,
  TRAFFIC_ASSIGNMENT_MAXIMUM_PATH_LENGTH,
  TRAFFIC_ASSIGNMENT_STATUS_FIELDS,
  type GPUTrafficAssignmentProps,
  type GPUTrafficAssignmentStatus
} from './traffic-assignment-parameters';
import {
  GPU_NETWORK_REACHABILITY_MAXIMUM_ITERATIONS,
  GPU_NETWORK_REACHABILITY_MAXIMUM_LOCAL_ITERATIONS,
  GPU_NETWORK_REACHABILITY_MAXIMUM_TIE_ITERATIONS
} from '../network-reachability/index';

export type TrafficAssignmentOperationProps = Pick<
  GPUTrafficAssignmentProps,
  'id' | 'maximumIterations' | 'maximumTieIterations' | 'localIterations' | 'maximumPathLength'
> & {
  nodeCount: number;
  edgeCount: number;
  topology: {offsets: string; neighbors: string; weights: string};
  originNodes: string;
  origins: string;
  destinations: string;
  flows: string;
  output: {
    edgeVolumes: string;
    totalLoadedDemand: string;
    unreachableDemand: string;
    unresolvedDemand: string;
    status: Record<keyof GPUTrafficAssignmentStatus, string>;
  };
};

/** Shared graph-value declarations for the CPU and GPU forms. @internal */
export function getTrafficAssignmentOperationPorts(
  originalProps: TrafficAssignmentOperationProps,
  gpu: boolean
) {
  const props = captureConstructionFields(originalProps, [
    'id',
    'nodeCount',
    'edgeCount',
    'maximumIterations',
    'maximumTieIterations',
    'localIterations',
    'maximumPathLength',
    'originNodes',
    'origins',
    'destinations',
    'flows'
  ]);
  const id = props.id ?? TRAFFIC_ASSIGNMENT_ID;
  const topology = originalProps.topology;
  const output = originalProps.output;
  validateRequirement(id, Boolean(topology), 'topology must name offsets, neighbors and weights');
  validateRequirement(id, Boolean(output), 'output must name the four volume views and status');
  const status = output.status;
  validateRequirement(id, Boolean(status), 'output.status must name six scalar views');
  const statusNames = captureWritableStatusFields(
    id,
    status,
    TRAFFIC_ASSIGNMENT_STATUS_FIELDS,
    'output.status',
    'resource-names'
  );
  validateCapacity(id, 'nodeCount', props.nodeCount, 1, 0xfffffffe);
  validateCapacity(
    id,
    'edgeCount',
    props.edgeCount,
    0,
    gpu ? TRAFFIC_ASSIGNMENT_MAXIMUM_EDGE_COUNT : undefined
  );
  const budgets = [
    ['maximumIterations', 1, GPU_NETWORK_REACHABILITY_MAXIMUM_ITERATIONS],
    ['maximumTieIterations', 1, GPU_NETWORK_REACHABILITY_MAXIMUM_TIE_ITERATIONS],
    ['localIterations', 1, GPU_NETWORK_REACHABILITY_MAXIMUM_LOCAL_ITERATIONS],
    ['maximumPathLength', 0, TRAFFIC_ASSIGNMENT_MAXIMUM_PATH_LENGTH]
  ] as const;
  for (const [name, minimum, maximum] of budgets) {
    const value = props[name];
    if (value !== undefined) validateCapacity(id, name, value, minimum, gpu ? maximum : undefined);
  }

  const inputs = {
    offsets: topology.offsets,
    neighbors: topology.neighbors,
    weights: topology.weights,
    originNodes: props.originNodes,
    origins: props.origins,
    destinations: props.destinations,
    flows: props.flows
  };
  const outputs: Record<string, GPUContributorOperationOutput> = {
    edgeVolumes: {value: output.edgeVolumes, format: 'float32', length: props.edgeCount},
    totalLoadedDemand: {value: output.totalLoadedDemand, format: 'float32', length: 1},
    unreachableDemand: {value: output.unreachableDemand, format: 'float32', length: 1},
    unresolvedDemand: {value: output.unresolvedDemand, format: 'float32', length: 1}
  };
  for (const name of TRAFFIC_ASSIGNMENT_STATUS_FIELDS) {
    outputs[name] = {value: statusNames[name], format: 'uint32', length: 1};
  }
  if (!gpu) {
    validateOperationGraphNames(
      id,
      inputs,
      Object.fromEntries(
        Object.entries(outputs).map(([name, descriptor]) => [name, descriptor.value])
      )
    );
  }
  return {id, props, inputs, outputs};
}

/** Graph-value form of fixed-cost traffic assignment. */
export class GPUTrafficAssignmentOperation extends GPUContributorOperation {
  constructor(originalProps: TrafficAssignmentOperationProps) {
    const {id, props, inputs, outputs} = getTrafficAssignmentOperationPorts(originalProps, true);
    super({
      id,
      inputs,
      outputs,
      emptyOutputPorts: ['edgeVolumes'],
      createContributor: getView => {
        const offsets = getView('offsets', 'uint32');
        const neighbors = getView('neighbors', 'uint32');
        validateViewLength(id, 'topology.offsets', offsets, props.nodeCount + 1, 'nodeCount + 1');
        validateViewLength(id, 'topology.neighbors', neighbors, props.edgeCount, 'edgeCount');
        return new GPUTrafficAssignment({
          id,
          topology: {offsets, neighbors, weights: getView('weights', 'float32')},
          originNodes: getView('originNodes', 'uint32'),
          origins: getView('origins', 'uint32'),
          destinations: getView('destinations', 'uint32'),
          flows: getView('flows', 'float32'),
          maximumIterations: props.maximumIterations,
          maximumTieIterations: props.maximumTieIterations,
          localIterations: props.localIterations,
          maximumPathLength: props.maximumPathLength,
          output: {
            edgeVolumes: getView<'float32'>('edgeVolumes'),
            totalLoadedDemand: getView<'float32'>('totalLoadedDemand'),
            unreachableDemand: getView<'float32'>('unreachableDemand'),
            unresolvedDemand: getView<'float32'>('unresolvedDemand'),
            status: {
              complete: getView<'uint32'>('complete'),
              converged: getView<'uint32'>('converged'),
              iterationLimitReached: getView<'uint32'>('iterationLimitReached'),
              invalidCount: getView<'uint32'>('invalidCount'),
              unresolvedCount: getView<'uint32'>('unresolvedCount'),
              numericalOverflow: getView<'uint32'>('numericalOverflow')
            }
          }
        });
      }
    });
  }
}
