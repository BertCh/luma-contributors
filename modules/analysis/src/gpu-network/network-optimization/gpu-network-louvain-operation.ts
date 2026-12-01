// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  GPUContributorOperation,
  type GPUContributorOperationProps
} from '../../analysis-core/operations/gpu-contributor-operation';
import {GPUNetworkLouvain, type GPUNetworkLouvainProps} from './gpu-network-louvain';

/** Shared operation properties: graph value names in place of packed views. */
export type NetworkLouvainOperationProps = Pick<
  GPUNetworkLouvainProps,
  'id' | 'nodeCount' | 'directed' | 'seed' | 'maximumLevels' | 'maximumIterations'
> & {
  /** float32: resolution and minimum modularity improvement. */
  parameters: string;
  output: {
    communities: string;
    objectiveTrace: string;
    summary: string;
    status?: {
      iterationCount?: string;
      converged?: string;
      iterationLimitReached?: string;
      invalidCount?: string;
      approximation?: string;
    };
  };
} & (
    | {weights: string; topology?: never}
    | {weights?: never; topology: {offsets: string; neighbors: string; weights: string}}
  );

/** @internal Resolve the shared defaults and trace shape, leaving backend caps to the caller. */
export function resolveNetworkLouvainBudgets(
  options: Pick<NetworkLouvainOperationProps, 'maximumLevels' | 'maximumIterations'>
) {
  const maximumLevels = options.maximumLevels ?? 8;
  const maximumIterations = options.maximumIterations ?? 16;
  return {maximumLevels, maximumIterations, traceLength: 1 + maximumLevels * maximumIterations};
}

/** @internal Capture the graph definition and the settings used by both execution paths. */
export function getNetworkLouvainOperationPlan(props: NetworkLouvainOperationProps) {
  const captured = captureConstructionFields(props, [
    'id',
    'nodeCount',
    'directed',
    'seed',
    'maximumLevels',
    'maximumIterations',
    'topology',
    'weights',
    'parameters',
    'output'
  ]);
  const {id, nodeCount, directed, seed, topology, weights, parameters, output} = captured;
  const options = {nodeCount, directed, seed};
  const budgets = resolveNetworkLouvainBudgets(captured);
  const usesTopology = Boolean(topology);
  // An optional status port present with value undefined is absent (NET-114).
  const statusNames = Object.entries(output.status ?? {}).filter(
    (entry): entry is [string, string] => entry[1] !== undefined
  );
  const definition: GPUContributorOperationProps = {
    id: id ?? 'network-louvain',
    inputs: {
      ...(topology
        ? {
            offsets: topology.offsets,
            neighbors: topology.neighbors,
            weights: topology.weights
          }
        : {weights: weights!}),
      parameters
    },
    outputs: {
      communities: {value: output.communities, format: 'uint32', length: nodeCount},
      objectiveTrace: {
        value: output.objectiveTrace,
        format: 'float32',
        length: budgets.traceLength
      },
      summary: {value: output.summary, format: 'uint32', length: 4},
      ...Object.fromEntries(
        statusNames.map(([name, value]) => [name, {value, format: 'uint32' as const, length: 1}])
      )
    },
    createContributor: getView =>
      new GPUNetworkLouvain({
        id,
        ...options,
        maximumLevels: budgets.maximumLevels,
        maximumIterations: budgets.maximumIterations,
        ...(usesTopology
          ? {
              topology: {
                offsets: getView('offsets', 'uint32'),
                neighbors: getView('neighbors', 'uint32'),
                weights: getView('weights', 'float32')
              },
              weights: undefined
            }
          : {weights: getView('weights', 'float32'), topology: undefined}),
        parameters: getView('parameters', 'float32'),
        output: {
          communities: getView<'uint32'>('communities'),
          objectiveTrace: getView<'float32'>('objectiveTrace'),
          summary: getView<'uint32'>('summary'),
          status: Object.fromEntries(statusNames.map(([name]) => [name, getView<'uint32'>(name)]))
        }
      })
  };
  return {definition, options, budgets, usesTopology};
}

/** GPU Louvain operation. */
export class GPUNetworkLouvainOperation extends GPUContributorOperation {
  constructor(props: NetworkLouvainOperationProps) {
    super(getNetworkLouvainOperationPlan(props).definition);
  }
}
