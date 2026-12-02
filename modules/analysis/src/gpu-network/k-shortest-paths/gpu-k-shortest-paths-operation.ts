// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateRequirement} from '../../analysis-core/kernels/analysis-validation-error';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  GPUContributorOperation,
  type GPUContributorOperationOutput
} from '../../analysis-core/operations/gpu-contributor-operation';
import {GPUKShortestPaths, type GPUKShortestPathsProps} from './gpu-k-shortest-paths';
import {getGPUKShortestPathsOutputLayout} from './k-shortest-paths-output';

/** Graph-value form of GPUKShortestPaths. counts has queryCount rows; status names map to batch scalars. */
export type KShortestPathsOperationProps = Omit<
  GPUKShortestPathsProps,
  'topology' | 'sources' | 'targets' | 'output'
> & {
  queryCount: number;
  topology: {offsets: string; neighbors: string; weights: string; nodePositions?: string};
  sources: string;
  targets: string;
  output: {
    vertices: string;
    edges: string;
    lengths: string;
    costs: string;
    counts: string;
    status: {
      converged: string;
      iterationLimitReached: string;
      candidateOverflow: string;
      iterationCount: string;
    };
  };
};

/** Vector graph operation. */
export class GPUKShortestPathsOperation extends GPUContributorOperation {
  constructor(props: KShortestPathsOperationProps) {
    const id = props.id ?? 'k-shortest-paths';
    const queryCount = props.queryCount;
    const routeCount = props.routeCount;
    const maximumPathLength = props.maximumPathLength ?? 64;
    const candidateCapacity = props.candidateCapacity;
    const maximumIterations = props.maximumIterations;
    const {offsets, neighbors, weights, nodePositions} = props.topology;
    const outputs: Record<string, GPUContributorOperationOutput> = {};
    const {status: statusLayout, ...columnLayout} = getGPUKShortestPathsOutputLayout({
      id,
      queryCount,
      routeCount,
      maximumPathLength
    });
    const {output} = props;
    const {status} = output;
    validateRequirement(
      id,
      status !== null && typeof status === 'object',
      'output.status must contain the required status names'
    );
    const statusNames = captureWritableStatusFields(
      id,
      status,
      ['converged', 'iterationLimitReached', 'candidateOverflow', 'iterationCount'],
      'output.status',
      'resource-names'
    );
    const outputByName = {
      ...captureConstructionFields(output, ['vertices', 'edges', 'lengths', 'costs', 'counts']),
      ...statusNames
    };
    for (const [port, descriptor] of Object.entries({...columnLayout, ...statusLayout})) {
      outputs[port] = {
        value: outputByName[port as keyof typeof outputByName] as string,
        ...descriptor
      };
    }
    super({
      emptyOutputPorts: ['vertices', 'edges', 'lengths', 'costs', 'counts'],
      id,
      inputs: {
        offsets,
        neighbors,
        weights,
        ...(nodePositions === undefined ? {} : {nodePositions}),
        sources: props.sources,
        targets: props.targets
      },
      outputs,
      createContributor: getView =>
        new GPUKShortestPaths({
          id,
          routeCount,
          maximumPathLength,
          candidateCapacity,
          maximumIterations,
          topology: {
            offsets: getView('offsets', 'uint32'),
            neighbors: getView('neighbors', 'uint32'),
            weights: getView('weights', 'float32'),
            nodePositions:
              nodePositions === undefined ? undefined : getView('nodePositions', 'float32x2')
          },
          sources: getView('sources', 'uint32'),
          targets: getView('targets', 'uint32'),
          output: {
            vertices: getView<'uint32'>('vertices'),
            edges: getView<'uint32'>('edges'),
            lengths: getView<'uint32'>('lengths'),
            costs: getView<'float32'>('costs'),
            counts: getView<'uint32'>('counts'),
            status: {
              converged: getView<'uint32'>('converged'),
              iterationLimitReached: getView<'uint32'>('iterationLimitReached'),
              candidateOverflow: getView<'uint32'>('candidateOverflow'),
              iterationCount: getView<'uint32'>('iterationCount')
            }
          }
        })
    });
  }
}
