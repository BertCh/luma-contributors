// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUContributorOperation,
  type GPUContributorOperationOutput
} from '../../analysis-core/operations/gpu-contributor-operation';
import {GPUAlternativeRoutes, getGPUAlternativeRoutesOutputLayout} from './gpu-alternative-routes';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';

/** Graph-value properties. Route and path padding dimensions are explicit. */
export type AlternativeRoutesOperationProps = {
  id?: string;
  nodeCount: number;
  queryCount: number;
  topology: {offsets: string; neighbors: string; weights: string; nodePositions?: string};
  sources: string;
  targets: string;
  routeCount: number;
  maximumExpansions?: number;
  maximumFrontierSize?: number;
  output: {
    vertices: string;
    edges: string;
    lengths: string;
    costs: string;
    counts: string;
    complete: string;
  };
};
/** Captures the same values for CPU execution and GPU descriptor construction. @internal */
export function snapshotAlternativeRoutesOperationProps(props: AlternativeRoutesOperationProps) {
  const snapshot = captureConstructionFields(props, [
    'id',
    'nodeCount',
    'queryCount',
    'topology',
    'sources',
    'targets',
    'routeCount',
    'maximumExpansions',
    'maximumFrontierSize',
    'output'
  ]);
  return Object.freeze({
    ...snapshot,
    topology: captureConstructionFields(snapshot.topology, [
      'offsets',
      'neighbors',
      'weights',
      'nodePositions'
    ]),
    output: captureConstructionFields(snapshot.output, [
      'vertices',
      'edges',
      'lengths',
      'costs',
      'counts',
      'complete'
    ])
  });
}

/** Vector operation form, retaining the contributor's per-query counts and complete flag. */
export class GPUAlternativeRoutesOperation extends GPUContributorOperation {
  constructor(props: AlternativeRoutesOperationProps) {
    props = snapshotAlternativeRoutesOperationProps(props);
    const id = props.id ?? 'alternative-routes';
    getGPUAlternativeRoutesOutputLayout({
      id,
      nodeCount: props.nodeCount,
      queryCount: props.queryCount,
      routeCount: props.routeCount
    });
    const inputs: Record<string, string> = {
      offsets: props.topology.offsets,
      neighbors: props.topology.neighbors,
      weights: props.topology.weights,
      sources: props.sources,
      targets: props.targets
    };
    if (props.topology.nodePositions !== undefined)
      inputs['nodePositions'] = props.topology.nodePositions;
    const outputs: Record<string, GPUContributorOperationOutput> = {};
    for (const [port, value] of Object.entries(props.output))
      outputs[port] = {
        value,
        format: port === 'costs' ? 'float32' : 'uint32',
        length:
          props.queryCount *
          (['counts', 'complete'].includes(port)
            ? 1
            : props.routeCount * (['vertices', 'edges'].includes(port) ? props.nodeCount : 1))
      };
    super({
      emptyOutputPorts: ['vertices', 'edges', 'lengths', 'costs', 'counts', 'complete'],
      id,
      inputs,
      outputs,
      createContributor: getView =>
        new GPUAlternativeRoutes({
          id: props.id,
          topology: {
            offsets: getView('offsets', 'uint32'),
            neighbors: getView('neighbors', 'uint32'),
            weights: getView('weights', 'float32'),
            nodePositions:
              props.topology.nodePositions === undefined
                ? undefined
                : getView('nodePositions', 'float32x2')
          },
          sources: getView('sources', 'uint32'),
          targets: getView('targets', 'uint32'),
          routeCount: props.routeCount,
          maximumExpansions: props.maximumExpansions,
          maximumFrontierSize: props.maximumFrontierSize,
          output: {
            vertices: getView<'uint32'>('vertices'),
            edges: getView<'uint32'>('edges'),
            lengths: getView<'uint32'>('lengths'),
            costs: getView<'float32'>('costs'),
            counts: getView<'uint32'>('counts'),
            complete: getView<'uint32'>('complete')
          }
        })
    });
  }
}
