// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getNetworkOptimizationStatusOutputs,
  type NetworkOptimizationStatusValues
} from './network-optimization-status';
import {
  GPUContributorOperation,
  type GPUContributorOperationProps
} from '../../analysis-core/operations/gpu-contributor-operation';
import {
  GPUNetworkFlow,
  validateNetworkFlowOptions,
  type GPUNetworkFlowProps
} from './gpu-network-flow';
import {
  captureConstructionFields,
  captureConstructionFieldSubset
} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateNetworkFlowPathShape, snapshotNetworkFlowPaths} from './network-flow-paths';
import {
  resolveNetworkFlowPathDecomposition,
  snapshotNetworkFlowPathDecomposition
} from './network-flow-path-decomposition-parameters';

/** Shared operation properties, with graph value names replacing packed views. */
export type NetworkFlowOperationProps = Pick<
  GPUNetworkFlowProps,
  | 'id'
  | 'nodeCount'
  | 'solver'
  | 'mode'
  | 'maximumCostPhases'
  | 'maximumAugmentations'
  | 'maximumRelaxationRounds'
  | 'maximumRelabels'
  | 'pathDecomposition'
> & {
  /** Number of original directed edges; zero declares an empty edge-flow output. */
  edgeCount: number;
  /** Number of fixed-width path rows. The reference route accepts 1..1024; the parallel
   * route is bounded by pathCapacity * (nodeCount - 1) and the graph's device binding limit. */
  pathCapacity?: number;
  edges: string;
  capacities: string;
  costs?: string;
  /** Optional CSR connectivity, aligned with the original edge order. Topology weights are
   * unused by the solver; original integral costs remain in costs. */
  topology?: {offsets: string; neighbors: string};
  /** uint32: source, sink, required flow (0xffffffff maximizes). */
  parameters: string;
  output: {
    flow: string;
    cut: string;
    summary: string;
    exactCost?: string;
    paths?: {
      edgeRows: string;
      lengths: string;
      volumes: string;
      status: {
        count: string;
        requiredCount: string;
        overflow: string;
        invalidCount: string;
        converged: string;
        iterationLimitReached: string;
        iterationCount?: string;
      };
    };
    status?: NetworkOptimizationStatusValues;
  };
};

/** Capture the declared shape and named port maps for both operation forms. @internal */
export function snapshotNetworkFlowOperationProps(props: NetworkFlowOperationProps) {
  const snapshot = captureConstructionFields(props, [
    'id',
    'nodeCount',
    'edgeCount',
    'pathCapacity',
    'solver',
    'mode',
    'maximumCostPhases',
    'maximumAugmentations',
    'maximumRelaxationRounds',
    'maximumRelabels',
    'pathDecomposition',
    'edges',
    'capacities',
    'costs',
    'parameters',
    'topology',
    'output'
  ]);
  const output = captureConstructionFields(snapshot.output, [
    'flow',
    'cut',
    'summary',
    'exactCost',
    'paths',
    'status'
  ]);
  const status: Readonly<Record<string, string | undefined>> | undefined = output.status;
  return Object.freeze({
    ...snapshot,
    pathDecomposition: snapshotNetworkFlowPathDecomposition(
      snapshot.id ?? 'network-flow',
      snapshot.pathDecomposition
    ),
    topology:
      snapshot.topology && captureConstructionFields(snapshot.topology, ['offsets', 'neighbors']),
    output: Object.freeze({
      ...output,
      paths: snapshotNetworkFlowPaths(
        output.paths,
        snapshot.id ?? 'network-flow',
        'resource-names'
      ),
      status:
        status &&
        captureConstructionFieldSubset(
          status,
          Array.from(
            new Set([
              ...Object.keys(status),
              'invalidCount',
              'iterationCount',
              'converged',
              'iterationLimitReached'
            ])
          )
        )
    })
  });
}

/** Shared logical ports with backend-specific decomposition budget limits. @internal */
export function getNetworkFlowOperationPorts(
  props: NetworkFlowOperationProps,
  execution: 'cpu' | 'gpu'
): Pick<GPUContributorOperationProps, 'id' | 'inputs' | 'outputs'> {
  const id = props.id ?? 'network-flow';
  validateNetworkFlowOptions(id, props, props.edgeCount, props.costs !== undefined);
  validateRequirement(
    id,
    Boolean(props.output.paths) === (props.pathCapacity !== undefined),
    'pathCapacity and output.paths must be supplied together'
  );
  const pathSchedule = resolveNetworkFlowPathDecomposition(
    id,
    props.nodeCount,
    props.edgeCount,
    props.pathCapacity,
    props.pathDecomposition,
    execution
  );
  if (props.pathCapacity !== undefined && !pathSchedule) {
    validateNetworkFlowPathShape(id, props.nodeCount, props.edgeCount, props.pathCapacity);
  }
  const {output, pathCapacity} = props;
  const {paths} = output;
  const word = (value: string, length = 1) => ({value, format: 'uint32' as const, length});
  return {
    id,
    inputs: {
      edges: props.edges,
      capacities: props.capacities,
      parameters: props.parameters,
      ...(props.costs === undefined ? {} : {costs: props.costs}),
      ...(props.topology
        ? {topologyOffsets: props.topology.offsets, topologyNeighbors: props.topology.neighbors}
        : {})
    },
    outputs: {
      flow: word(output.flow, props.edgeCount),
      cut: word(output.cut, props.nodeCount),
      summary: word(output.summary, 8),
      ...(paths && pathCapacity !== undefined
        ? {
            pathEdgeRows: word(paths.edgeRows, pathCapacity * (props.nodeCount - 1)),
            pathLengths: word(paths.lengths, pathCapacity),
            pathVolumes: word(paths.volumes, pathCapacity),
            pathCount: word(paths.status.count),
            pathRequiredCount: word(paths.status.requiredCount),
            pathOverflow: word(paths.status.overflow),
            pathInvalidCount: word(paths.status.invalidCount),
            pathConverged: word(paths.status.converged),
            pathIterationLimitReached: word(paths.status.iterationLimitReached),
            ...(paths.status.iterationCount === undefined
              ? {}
              : {pathIterationCount: word(paths.status.iterationCount)})
          }
        : {}),
      ...getNetworkOptimizationStatusOutputs(id, output.status),
      ...(output.exactCost === undefined
        ? {}
        : {exactCost: {value: output.exactCost, format: 'uint32x2' as const, length: 1}})
    }
  };
}

/** GPU flow operation. */
export class GPUNetworkFlowOperation extends GPUContributorOperation {
  constructor(props: NetworkFlowOperationProps) {
    props = snapshotNetworkFlowOperationProps(props);
    super({
      ...getNetworkFlowOperationPorts(props, 'gpu'),
      emptyOutputPorts: ['flow'],
      createContributor: getView =>
        new GPUNetworkFlow({
          ...props,
          edges: getView('edges', 'uint32x2'),
          capacities: getView('capacities', 'uint32'),
          parameters: getView('parameters', 'uint32'),
          costs: props.costs === undefined ? undefined : getView('costs', 'uint32'),
          topology: props.topology
            ? {
                offsets: getView('topologyOffsets', 'uint32'),
                neighbors: getView('topologyNeighbors', 'uint32')
              }
            : undefined,
          output: {
            flow: getView<'uint32'>('flow'),
            cut: getView<'uint32'>('cut'),
            summary: getView<'uint32'>('summary'),
            paths: props.output.paths
              ? {
                  edgeRows: getView<'uint32'>('pathEdgeRows'),
                  lengths: getView<'uint32'>('pathLengths'),
                  volumes: getView<'uint32'>('pathVolumes'),
                  status: {
                    count: getView<'uint32'>('pathCount'),
                    requiredCount: getView<'uint32'>('pathRequiredCount'),
                    overflow: getView<'uint32'>('pathOverflow'),
                    invalidCount: getView<'uint32'>('pathInvalidCount'),
                    converged: getView<'uint32'>('pathConverged'),
                    iterationLimitReached: getView<'uint32'>('pathIterationLimitReached'),
                    iterationCount:
                      props.output.paths.status.iterationCount === undefined
                        ? undefined
                        : getView<'uint32'>('pathIterationCount')
                  }
                }
              : undefined,
            status: Object.fromEntries(
              Object.entries(props.output.status ?? {}).flatMap(([name, value]) =>
                value === undefined ? [] : [[name, getView<'uint32'>(name)]]
              )
            ),
            exactCost:
              props.output.exactCost === undefined ? undefined : getView<'uint32x2'>('exactCost')
          }
        })
    });
  }
}
