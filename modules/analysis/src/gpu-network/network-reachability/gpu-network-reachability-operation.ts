// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUContributorOperation,
  type GPUContributorOperationOutput
} from '../../analysis-core/operations/gpu-contributor-operation';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPUNetworkReachability} from './gpu-network-reachability';
import {snapshotNetworkReachabilityConstructionProps} from './network-reachability-construction';
import {
  resolveNetworkRoutingCostPrecision,
  type CPUNetworkRoutingCostPrecision
} from '../../analysis-core/operations/cpu-network-routing';

/** Graph values and explicit output dimensions shared by the GPU and CPU operations. */
export type NetworkReachabilityOperationProps = {
  id?: string;
  nodeCount: number;
  laneCount?: number;
  topology: {offsets: string; neighbors: string; weights: string; nodePositions?: string};
  startNodes: string;
  startCosts?: string;
  startCount?: number | string;
  activeIterations?: string;
  costLimit?: string;
  /** CPU default float64; GPU supports only float32-per-edge (its default). */
  costPrecision?: CPUNetworkRoutingCostPrecision;
  costBreaks?: string;
  costBreakCount?: number;
  maximumIterations?: number;
  localIterations?: number;
  maximumTieIterations?: number;
  output: {
    costs: string;
    predecessors?: string;
    predecessorEdges?: string;
    bands?: string;
    bandCounts?: string;
    unresolvedCount?: string;
    status?: {
      converged?: string;
      iterationCount?: string;
      iterationLimitReached?: string;
      relaxationCount?: string;
      reachedEdgeCount?: string;
    };
  };
};

/** Vector operation form. */
export class GPUNetworkReachabilityOperation extends GPUContributorOperation {
  constructor(props: NetworkReachabilityOperationProps) {
    props = snapshotNetworkReachabilityConstructionProps(props);
    const costPrecision = resolveNetworkRoutingCostPrecision(
      props.id ?? 'network-reachability',
      props.costPrecision === undefined ? 'float32-per-edge' : props.costPrecision
    );
    validateRequirement(
      props.id ?? 'network-reachability',
      costPrecision === 'float32-per-edge',
      `costPrecision must be float32-per-edge on GPU; received ${costPrecision}; use CPUNetworkReachabilityOperation for float64`
    );
    validateRequirement(
      props.id ?? 'network-reachability',
      !props.output.predecessorEdges || Boolean(props.output.predecessors),
      'output.predecessorEdges requires output.predecessors'
    );
    const inputs: Record<string, string> = {
      offsets: props.topology.offsets,
      neighbors: props.topology.neighbors,
      weights: props.topology.weights,
      startNodes: props.startNodes
    };
    if (props.topology.nodePositions !== undefined)
      inputs['nodePositions'] = props.topology.nodePositions;
    for (const port of ['startCosts', 'activeIterations', 'costLimit', 'costBreaks'] as const) {
      if (props[port] !== undefined) inputs[port] = props[port];
    }
    if (typeof props.startCount === 'string') inputs['startCount'] = props.startCount;
    const outputs: Record<string, GPUContributorOperationOutput> = {};
    const length = props.nodeCount * (props.laneCount ?? 1);
    for (const [port, value] of Object.entries({...props.output, ...props.output.status})) {
      if (typeof value !== 'string') continue;
      outputs[port] = {
        value,
        format: port === 'costs' ? 'float32' : 'uint32',
        length: ['costs', 'predecessors', 'predecessorEdges', 'bands'].includes(port)
          ? length
          : port === 'bandCounts'
            ? (props.costBreakCount ?? 0)
            : ['relaxationCount', 'reachedEdgeCount'].includes(port)
              ? 2
              : 1
      };
    }
    super({
      id: props.id ?? 'network-reachability',
      inputs,
      outputs,
      createContributor: getView =>
        new GPUNetworkReachability({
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
          startNodes: getView('startNodes', 'uint32'),
          startCosts: props.startCosts === undefined ? undefined : getView('startCosts', 'float32'),
          startCount:
            typeof props.startCount === 'string'
              ? getView('startCount', 'uint32')
              : props.startCount,
          activeIterations:
            props.activeIterations === undefined
              ? undefined
              : getView('activeIterations', 'uint32'),
          costLimit: props.costLimit === undefined ? undefined : getView('costLimit', 'float32'),
          costBreaks: props.costBreaks === undefined ? undefined : getView('costBreaks', 'float32'),
          laneCount: props.laneCount,
          maximumIterations: props.maximumIterations,
          localIterations: props.localIterations,
          maximumTieIterations: props.maximumTieIterations,
          output: {
            costs: getView<'float32'>('costs'),
            predecessorEdges:
              props.output.predecessorEdges === undefined
                ? undefined
                : getView<'uint32'>('predecessorEdges'),
            predecessors:
              props.output.predecessors === undefined
                ? undefined
                : getView<'uint32'>('predecessors'),
            bands: props.output.bands === undefined ? undefined : getView<'uint32'>('bands'),
            bandCounts:
              props.output.bandCounts === undefined ? undefined : getView<'uint32'>('bandCounts'),
            unresolvedCount:
              props.output.unresolvedCount === undefined
                ? undefined
                : getView<'uint32'>('unresolvedCount'),
            status: Object.fromEntries(
              Object.entries(props.output.status ?? {})
                .filter(([, value]) => value !== undefined)
                .map(([port]) => [port, getView<'uint32'>(port)])
            )
          }
        })
    });
  }
}
