// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort,
  GPUIterationStatusPort
} from '../../../analysis-core/contracts/status';
import {validateCapacity} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {
  NETWORK_FLOW_MAXIMUM_UNIT_COST,
  NETWORK_FLOW_REFERENCE_MAXIMUM_EDGE_COUNT,
  NETWORK_FLOW_REFERENCE_MAXIMUM_NODE_COUNT,
  NETWORK_FLOW_REFERENCE_MAXIMUM_TOTAL_CAPACITY
} from '../network-flow-limits';

export type GPUNetworkCirculationStatus = Required<GPUCompletenessStatusPort> &
  GPUInvalidStatusPort &
  GPUIterationStatusPort;

export type GPUNetworkCirculationOutput = {
  /** One amount per original directed edge, including its lower bound. */
  flow: GraphDataView<'uint32'>;
  /** One signed two's-complement 64-bit objective, as [low32, high32]. */
  exactCost: GraphDataView<'uint32x2'>;
  /** One when the published flow satisfies all bounds and conserves flow. */
  validity: GraphDataView<'uint32'>;
  /** Scalars. complete and converged include a proof of infeasibility. */
  status: GPUNetworkCirculationStatus;
};

export type GPUNetworkCirculationProps = {
  id?: string;
  nodeCount: number;
  /** Packed (tail, head) pairs in original row order. Self-loops are allowed. */
  edges: GraphDataView<'uint32x2'>;
  /** Inclusive upper bound on each edge. */
  capacities: GraphDataView<'uint32'>;
  /** Signed cost per unit of flow. */
  costs: GraphDataView<'sint32'>;
  /** Inclusive lower bound on each edge. Omit for zero lower bounds. */
  lowerBounds?: GraphDataView<'uint32'>;
  /** Shared budget for feasibility paths and negative-cycle cancellations, default 64. */
  maximumIterations?: number;
  output: GPUNetworkCirculationOutput;
};

export const NETWORK_CIRCULATION_ID = 'network-circulation';
export const NETWORK_CIRCULATION_STATUS_FIELDS = [
  'complete',
  'invalidCount',
  'iterationCount',
  'converged',
  'iterationLimitReached'
] as const satisfies readonly (keyof GPUNetworkCirculationStatus)[];

export const NETWORK_CIRCULATION_MAXIMUM_NODE_COUNT = NETWORK_FLOW_REFERENCE_MAXIMUM_NODE_COUNT;
export const NETWORK_CIRCULATION_MAXIMUM_EDGE_COUNT = NETWORK_FLOW_REFERENCE_MAXIMUM_EDGE_COUNT;
export const NETWORK_CIRCULATION_MAXIMUM_TOTAL_CAPACITY =
  NETWORK_FLOW_REFERENCE_MAXIMUM_TOTAL_CAPACITY;
export const NETWORK_CIRCULATION_MAXIMUM_UNIT_COST = NETWORK_FLOW_MAXIMUM_UNIT_COST;
/** Bounds the number of serial searches scheduled on the GPU. */
export const NETWORK_CIRCULATION_MAXIMUM_ITERATIONS = 256;
export const NETWORK_CIRCULATION_DEFAULT_ITERATIONS = 64;

export function validateNetworkCirculationShape(
  id: string,
  nodeCount: number,
  edgeCount: number,
  maximumIterations: number,
  edgeCountName: string,
  gpu: boolean
): void {
  validateCapacity(
    id,
    'nodeCount',
    nodeCount,
    1,
    gpu ? NETWORK_CIRCULATION_MAXIMUM_NODE_COUNT : undefined
  );
  validateCapacity(
    id,
    edgeCountName,
    edgeCount,
    0,
    gpu ? NETWORK_CIRCULATION_MAXIMUM_EDGE_COUNT : undefined
  );
  validateCapacity(
    id,
    'maximumIterations',
    maximumIterations,
    0,
    gpu ? NETWORK_CIRCULATION_MAXIMUM_ITERATIONS : undefined
  );
}
