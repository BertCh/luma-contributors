// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUNetworkTopology} from '../../../analysis-core/contracts/network-topology';
import type {GPUBoundedResultStatusPort} from '../../../analysis-core/contracts/status';
import {validateFiniteNumber} from '../../../analysis-core/kernels/gpu-contributor-utils';

export const DELTA_STEPPING_ROUTING_ID = 'network-delta-stepping-routing';
/** Keeps bucket classification within a 24-bit quotient, with one additional overflow value. */
export const MAXIMUM_DELTA_STEPPING_BUCKET_COUNT = 2 ** 24;
/** Bounds the unrolled distance and path command sequences independently. */
export const MAXIMUM_DELTA_STEPPING_ITERATIONS = 1024;
export const DEFAULT_DELTA_STEPPING_ITERATIONS = 64;
/** Bounds the upstream segmented reduction dispatch as well as batch control storage. */
export const MAXIMUM_DELTA_STEPPING_SOURCE_COUNT = 65536;
/** Four scratch words per source/vertex row must be indexable in uint32, including padding. */
export const MAXIMUM_DELTA_STEPPING_VERTEX_ROWS = 0x3fffffff;
/** Three scratch words per CSR slot must be indexable in uint32. */
export const MAXIMUM_DELTA_STEPPING_EDGE_COUNT = Math.floor(0xffffffff / 3);
/** Bounds the linear shader index, including the rounded final workgroup. */
export const MAXIMUM_DELTA_STEPPING_EDGE_ROWS = 0x7fffffff;

export const DELTA_STEPPING_STATUS_FIELDS = [
  'complete',
  'converged',
  'iterationCount',
  'iterationLimitReached',
  'candidateOverflow',
  'invalidCount'
] as const satisfies readonly (keyof GPUBoundedResultStatusPort)[];

/** Packed routing codes, preserving point routing's established 0, 1 and 2 words. */
export const GPU_NETWORK_DELTA_STEPPING_ROUTING_STATUS_CODE = {
  complete: 0,
  invalid: 1,
  iterationLimitReached: 2,
  bucketOverflow: 3
} as const;

export type GPUNetworkDeltaSteppingRoutingStatus = Required<
  Pick<GPUBoundedResultStatusPort, 'complete' | 'iterationLimitReached' | 'candidateOverflow'>
> &
  Pick<GPUBoundedResultStatusPort, 'converged' | 'iterationCount' | 'invalidCount'>;

export type GPUNetworkDeltaSteppingRoutingOutput = {
  /** Float32 distance at sourceRow * nodeCount + node. Positive infinity is the missing value. */
  costs: GraphDataView<'float32'>;
  /** Original incoming CSR slot at the same row. 0xffffffff marks the root or no certified path. */
  predecessorEdges: GraphDataView<'uint32'>;
  /**
   * One code per source row: 0 complete (including unreachable nodes), 1 invalid input or
   * arithmetic overflow, 2 iteration exhaustion, 3 bucket range overflow. When several
   * conditions apply, code 1 takes precedence over 3, and 3 over 2.
   */
  routingStatus: GraphDataView<'uint32'>;
  /**
   * Aggregate scalar diagnostics. complete/converged certify all source rows;
   * iterationCount counts dispatched distance phases plus dispatched path waves across the batch.
   * invalidCount counts rows with code 1, including every row when shared inputs are invalid.
   */
  status: GPUNetworkDeltaSteppingRoutingStatus;
};

export type GPUNetworkDeltaSteppingRoutingProps = {
  id?: string;
  /** Explicitly sized directed CSR. Status-bearing topology requires a status-aware handoff. */
  topology: Pick<GPUNetworkTopology, 'offsets' | 'neighbors' | 'weights'> & {status?: never};
  /** Each row starts its own search. Duplicate source IDs are allowed. */
  sources: GraphDataView<'uint32'>;
  /** One positive normal float32 delta in cost units. Use getGPUNetworkDeltaSteppingRoutingParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Number of supported bucket indices, starting at zero. Empty buckets require no rounds. */
  bucketCount: number;
  /** Separate limits of this many distance phases and tight-edge path waves. Default 64. */
  maximumIterations?: number;
  output: GPUNetworkDeltaSteppingRoutingOutput;
};

/** Pack delta for a one-row float32 GPUParameterBuffer. */
export function getGPUNetworkDeltaSteppingRoutingParameterValues(delta: number): Float32Array {
  validateFiniteNumber(DELTA_STEPPING_ROUTING_ID, 'delta', delta, 2 ** -126, 2 ** 128 - 2 ** 104);
  return Float32Array.of(delta);
}
