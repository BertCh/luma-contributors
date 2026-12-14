// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {
  GPUNetworkAdjacency,
  GPUNetworkTopology
} from '../../analysis-core/contracts/network-topology';
import type {GPUStatusScalar} from '../../analysis-core/contracts/status';
import {validateCapacity} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Caps fixed-capacity scratch and the quotient's per-node accumulators. */
export const GPU_GRAPH_COARSENING_MAXIMUM_NODE_COUNT = 2 ** 20;
/** Caps fixed-capacity scratch and the published quotient sort. */
export const GPU_GRAPH_COARSENING_MAXIMUM_EDGE_CAPACITY = 2 ** 20;
/** Caps the number of statically declared quotient sorts and caller-owned levels. */
export const GPU_GRAPH_COARSENING_MAXIMUM_ITERATIONS = 32;
/** Caps the number of statically declared proposal rounds per attempted level. */
export const GPU_GRAPH_COARSENING_MAXIMUM_MATCHING_ITERATIONS = 32;
export const GPU_GRAPH_COARSENING_DEFAULT_MATCHING_ITERATIONS = 16;
/** Bounds the quotient's per-row work and the first-level reciprocal edge lookup. */
export const GPU_GRAPH_COARSENING_MAXIMUM_ROW_SLOT_COUNT = 256;
/** Leaves float32 headroom for a sum over the entire permitted graph and upward rounding. */
export const GPU_GRAPH_COARSENING_MAXIMUM_INPUT_WEIGHT = 2 ** 96;
/** Smallest supported positive input, so the path-bound arithmetic does not rely on subnormals. */
export const GPU_GRAPH_COARSENING_MINIMUM_POSITIVE_INPUT_WEIGHT = 2 ** -126;

export type GPUGraphCoarseningProps = {
  /** Defaults to 'graph-coarsening'. */
  id?: string;
  /**
   * Explicitly sized CSR. The directed arcs of an undirected network are stored reciprocally.
   * An edge to a node outside the topology is a dead slot. Slots at or after the terminal offset
   * are padding. Live weights are nonnegative costs and matching strengths. Omission means one.
   */
  topology: Omit<GPUNetworkAdjacency, 'nodePositions'>;
  /** Nonnegative node mass. Omission means one per original node. */
  nodeWeights?: GraphDataView<'float32'>;
  /** Integer in [1, node count], or one uint32 parameter row with that value on each encoding. */
  targetNodeCount: number | GraphDataView<'uint32'>;
  /** Contraction level budget. Must equal output.levels.length. */
  maximumIterations: number;
  /** Proposal round budget per level. Defaults to 16. */
  maximumMatchingIterations?: number;
  output: GPUGraphCoarseningOutput;
};

export type GPUGraphCoarseningLevel = {
  /**
   * CSR of the directed quotient. Rows use dense IDs ordered by increasing representative ID.
   * Offsets have original node count + 1 rows, repeating the terminal offset after nodeCount.
   * Neighbors and summed weights have the original topology's slot capacity, with neighbors
   * strictly increasing within each live row. The sum uses the GPUNetworkCoarsening fixed-point
   * scale over crossing slots. Addends up to half its quantization step may round to zero.
   * Pass this view with nodeMask to CSR consumers that accept a mask.
   */
  topology: Omit<GPUNetworkTopology, 'nodePositions'>;
  /** Nonzero exactly on the published level's live node prefix. */
  nodeMask: GraphDataView<'uint32'>;
  /** Previous-level node to this level's dense ID, with 0xffffffff outside the previous live prefix. */
  fineToCoarse: GraphDataView<'uint32'>;
  /** Sum of previous-level node masses. Read [0, nodeCount). */
  nodeWeights: GraphDataView<'float32'>;
  /** Minimum original crossing cost represented by each live quotient arc. Read [0, edgeCount). */
  edgeMinimum: GraphDataView<'float32'>;
  /** Maximum original crossing cost represented by each live quotient arc. Read [0, edgeCount). */
  edgeMaximum: GraphDataView<'float32'>;
  /** Upper bound for travel between any ordered pair of original nodes inside each live group. */
  diameterUpperBound: GraphDataView<'float32'>;
  /** Number of live nodes, or zero for an unpublished level. */
  nodeCount: GPUStatusScalar;
  /** Number of live directed arcs, or zero for an unpublished level. */
  edgeCount: GPUStatusScalar;
};

export type GPUGraphCoarseningStatus = {
  /** Number of published contraction levels. The original topology is external to this prefix. */
  count: GPUStatusScalar;
  /** Contraction levels attempted, including a final stalled or matching-budget-limited level. */
  iterationCount: GPUStatusScalar;
  /** One when a valid input has reached targetNodeCount. */
  converged: GPUStatusScalar;
  /** One after exhausting either budget before reaching the target or stalling. */
  iterationLimitReached: GPUStatusScalar;
  /** One when an attempted source row exceeds the limit of 256 CSR slots. */
  candidateOverflow: GPUStatusScalar;
  /** Number of malformed offset, live weight, node weight or runtime parameter rows. */
  invalidCount: GPUStatusScalar;
  /** One when the valid hierarchy reaches the target size. Published levels are lossless quotients. */
  complete: GPUStatusScalar;
};

export type GPUGraphCoarseningOutput = {
  /**
   * Exactly maximumIterations caller-owned levels. Read array contents only for the status.count
   * prefix. Both scalar counts are zero on unused levels on every encoding.
   */
  levels: readonly GPUGraphCoarseningLevel[];
  status: GPUGraphCoarseningStatus;
};

export const GRAPH_COARSENING_STATUS_FIELDS = [
  'count',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'candidateOverflow',
  'invalidCount',
  'complete'
] as const;

/** Validates and packs the optional host representation of the single runtime target word. */
export function getGPUGraphCoarseningParameterValues(
  id: string,
  targetNodeCount: number,
  nodeCount: number
): Uint32Array {
  validateCapacity(id, 'targetNodeCount', targetNodeCount, 1, nodeCount);
  return Uint32Array.of(targetNodeCount);
}
