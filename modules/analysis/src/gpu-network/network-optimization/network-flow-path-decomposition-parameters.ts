// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  GPU_MAXIMUM_COMMAND_NODE_COUNT,
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

/** Compile-time budgets for opt-in parallel decomposition of the final edge flow. */
export type GPUNetworkFlowPathDecompositionOptions = {
  /** Maximum bottleneck paths extracted, including those past output capacity. Defaults to 8,
   * or the edge count if smaller. Zero publishes an empty prefix. */
  maximumIterations?: number;
  /** Maximum BFS hops per extraction. Defaults to min(nodeCount - 1, 128). */
  maximumSearchDepth?: number;
};

/** Dense output slots are limited to 128 MiB before device and alignment checks. */
const NETWORK_FLOW_PARALLEL_MAXIMUM_PATH_SLOTS = 33_554_432;
/** The GPU declares up to three commands per BFS hop. The command budget also applies. */
const MAXIMUM_PATH_SEARCH_DEPTH = 8192;
const DEFAULT_PATH_SEARCH_DEPTH = 128;
const DEFAULT_PATH_ITERATIONS = 8;

/** @internal */
export function snapshotNetworkFlowPathDecomposition(
  id: string,
  options?: GPUNetworkFlowPathDecompositionOptions
): Readonly<GPUNetworkFlowPathDecompositionOptions> | undefined {
  if (options === undefined) return undefined;
  validateRequirement(
    id,
    options !== null && typeof options === 'object' && !Array.isArray(options),
    'pathDecomposition must be an options object'
  );
  return captureConstructionFields(options, ['maximumIterations', 'maximumSearchDepth']);
}

/** @internal */
export function resolveNetworkFlowPathDecomposition(
  id: string,
  nodeCount: number,
  edgeCount: number,
  pathCapacity: number | undefined,
  options?: GPUNetworkFlowPathDecompositionOptions,
  execution: 'gpu' | 'cpu' = 'gpu'
) {
  if (options === undefined) return undefined;
  validateRequirement(id, pathCapacity !== undefined, 'pathDecomposition requires output.paths');
  validateCapacity(id, 'nodeCount', nodeCount, 2);
  const maximumIterations =
    options.maximumIterations === undefined ? DEFAULT_PATH_ITERATIONS : options.maximumIterations;
  const maximumSearchDepth =
    options.maximumSearchDepth === undefined
      ? Math.min(nodeCount - 1, DEFAULT_PATH_SEARCH_DEPTH)
      : options.maximumSearchDepth;
  validateCapacity(
    id,
    'pathDecomposition.maximumIterations',
    maximumIterations,
    0,
    execution === 'gpu' ? GPU_MAXIMUM_COMMAND_NODE_COUNT : Number.MAX_SAFE_INTEGER
  );
  validateCapacity(
    id,
    'pathDecomposition.maximumSearchDepth',
    maximumSearchDepth,
    1,
    execution === 'gpu' ? Math.min(nodeCount - 1, MAXIMUM_PATH_SEARCH_DEPTH) : nodeCount - 1
  );
  validateCapacity(
    id,
    'pathCapacity',
    pathCapacity,
    1,
    Math.floor(NETWORK_FLOW_PARALLEL_MAXIMUM_PATH_SLOTS / (nodeCount - 1))
  );
  return {
    // Every nonfinal extraction zeros at least one previously positive original edge.
    maximumIterations: Math.min(maximumIterations, edgeCount),
    maximumSearchDepth,
    doublingRounds: Math.ceil(Math.log2(maximumSearchDepth))
  };
}

/** @internal */
export type NetworkFlowPathDecompositionSchedule = NonNullable<
  ReturnType<typeof resolveNetworkFlowPathDecomposition>
>;

/** @internal */
export function estimateNetworkFlowPathDecompositionNodes(
  schedule: NetworkFlowPathDecompositionSchedule
): number {
  return (
    3 +
    Number(schedule.maximumIterations > 0) +
    schedule.maximumIterations * (5 + 3 * schedule.maximumSearchDepth + 2 * schedule.doublingRounds)
  );
}
