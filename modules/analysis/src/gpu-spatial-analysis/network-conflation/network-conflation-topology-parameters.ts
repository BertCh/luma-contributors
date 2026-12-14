// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {
  GPUCandidateStatusPort,
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort,
  GPUIterationStatusPort,
  GPUUncertaintyStatusPort
} from '../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';

// Bound the dense target-by-source summary and the serial assignment stack.
const TOPOLOGY_MAXIMUM_SOURCE_EDGE_COUNT = 32;
const TOPOLOGY_MAXIMUM_TARGET_EDGE_COUNT = 16;
const TOPOLOGY_MAXIMUM_ITERATIONS = 4096;

/** Reference-tier limits for the per-target path enumeration and global assignment. */
export const NETWORK_CONFLATION_TOPOLOGY_LIMITS = Object.freeze({
  maximumSourceEdgeCount: TOPOLOGY_MAXIMUM_SOURCE_EDGE_COUNT,
  maximumTargetEdgeCount: TOPOLOGY_MAXIMUM_TARGET_EDGE_COUNT,
  maximumPathEdgeCount: 4,
  maximumPathOptionCount: 32,
  // One invocation certifies each group in sorted interval order.
  maximumEvidencePairCount: 256,
  maximumPathEnumerationIterations: 4096,
  maximumIterations: TOPOLOGY_MAXIMUM_ITERATIONS,
  defaultMaximumIterations: 1024
});

/** Per-target result codes in GPULinearNetworkConflationPathOutput.pathState. */
export const NETWORK_CONFLATION_PATH_STATE = Object.freeze({
  unmatched: 0,
  resolved: 1,
  unresolved: 2
});

/** Endpoint junction IDs and allowed travel directions for opt-in road correspondence. */
export type GPULinearNetworkConflationTopology = {
  /**
   * One packed uint32x3 row per source feature in its digitizing order.
   * The two endpoint IDs are local to the source network; 0xffffffff is reserved.
   * The third word is a mask: 1 forward, 2 reverse, 3 both, 0 closed.
   */
  sourceEdges: GraphDataView<'uint32x3'>;
  /** Same layout as sourceEdges, with target-local junction IDs, one row per target feature. */
  targetEdges: GraphDataView<'uint32x3'>;
  /** Dense output stride and maximum allowed source path length, 1 to 4. */
  maximumPathEdgeCount: number;
  /** Global search budget in option trials and backtracks, 0 to 4096, default 1024. */
  maximumIterations?: number;
};

/** One fixed-stride source path in target digitizing order per target feature. */
export type GPULinearNetworkConflationPathOutput = {
  /** Number of published edges, including any provisional sequence for an unresolved target. */
  edgeCount: GraphDataView<'uint32'>;
  /** Per-target NETWORK_CONFLATION_PATH_STATE. Only resolved paths certify an assignment. */
  pathState: GraphDataView<'uint32'>;
  /** Source feature rows. Each target row owns maximumPathEdgeCount slots, unused slots are 0xffffffff. */
  sourceEdgeRows: GraphDataView<'uint32'>;
  /** Same shape: 0 follows the source digitizing order, 1 reverses it, unused slots are 0xffffffff. */
  sourceEdgeDirections: GraphDataView<'uint32'>;
  /** All seven scalar views have one packed uint32 row. */
  status: Required<
    GPUCandidateStatusPort &
      GPUCompletenessStatusPort &
      GPUInvalidStatusPort &
      GPUIterationStatusPort &
      Pick<GPUUncertaintyStatusPort, 'unresolvedCount'>
  > & {
    /** One when complete evidence yielded an exhaustive assignment with resolved or unmatched rows. */
    complete: GraphDataView<'uint32'>;
    /** Number of rows with pathState equal to unresolved. */
    unresolvedCount: GraphDataView<'uint32'>;
    /** Malformed topology rows across both networks. See the enclosing status for geometry loss. */
    invalidCount: GraphDataView<'uint32'>;
    /** One if path enumeration needed more edges per path or more option slots. */
    candidateOverflow: GraphDataView<'uint32'>;
    /** Global option trials and backtracks actually performed. */
    iterationCount: GraphDataView<'uint32'>;
    /** One if evidence, path enumeration or the global assignment exhausted a work limit. */
    iterationLimitReached: GraphDataView<'uint32'>;
    /** One if complete candidate evidence was searched or no target had an eligible path. */
    converged: GraphDataView<'uint32'>;
  };
};

const PATH_FIELDS = ['edgeCount', 'pathState', 'sourceEdgeRows', 'sourceEdgeDirections'] as const;
export const TOPOLOGY_STATUS_FIELDS = [
  'complete',
  'unresolvedCount',
  'invalidCount',
  'candidateOverflow',
  'iterationCount',
  'iterationLimitReached',
  'converged'
] as const;

export function captureConflationTopology(
  id: string,
  topology: GPULinearNetworkConflationTopology | undefined,
  paths: GPULinearNetworkConflationPathOutput | undefined,
  sourceCount: number,
  targetCount: number
):
  | {
      topology: Required<GPULinearNetworkConflationTopology>;
      paths: GPULinearNetworkConflationPathOutput;
    }
  | undefined {
  validateRequirement(
    id,
    (topology === undefined) === (paths === undefined),
    'topology and output.paths must both be supplied for topology refinement'
  );
  if (topology === undefined || paths === undefined) return undefined;
  validateRequirement(
    id,
    typeof topology === 'object' && topology !== null,
    'topology must be a port map'
  );
  validateRequirement(
    id,
    typeof paths === 'object' && paths !== null,
    'output.paths must be a port map'
  );

  const captured = captureConstructionFields(topology, [
    'sourceEdges',
    'targetEdges',
    'maximumPathEdgeCount',
    'maximumIterations'
  ]);
  const destinations = captureConstructionFields(paths, [...PATH_FIELDS, 'status']);
  validateRequirement(
    id,
    typeof destinations.status === 'object' && destinations.status !== null,
    'output.paths.status must be a port map'
  );
  const status = captureWritableStatusFields(
    id,
    destinations.status,
    TOPOLOGY_STATUS_FIELDS,
    'output.paths.status'
  );
  const limits = NETWORK_CONFLATION_TOPOLOGY_LIMITS;
  const maximumIterations =
    captured.maximumIterations === undefined
      ? limits.defaultMaximumIterations
      : captured.maximumIterations;
  validateCapacity(
    id,
    'source.lineOffsets.length - 1 with topology',
    sourceCount,
    0,
    limits.maximumSourceEdgeCount
  );
  validateCapacity(
    id,
    'target.lineOffsets.length - 1 with topology',
    targetCount,
    0,
    limits.maximumTargetEdgeCount
  );
  validateCapacity(
    id,
    'topology.maximumPathEdgeCount',
    captured.maximumPathEdgeCount,
    1,
    limits.maximumPathEdgeCount
  );
  validateCapacity(
    id,
    'topology.maximumIterations',
    maximumIterations,
    0,
    limits.maximumIterations
  );
  validateTopologyColumn(id, 'topology.sourceEdges', captured.sourceEdges, 'uint32x3', sourceCount);
  validateTopologyColumn(id, 'topology.targetEdges', captured.targetEdges, 'uint32x3', targetCount);
  for (const field of PATH_FIELDS) {
    const length =
      field === 'edgeCount' || field === 'pathState'
        ? targetCount
        : targetCount * captured.maximumPathEdgeCount;
    validateTopologyColumn(id, `output.paths.${field}`, destinations[field], 'uint32', length);
  }
  for (const field of TOPOLOGY_STATUS_FIELDS) {
    validateTopologyColumn(id, `output.paths.status.${field}`, status[field], 'uint32', 1);
  }
  return {
    topology: Object.freeze({...captured, maximumIterations}),
    paths: Object.freeze({...destinations, status})
  };
}

export function getConflationPathOutputViews(paths?: GPULinearNetworkConflationPathOutput) {
  return Object.fromEntries([
    ...PATH_FIELDS.map(field => [`output.paths.${field}`, paths?.[field]] as const),
    ...TOPOLOGY_STATUS_FIELDS.map(
      field => [`output.paths.status.${field}`, paths?.status[field]] as const
    )
  ]);
}

function validateTopologyColumn(
  id: string,
  name: string,
  view: GraphDataView | undefined,
  format: 'uint32' | 'uint32x3',
  length: number
): void {
  validateRequirement(
    id,
    view !== undefined,
    `${name} must be a ${format} view with ${length} rows`
  );
  validateSinglePackedView(view, [format], {id, contributor: 'GPULinearNetworkConflation'}, name);
  validateViewLength(id, name, view, length);
}
