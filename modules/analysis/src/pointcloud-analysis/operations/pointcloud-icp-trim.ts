// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createWGSLDispatchGate} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getPointCloudKernelNodes} from './pointcloud-kernel-nodes';

// The packed public GPUSort radix histogram and scatter use 256 rows per workgroup.
// Its embedded scans supply their own geometry in the command node metadata.
export const POINT_CLOUD_ICP_TRIM_SORT_WORKGROUP_SIZE = 256;

// Packed sort: one local bitonic dispatch or up to eight radix digits with histogram,
// scatter, four scan levels and three offset passes each.
export const POINT_CLOUD_ICP_TRIM_SORT_NODE_ALLOWANCE = 72;

export type PointCloudICPTrimState = {
  /** Running and needs-rollback flags, reset on every submission. */
  progress: GraphDataView<'uint32'>;
  /** Last pose with sufficient support, or the original pose if no evaluation qualified. */
  acceptedState: GraphDataView<'float32'>;
  /** Count, RMSE and a zero translation step at the accepted pose. */
  frozenHistory: GraphDataView<'float32x3'>;
};

/** GPU-gate the row work and packed sort. Parameter copy nodes and scalar bookkeeping remain direct. */
export function getPointCloudICPTrimGatedNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    sourceCount: number;
    sortId: string;
    trimState: PointCloudICPTrimState;
    /** Undefined for the optional final rollback pass. */
    proposal?: GraphDataView<'float32'>;
    work: readonly GPUCommandNode<Parameters>[];
  }
): GPUCommandNode<Parameters>[] {
  const {
    id,
    sourceCount,
    sortId,
    work,
    proposal,
    trimState: {progress, acceptedState}
  } = props;
  const shapes = work.flatMap(node => {
    if (node.type !== 'compute') return [];
    const invocationCount = node.workload?.maximumInvocationCount;
    const workgroupSize = node.kernel?.workgroupSize[0];
    if (invocationCount !== undefined && workgroupSize !== undefined) {
      return [[invocationCount, workgroupSize] as const];
    }
    // The two opaque radix phases use the full point range. The local bitonic algorithm
    // (including its one-row copy) dispatches exactly one group. Reject unknown phases.
    const suffix = node.id.slice(sortId.length);
    const localSort = sourceCount <= POINT_CLOUD_ICP_TRIM_SORT_WORKGROUP_SIZE;
    validateRequirement(
      id,
      node.id.startsWith(sortId) &&
        (localSort
          ? suffix === '-bitonic-local' || suffix === '-copy-pair'
          : /^-radix-digit-\d+-(?:histogram|scatter)$/.test(suffix)),
      `trim work node ${node.id} must declare dispatch geometry or be a supported packed GPUSort phase`
    );
    // The gate planner accepts workgroup sizes of at least two. It needs one group here,
    // regardless of the local sort kernel's lane count.
    return [[localSort ? 1 : sourceCount, POINT_CLOUD_ICP_TRIM_SORT_WORKGROUP_SIZE] as const];
  });
  const gate = createWGSLDispatchGate<Parameters>(graph, {
    id: `${id}-dispatch`,
    operation: id,
    shapes
  });
  // A round may be disabled on its first use and its transient storage can be recycled.
  // Always initialize Y and Z so that every indirect record is valid, even at X = 0.
  const getGateUpdate = (progressWord: number) => `
${gate.armWGSL}
if (readProgress(${progressWord}u) == 0u) { ${gate.disarmWGSL} }`;
  const update = getPointCloudKernelNodes(graph, {
    id,
    length: 1,
    inputs: proposal ? {proposal} : {progress},
    outputs: {dispatch: gate.view, ...(proposal ? {progress, acceptedState} : {})},
    body: proposal
      ? `
if (readProgress(0u) != 0u && readProposal(16u) >= 2.0) {
  // A failed solve copied the previous pose. Its already-ranked correspondence is current.
  writeAcceptedState(16u, readProposal(16u));
  writeProgress(0u, 0u);
}
${getGateUpdate(0)}`
      : getGateUpdate(1)
  });
  let slot = 0;
  return [
    ...update,
    ...work.map(node => {
      if (node.type !== 'compute') return node;
      const {condition, extraResources} = gate.getGate(slot++);
      return {...node, condition, resources: [...(node.resources ?? []), ...extraResources]};
    })
  ];
}

/** Accept a proposal only after checking the support at that pose. */
export function getPointCloudICPTrimCheckpointNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    iteration: number;
    maximumIterations: number;
    minimumFitCount: number;
    trimState: PointCloudICPTrimState;
    proposal: GraphDataView<'float32'>;
    moments: GraphDataView<'float32'>;
    history: GraphDataView<'float32x3'>;
  }
): GPUCommandNode<Parameters>[] {
  const {id, iteration, maximumIterations, minimumFitCount, trimState, proposal, moments, history} =
    props;
  return getPointCloudKernelNodes(graph, {
    id,
    length: 1,
    inputs: {proposal, moments},
    outputs: {...trimState, ...(iteration > 0 ? {history} : {})},
    body: /* wgsl */ `
if (readProgress(0u) == 0u) { return; }
let count = readMoments(0u);
let supported = count >= ${minimumFitCount}.0;
let code = readProposal(16u);
if (supported || ${iteration === 0}) {
  for (var entry = 0u; entry < 16u; entry++) { writeAcceptedState(entry, readProposal(entry)); }
  let residual = sqrt(readMoments(2u) / max(readMoments(1u), 1e-30));
  writeFrozenHistory(0u, vec3f(count, residual, 0.0));
  writeAcceptedState(16u, code);
}
if (!supported) {
  writeAcceptedState(16u, 2.0);
  writeProgress(0u, 0u);
  ${
    iteration === 0
      ? ''
      : `
  writeProgress(1u, 1u);
  // Preserve the attempted round's pre-update diagnostics and report no accepted step.
  let previousHistory = readHistory(${iteration - 1}u);
  writeHistory(${iteration - 1}u, vec3f(previousHistory.xy, 0.0));`
  }
} else if (code == 0.0 || ${iteration === maximumIterations}) {
  writeProgress(0u, 0u);
}
`
  });
}
