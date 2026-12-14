// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUBoundedResultStatusPort} from '../../analysis-core/contracts/status';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';

export const COPC_OCTREE_STATUS_FIELDS = [
  'count',
  'requiredCount',
  'overflow',
  'invalidCount',
  'complete',
  'approximation'
] as const;

export type GPUCOPCPageOctreeStatus = Required<
  Pick<GPUBoundedResultStatusPort, (typeof COPC_OCTREE_STATUS_FIELDS)[number]>
>;

/** Publish one scalar per diagnostic from the upstream four-word status ABI. */
export function createCOPCOctreeStatusNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  packedStatus: GraphDataView<'uint32'>,
  output: GPUCOPCPageOctreeStatus,
  pointCount: number,
  nodeCapacity: number
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${id}-publish-status`,
    operation: 'GPUCOPCPageOctree',
    invocationCount: 1,
    bindings: [
      {name: 'packedStatus', view: packedStatus, type: 'u32', access: 'read'},
      ...COPC_OCTREE_STATUS_FIELDS.map(name => ({
        name,
        view: output[name],
        type: 'u32' as const,
        access: 'read_write' as const
      }))
    ],
    declarations: 'override POINT_COUNT: u32;\noverride NODE_CAPACITY: u32;',
    constants: {POINT_COUNT: pointCount, NODE_CAPACITY: nodeCapacity},
    body: /* wgsl */ `
  let neededNodes = packedStatus[packedStatusOffset];
  let retainedPoints = packedStatus[packedStatusOffset + 1u];
  let rejectedPoints = packedStatus[packedStatusOffset + 2u];
  let exceededCapacity = packedStatus[packedStatusOffset + 3u];
  count[countOffset] = min(neededNodes, NODE_CAPACITY);
  requiredCount[requiredCountOffset] = neededNodes;
  invalidCount[invalidCountOffset] = rejectedPoints;
  overflow[overflowOffset] = exceededCapacity;
  complete[completeOffset] = u32(exceededCapacity == 0u && rejectedPoints == 0u && retainedPoints == POINT_COUNT);
  approximation[approximationOffset] = 1u;`
  });
}
