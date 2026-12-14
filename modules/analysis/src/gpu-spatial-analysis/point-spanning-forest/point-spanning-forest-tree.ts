// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {getParallelMergeTreeNodes} from '../../analysis-core/kernels/parallel-merge-tree';
import {getWGSLKernelBinding} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  FOREST_DISTANCE_KEY_WGSL,
  FOREST_EDGE_ENDPOINTS_WGSL
} from './point-spanning-forest-kernels';
import {POINT_SPANNING_FOREST_OPERATION} from './point-spanning-forest-parameters';

type WordView = GraphDataView<'uint32'>;

/** Construct a ranked reconstruction forest, then contract it at the inclusive threshold. */
export function createForestTreeNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    vertexCount: number;
    maximumForestEdges: number;
    compactRanks: WordView;
    total: WordView;
    endpoints: WordView;
    sortedIndices: WordView;
    sortedWeights: WordView;
    parameters: GraphDataView<'float32'>;
    clusterLabels: WordView;
  }
) {
  const {
    id,
    vertexCount,
    maximumForestEdges,
    compactRanks,
    total,
    endpoints,
    sortedIndices,
    sortedWeights,
    parameters,
    clusterLabels
  } = props;
  const nodeCount = vertexCount + maximumForestEdges;
  const builder = getParallelMergeTreeNodes(graph, {
    id,
    operation: POINT_SPANNING_FOREST_OPERATION,
    nodeCount,
    edgeCount: maximumForestEdges,
    boundedSplicing: true,
    edgeBindings: [
      getWGSLKernelBinding('compactRanks', compactRanks),
      getWGSLKernelBinding('total', total),
      getWGSLKernelBinding('endpoints', endpoints),
      getWGSLKernelBinding('sortedIndices', sortedIndices)
    ],
    declarations: FOREST_EDGE_ENDPOINTS_WGSL,
    edgeBody: `if (index >= total[totalOffset]) { return; }
let node = ${vertexCount}u + index;
let rank = compactRanks[compactRanksOffset + index];
let endpointsKey = endpoints[endpointsOffset + sortedIndices[sortedIndicesOffset + rank]];
let firstEndpoint = getLowerEndpoint(endpointsKey);
let secondEndpoint = getHigherEndpoint(endpointsKey);`
  });
  const {nodes, parents, createWordView, appendKernel, appendJumpNodes} = builder;
  const weights = createWordView('selected-weight-keys', maximumForestEdges);
  appendKernel(
    'selected-weights',
    weights.length,
    [
      getWGSLKernelBinding('compactRanks', compactRanks),
      getWGSLKernelBinding('total', total),
      getWGSLKernelBinding('sortedWeights', sortedWeights),
      getWGSLKernelBinding('weights', weights, 'read_write')
    ],
    `weights[weightsOffset + index] = NONE;
if (index < total[totalOffset]) {
  weights[weightsOffset + index] = sortedWeights[sortedWeightsOffset + compactRanks[compactRanksOffset + index]];
}`
  );

  const cutParents = createWordView('cut-parents', nodeCount);
  const leastVertex = createWordView('least-vertex', nodeCount);
  const canFollowParent = /* wgsl */ `
let parent = parents[parentsOffset + index];
var next = index;
if (parent != NONE && threshold <= 0x7f800000u) {
  if (weights[weightsOffset + parent - ${vertexCount}u] <= threshold) { next = parent; }
}
`;
  appendKernel(
    'threshold-parents',
    nodeCount,
    [
      {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
      getWGSLKernelBinding('parents', parents),
      getWGSLKernelBinding('weights', weights),
      getWGSLKernelBinding('cutParents', cutParents, 'read_write'),
      getWGSLKernelBinding('leastVertex', leastVertex, 'read_write')
    ],
    `let threshold = getDistanceKey(parameters[parametersOffset]);
${canFollowParent}
cutParents[cutParentsOffset + index] = next;
leastVertex[leastVertexOffset + index] = NONE;`,
    FOREST_DISTANCE_KEY_WGSL
  );
  appendJumpNodes(
    'threshold-root',
    nodeCount,
    1,
    Math.ceil(Math.log2(nodeCount)),
    cutParents,
    `let parent = table[tableOffset + index];
let grandparent = table[tableOffset + parent];
scratch[scratchOffset + index] = grandparent;
if (grandparent != parent) { atomicOr(&pending[pendingOffset], 1u); }`
  );
  appendKernel(
    'threshold-minimum',
    vertexCount,
    [
      getWGSLKernelBinding('cutParents', cutParents),
      getWGSLKernelBinding('leastVertex', leastVertex, 'atomic')
    ],
    'atomicMin(&leastVertex[leastVertexOffset + cutParents[cutParentsOffset + index]], index);'
  );
  appendKernel(
    'threshold-labels',
    vertexCount,
    [
      {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
      getWGSLKernelBinding('cutParents', cutParents),
      getWGSLKernelBinding('leastVertex', leastVertex),
      getWGSLKernelBinding('clusterLabels', clusterLabels, 'read_write')
    ],
    `let threshold = getDistanceKey(parameters[parametersOffset]);
clusterLabels[clusterLabelsOffset + index] = select(
  NONE, leastVertex[leastVertexOffset + cutParents[cutParentsOffset + index]], threshold <= 0x7f800000u
);`,
    FOREST_DISTANCE_KEY_WGSL
  );
  return {nodes, nodeCount, parents};
}
