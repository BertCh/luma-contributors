// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {getBinarySearchWGSL} from '../../analysis-core/kernels/binary-search-wgsl';
import {createParallelTreeBuilder} from '../../analysis-core/kernels/parallel-merge-tree';
import {createStableLexicographicIndexSortNodes} from '../../analysis-core/kernels/stable-lexicographic-index-sort';
import {getWGSLKernelBinding} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GPUNeighborSearch} from '../neighbor-search/gpu-neighbor-search';
import {
  getGPUNeighborSearchParameterValues,
  GPU_NEIGHBOR_SEARCH_PARAMETER_LENGTH
} from '../neighbor-search/neighbor-search-parameters';
import type {GPUPointMinimumSpanningForestInput} from './gpu-point-minimum-spanning-forest';
import {
  createForestPointCoordinateNodes,
  getForestSearchGridSize
} from './point-spanning-forest-coordinates';
import {
  FOREST_DISTANCE_KEY_WGSL,
  FOREST_POINT_DISTANCE_WGSL
} from './point-spanning-forest-kernels';
import {
  createForestNeighborBoundaryNodes,
  getForestSearchNeighborCount
} from './point-spanning-forest-neighbor-boundary';
import {
  GPU_POINT_SPANNING_FOREST_MAXIMUM_ABSOLUTE_COORDINATE,
  POINT_SPANNING_FOREST_OPERATION
} from './point-spanning-forest-parameters';

const COORDINATE_BOUND = GPU_POINT_SPANNING_FOREST_MAXIMUM_ABSOLUTE_COORDINATE;
const NEIGHBOR_PARAMETER_VALUES = getGPUNeighborSearchParameterValues({
  mode: 'knn',
  bounds: [-COORDINATE_BOUND, -COORDINATE_BOUND, COORDINATE_BOUND, COORDINATE_BOUND],
  // The whole scaled domain fits below this radius, including both axes. Its square is finite.
  maximumDistance: 2 ** 63
});

export function createForestCandidateNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  input: GPUPointMinimumSpanningForestInput,
  vertexCount: number,
  edgeCount: number
) {
  const {nodes, createWordView, appendKernel} = createParallelTreeBuilder(
    graph,
    id,
    POINT_SPANNING_FOREST_OPERATION
  );
  const candidateCount = Math.max(edgeCount, 1);
  const endpoints = createWordView('endpoints', candidateCount);
  const weightKeys = createWordView('weight-keys', candidateCount);
  const indices = createWordView('indices', candidateCount);
  const invalidCount = createWordView('invalid-count', 1);
  const candidateOverflow = createWordView('candidate-overflow', 1);
  let exponentRange: GraphDataView<'uint32'> | undefined;
  let precisionLimited: GraphDataView<'uint32'> | undefined;
  const keysBindings = [
    getWGSLKernelBinding('endpoints', endpoints, 'read_write'),
    getWGSLKernelBinding('weightKeys', weightKeys, 'read_write'),
    getWGSLKernelBinding('indices', indices, 'read_write')
  ];
  const initKeys = /* wgsl */ `
indices[indicesOffset + index] = index;
endpoints[endpointsOffset + index] = NONE;
weightKeys[weightKeysOffset + index] = NONE;
`;
  const writeEndpoints =
    'endpoints[endpointsOffset + index] = (min(first, second) << 16u) | max(first, second);';

  if (input.kind === 'points') {
    const coordinates = createForestPointCoordinateNodes(
      graph,
      `${id}-points`,
      input.positions,
      input.neighborCount
    );
    nodes.push(...coordinates.nodes);
    exponentRange = coordinates.exponentRange;
    precisionLimited = coordinates.precisionLimited;
    const searchNeighborCount = getForestSearchNeighborCount(vertexCount, input.neighborCount);
    const searchCapacity = vertexCount * searchNeighborCount;
    const searchOffsets = createWordView('csr-offsets', vertexCount + 1);
    const neighbors = createWordView('csr-neighbors', searchCapacity);
    const neighborWeights = createTransientView(
      graph,
      `${id}-csr-weights`,
      'float32',
      searchCapacity
    );
    const neighborParameters = createTransientView(
      graph,
      `${id}-neighbor-parameters`,
      'float32',
      GPU_NEIGHBOR_SEARCH_PARAMETER_LENGTH
    );
    const parameterBits = new Uint32Array(NEIGHBOR_PARAMETER_VALUES.buffer);
    appendKernel(
      'initialize-neighbor-parameters',
      1,
      [getWGSLKernelBinding('neighborParameters', neighborParameters, 'read_write')],
      Array.from(
        parameterBits,
        (bits, word) =>
          `neighborParameters[neighborParametersOffset + ${word}u] = bitcast<f32>(${bits}u);`
      ).join('\n')
    );
    nodes.push(
      ...new GPUNeighborSearch({
        id: `${id}-neighbors`,
        positions: coordinates.scaledPositions,
        spatialContext: input.spatialContext,
        parameters: neighborParameters,
        mode: 'knn',
        neighborCount: searchNeighborCount,
        gridSize: getForestSearchGridSize(vertexCount),
        searchStructure: 'grid',
        weightTransform: 'binary',
        output: {
          offsets: searchOffsets,
          neighbors,
          weights: neighborWeights,
          status: {overflow: candidateOverflow, invalidCount}
        }
      }).getCommandNodes(graph)
    );
    const boundary =
      input.neighborCount < vertexCount - 1
        ? createForestNeighborBoundaryNodes(graph, {
            id: `${id}-boundary`,
            neighborCount: input.neighborCount,
            searchNeighborCount,
            positions: input.positions,
            scaledPositions: coordinates.scaledPositions,
            offsets: searchOffsets,
            neighbors,
            precisionLimited
          })
        : {nodes: [], offsets: searchOffsets};
    nodes.push(...boundary.nodes);
    const {offsets, droppedSlots} = boundary;
    appendKernel(
      'points-to-edge-keys',
      candidateCount,
      [
        getWGSLKernelBinding('offsets', offsets),
        getWGSLKernelBinding('neighbors', neighbors),
        ...(droppedSlots
          ? [
              getWGSLKernelBinding('searchOffsets', searchOffsets),
              getWGSLKernelBinding('droppedSlots', droppedSlots)
            ]
          : []),
        {name: 'positions', view: input.positions, type: 'u32', access: 'read'},
        ...keysBindings
      ],
      `${initKeys}
if (index >= offsets[offsetsOffset + ${vertexCount}u]) { return; }
let first = upperBoundOffsets(1u, ${vertexCount}u, index) - 1u;
${
  droppedSlots
    ? /* wgsl */ `
let searchSlot = searchOffsets[searchOffsetsOffset + first] + index - offsets[offsetsOffset + first];
let source = searchSlot + u32(searchSlot >= droppedSlots[droppedSlotsOffset + first]);`
    : 'let source = index;'
}
let second = neighbors[neighborsOffset + source];
${writeEndpoints}
weightKeys[weightKeysOffset + index] = getPointDistanceKey(min(first, second), max(first, second));`,
      `${getBinarySearchWGSL('offsets')}${FOREST_POINT_DISTANCE_WGSL}`
    );
  } else {
    appendKernel(
      'clear-input-status',
      1,
      [
        getWGSLKernelBinding('invalidCount', invalidCount, 'read_write'),
        getWGSLKernelBinding('candidateOverflow', candidateOverflow, 'read_write')
      ],
      'invalidCount[invalidCountOffset] = 0u; candidateOverflow[candidateOverflowOffset] = 0u;'
    );
    appendKernel(
      'edge-list-to-keys',
      candidateCount,
      edgeCount === 0
        ? keysBindings
        : [
            ...keysBindings,
            getWGSLKernelBinding('inputEndpoints', input.endpoints),
            {name: 'inputWeights', view: input.weights, type: 'u32', access: 'read'},
            getWGSLKernelBinding('invalidCount', invalidCount, 'atomic')
          ],
      edgeCount === 0
        ? initKeys
        : `${initKeys}
let first = inputEndpoints[inputEndpointsOffset + 2u * index];
let second = inputEndpoints[inputEndpointsOffset + 2u * index + 1u];
let weight = getDistanceKey(inputWeights[inputWeightsOffset + index]);
if (max(first, second) >= ${vertexCount}u || weight >= 0x7f800000u) {
  atomicAdd(&invalidCount[invalidCountOffset], 1u);
  return;
}
if (first == second) { return; }
${writeEndpoints}
weightKeys[weightKeysOffset + index] = weight;`,
      FOREST_DISTANCE_KEY_WGSL
    );
  }
  const sorted = createStableLexicographicIndexSortNodes(graph, {
    id: `${id}-rank`,
    operation: POINT_SPANNING_FOREST_OPERATION,
    indices,
    indicesAreIdentity: true,
    keys: [{view: weightKeys}, {view: endpoints}]
  });
  nodes.push(...sorted.nodes);
  return {
    nodes,
    candidateCount,
    endpoints,
    indices,
    invalidCount,
    candidateOverflow,
    exponentRange,
    precisionLimited,
    sortedIndices: sorted.sortedIndices,
    sortedWeights: sorted.sortedPrimaryKeys
  };
}
